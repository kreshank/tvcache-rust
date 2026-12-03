"""Measure continuous batching on cache-disabled SkyRL-SQL rollouts."""
import argparse
import asyncio
from inspect import isawaitable
import json
import os
import re
import subprocess
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch

from sample_resources import gpu_command
from sql_smoke import execute, root


def rollout_plan(task_count, epochs, repeats, rank, world_size, directory):
    for epoch in range(epochs):
        for task_num in range(rank, task_count, world_size):
            for repeat in range(repeats):
                checkpoint = directory / f"{epoch:02d}-{task_num:04d}-{repeat:02d}.jsonl"
                if not checkpoint.exists():
                    yield epoch, task_num, repeat, checkpoint


async def capture(engine, tokenizer, row, database, epoch, task_num, repeat, metrics):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    conversation = list(row["prompt"])
    events = []
    budget = 3000
    for turn in range(6):
        tokens = tokenizer.apply_chat_template(conversation, add_generation_prompt=True)
        params = SamplingParams(
            temperature=0.6, top_p=0.95, max_tokens=min(768, budget),
            stop=["</sql>", "</solution>"], include_stop_str_in_output=True,
            seed=42 + repeat + 100 * (task_num - 1) + 100000 * epoch + 1000000 * turn,
        )
        request_id = f"{epoch}-{task_num}-{repeat}-{turn}"
        response = None
        async for response in engine.generate(TokensPrompt(prompt_token_ids=tokens), params, request_id):
            pass
        if response is None:
            raise RuntimeError("Generation returned no response")
        result = response.outputs[0]
        metrics["generated_tokens"] += len(result.token_ids)
        metrics["completed_turns"] += 1
        budget -= len(result.token_ids)
        conversation.append(dict(role="assistant", content=result.text))
        match = re.search(r"<(sql|solution)>(.*?)</\1>", result.text, re.S)
        if match:
            kind, sql = match.groups()
            sql = sql.strip()
            value, wall, cpu = await asyncio.to_thread(execute, sql, database)
            events.append(dict(
                event="tool", phase="sample", epoch=epoch, rollout=repeat, turn=turn,
                task_id=f"skyrl-sql-train-{task_num}", kind=kind, sql=sql, hit=False,
                sql_wall_s=wall, sql_cpu_s=cpu, total_s=wall, result=value, unix_ns=time.time_ns(),
            ))
            if kind == "solution":
                break
        else:
            value = "Invalid format. Use <sql> or <solution>."
        conversation.append(dict(role="user", content=f"<observation>{value}\n<reminder>You have {5-turn} turns left.</reminder></observation>"))
        if budget <= 0:
            break
    return events


async def run(args):
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    from vllm.inputs import TokensPrompt

    concurrency, seconds = args.concurrency, args.seconds
    rank, world_size = args.rank, args.world_size
    checkpoint_dir = args.checkpoint_dir
    out, snapshot = args.output, args.model.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = pq.read_table(args.dataset).to_pylist()
    databases = {path.stem: path for path in args.databases.rglob("*.sqlite")}
    if not (concurrency > 0 and seconds >= 0 and 0 <= rank < world_size):
        raise ValueError("Invalid concurrency, duration, or rank")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Each worker must see exactly one GPU")
    output = Path(checkpoint_dir) if checkpoint_dir else out / "completed"
    output.mkdir(parents=True, exist_ok=bool(checkpoint_dir))
    epochs, repeats = args.epochs, args.rollouts
    if epochs <= 0 or repeats <= 0:
        raise ValueError("Epoch and rollout counts must be positive")
    jobs = list(rollout_plan(len(rows), epochs, repeats, rank, world_size, output))
    if not jobs:
        print(f"Rank {rank}: all assigned rollouts already checkpointed", flush=True)
        return
    tasks = iter(jobs)
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=str(snapshot), dtype="bfloat16", gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=concurrency, max_model_len=args.context_length, max_num_batched_tokens=8192,
        enable_prefix_caching=True,
    ))
    tokenizer = engine.get_tokenizer()
    if isawaitable(tokenizer):
        tokenizer = await tokenizer
    async for _ in engine.generate(TokensPrompt(prompt_token_ids=[1, 2]), SamplingParams(max_tokens=2), "warmup"):
        pass
    metrics = dict(started=0, completed=0, failed=0, completed_tool_calls=0,
                   generated_tokens=0, completed_turns=0, failure_examples=[])
    start = time.monotonic()
    deadline = start + seconds if seconds else None
    print(f"Rank {rank}: {len(jobs)} rollouts pending, concurrency {concurrency}, window={seconds}s", flush=True)

    async def worker():
        while deadline is None or time.monotonic() < deadline:
            job = next(tasks, None)
            if job is None:
                return
            epoch, i, r, checkpoint = job
            metrics["started"] += 1
            try:
                trace = await capture(engine, tokenizer, rows[i], databases[rows[i]["db_id"]], epoch, i, r, metrics)
            except ValueError as exc:
                metrics["failed"] += 1
                if len(metrics["failure_examples"]) < 5:
                    metrics["failure_examples"].append(str(exc))
                continue
            partial = checkpoint.with_suffix(".partial")
            with partial.open("w") as stream:
                for event in trace:
                    stream.write(json.dumps(event) + "\n")
            partial.replace(checkpoint)
            metrics["completed"] += 1
            metrics["completed_tool_calls"] += len(trace)

    gpu_path = out / "gpu.csv"
    with gpu_path.open("w") as gpu:
        sampler = None
        if not args.no_gpu_sampling:
            device = "GPU-" + str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
            sampler = subprocess.Popen(gpu_command(device, 1000), stdout=gpu)
        workers = [asyncio.create_task(worker()) for _ in range(concurrency)]
        try:
            timeout = None if deadline is None else max(0, deadline-time.monotonic())
            await asyncio.wait_for(asyncio.gather(*workers), timeout=timeout)
        except asyncio.TimeoutError:
            pass
        finally:
            if sampler is not None:
                sampler.terminate()
                sampler.wait()
    elapsed = time.monotonic() - start
    gpu_rows = [line.split(",") for line in gpu_path.read_text().splitlines() if line.count(",") == 6]
    metrics.update(
        concurrency=concurrency, window_s=seconds, elapsed_s=elapsed, model=snapshot.name,
        rank=rank, world_size=world_size, assigned_remaining=len(jobs),
        incomplete=metrics["started"]-metrics["completed"]-metrics["failed"],
        completed_per_minute=metrics["completed"]*60/elapsed,
        generated_tokens_per_second=metrics["generated_tokens"]/elapsed,
        peak_gpu_used_mib=max((int(row[4]) for row in gpu_rows), default=None),
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)
    if not metrics["completed"]:
        raise RuntimeError("No rollouts completed")
    if deadline is None and metrics["completed"] != len(jobs):
        raise RuntimeError("Some assigned rollouts did not complete. Resume from checkpoints.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=os.getenv("MODEL_SNAPSHOT"))
    parser.add_argument("--dataset", type=Path, default=root / "sql-data/train.parquet")
    parser.add_argument("--databases", type=Path, default=root / "sql-data/data")
    parser.add_argument("--output", type=Path, default=os.getenv("TRACE_DIR"))
    parser.add_argument("--checkpoint-dir", type=Path, default=os.getenv("TRACE_CHECKPOINT_DIR"))
    parser.add_argument("--concurrency", type=int, default=os.getenv("TRACE_BATCH_CONCURRENCY", "48"))
    parser.add_argument("--seconds", type=int, default=os.getenv("TRACE_BATCH_SECONDS", "300"),
                        help="generation window, or 0 to finish all assigned rollouts")
    parser.add_argument("--rank", type=int, default=os.getenv("SLURM_PROCID", "0"))
    parser.add_argument("--world-size", type=int, default=os.getenv("SLURM_NTASKS", "1"))
    parser.add_argument("--epochs", type=int, default=os.getenv("TRACE_EPOCHS", "1"))
    parser.add_argument("--rollouts", type=int, default=os.getenv("TRACE_PER_TASK", "5"))
    parser.add_argument("--context-length", type=int, default=32768)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--no-gpu-sampling", action="store_true")
    args = parser.parse_args()
    if args.model is None or not args.model.is_dir() or args.output is None:
        parser.error("--model must be a local weights directory and --output is required")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
