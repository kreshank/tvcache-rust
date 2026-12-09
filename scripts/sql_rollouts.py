"""Capture SkyRL-SQL rollouts with the TVCache paper's GRPO step structure, without training.

Fidelity targets, from TVCache Table 1/3 and SkyRL's run_skyrl_sql.sh, text2sql env and sql tool:
  * 653 SkyRL-SQL tasks (NovaSky-AI/SkyRL-SQL-653-data-newfmt), Qwen2.5-Coder-7B-Instruct.
  * Batch 64 prompts x 5 samples per step; dataloader shuffled with a torch.Generator seeded 42
    and drop_last=True, so 10 steps and 640 tasks per epoch; 10 epochs.
  * All 320 rollouts of a step run concurrently and the step ends when the slowest finishes.
  * use_conversation_multi_turn=False: one token stream. Observations are tokenized raw and
    appended, max_turns=6, temperature=0.6, top_p=0.95, stop=["</sql>", "</solution>"]
    included in the output.
  * Max rollout length 3000 (Table 1) is enforced per rollout: generated plus observation tokens
    after the prompt. The TVCache EgoSchema code uses Table 1's value as a total, not per call.
  * Observation text matches skyrl_gym.tools.sql, except databases open read-only.
  * A generation that degenerates (sustained CJK/emoji text or token loops) is aborted early and
    the rollout ends, as it would at the length cap, so one runaway does not stall the step.

Weights are frozen (inference only). Each finished step is written atomically to
<output>/steps/e{epoch}-s{step}.jsonl, one JSON record per rollout, so reruns resume.
Epochs are independent, so ranks split epochs: rank r captures epochs r, r+W, ...
--concurrent-epochs E runs E epochs' step sequences side by side in one engine to fill the GPU;
each keeps its own 320-rollout steps and barriers, and the exporter lays steps end to end.
"""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time
import traceback

MAX_TURNS = 6
TEMPERATURE = 0.6
MAX_ROLLOUT = 3000  # response tokens (generated + observations) per rollout
MAX_MODEL_LEN = 8192  # prompts reach ~3.4k tokens; prompt + 3000 response fits
DEGENERATE_CHECK_EVERY = 64
_NON_LATIN = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\u2600-\u27bf\U0001F300-\U0001FAFF]")
STOP = ["</sql>", "</solution>"]
SQL_TIMEOUT_S = 5
INVALID = ("Your previous action is invalid. Follow the format of outputting thinking process "
           "and sql tool, and try again.")
DB_SUBDIRS = {"synsql": "SynSQL-2.5M/databases", "spider": "spider/database", "bird": "bird/train/train_databases"}


def degenerate(text, token_ids):
    """Return a reason if a generation has gone off the rails, else None. Thresholds are conservative."""
    if len(_NON_LATIN.findall(text[-800:])) >= 40:
        return "non_latin"
    tail = token_ids[-512:]
    if len(tail) >= 512:
        grams = [tuple(tail[i:i + 8]) for i in range(len(tail) - 7)]
        if len(set(grams)) / len(grams) < 0.25:
            return "repetition"
    return None


def epoch_orders(task_count, epochs, seed=42):
    """Reproduce torch RandomSampler with a generator seeded once, one permutation per epoch."""
    import torch

    generator = torch.Generator()
    generator.manual_seed(seed)
    return [torch.randperm(task_count, generator=generator).tolist() for _ in range(epochs)]


def run_sql(db_file, sql):
    """Execute like skyrl_gym SQLCodeExecutorToolGroup.sql, but read-only. Returns (obs, info)."""
    import pandas as pd

    queued_exit = time.monotonic_ns()
    cpu0 = time.thread_time()
    deadline = time.monotonic() + SQL_TIMEOUT_S
    timed_out = False
    result = None
    conn = None
    try:
        conn = sqlite3.connect(f"file:{db_file}?mode=ro&immutable=1", uri=True, check_same_thread=False)
        conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        cursor = conn.cursor()
        cursor.execute(sql)
        result = frozenset(cursor.fetchall())
    except Exception as exc:
        if time.monotonic() > deadline and isinstance(exc, sqlite3.OperationalError) and "interrupt" in str(exc):
            timed_out = True
        result = f"Error executing SQL: {exc}, db file: {db_file}"
    finally:
        if conn is not None:
            conn.close()
    format_error = None
    if timed_out:
        obs = f"SQL Timeout:\n{sql}"
    elif isinstance(result, frozenset):
        try:
            frame = pd.DataFrame(result)
            obs = frame.to_string(index=False)
            if len(obs) > 9000:
                obs = "Truncated to 50 lines since returned response too long: " + frame.head(50).to_string(index=False)
        except Exception as exc:  # SkyRL surfaces this as the observation via the env's except branch
            format_error = repr(exc)
            obs = None
    else:
        obs = str(result)
    done = time.monotonic_ns()
    return obs, dict(exec_start_ns=queued_exit, exec_end_ns=done, exec_wall_s=(done - queued_exit) / 1e9,
                     exec_cpu_s=time.thread_time() - cpu0, timed_out=timed_out, format_error=format_error,
                     rows=len(result) if isinstance(result, frozenset) else None)


async def tool_call(pool, db_file, sql, turns_left):
    """Mirror SQLEnv.step + sql tool: returns the observation string appended to the token stream."""
    loop = asyncio.get_running_loop()
    submitted = time.monotonic_ns()
    record = dict(submit_ns=submitted)
    if sql is None:
        obs = INVALID
        record.update(kind="invalid")
    else:
        obs, info = await loop.run_in_executor(pool, run_sql, db_file, sql)
        record.update(kind="sql", sql=sql, queue_s=(info["exec_start_ns"] - submitted) / 1e9, **info)
        if obs is None:  # env.step except branch: the error string becomes the observation, unwrapped
            obs = info["format_error"]
            record["result"] = obs
            record["result_bytes"] = len(obs.encode())
            return obs, record
        record["result"] = obs
        record["result_bytes"] = len(obs.encode())
    reminder = f"<reminder>You have {turns_left} turns left to complete the task.</reminder>"
    return f"\n\n<observation>{obs}\n{reminder}</observation>\n\n", record


async def rollout(engine, tokenizer, pool, row, db_file, epoch, step, task_index, sample, t0):
    from vllm import SamplingParams

    ids = tokenizer.apply_chat_template(list(row["prompt"]), add_generation_prompt=True, tokenize=True,
                                        return_dict=False)
    if not (isinstance(ids, list) and ids and isinstance(ids[0], int)):
        raise TypeError(f"Unexpected chat template output: {type(ids)}")
    prompt_tokens = len(ids)
    rec = dict(epoch=epoch, step=step, task_index=task_index, task_id=f"skyrl-sql-{task_index}",
               db_id=row["db_id"], data=row["data"], sample=sample, prompt_tokens=prompt_tokens,
               turns=[], status="ok", stop_reason=None, solution=None)
    started = time.monotonic_ns()
    turns = 0
    try:
        while True:
            budget = MAX_ROLLOUT - (len(ids) - prompt_tokens)
            if budget <= 0:
                rec["stop_reason"] = "length"
                break
            seed = int.from_bytes(hashlib.sha256(f"{epoch}/{task_index}/{sample}/{turns}".encode()).digest()[:4], "little")
            params = SamplingParams(
                temperature=TEMPERATURE, top_p=0.95, max_tokens=budget, min_tokens=1, stop=STOP,
                include_stop_str_in_output=True, skip_special_tokens=True, seed=seed,
            )
            request_id = f"{epoch}-{step}-{task_index}-{sample}-{turns}"
            gen_start = time.monotonic_ns()
            final, aborted, checked = None, None, 0
            stream = engine.generate({"prompt_token_ids": ids}, params, request_id)
            async for final in stream:
                produced = len(final.outputs[0].token_ids)
                if produced >= checked + DEGENERATE_CHECK_EVERY and not final.finished:
                    checked = produced
                    aborted = degenerate(final.outputs[0].text, final.outputs[0].token_ids)
                    if aborted:
                        break
            if aborted:
                await stream.aclose()
                try:
                    await engine.abort(request_id)
                except Exception:
                    pass
            gen_end = time.monotonic_ns()
            out = final.outputs[0]
            text = out.text
            ids = ids + list(out.token_ids)
            turns += 1  # SQLEnv.step increments before checking done
            turn = dict(turn=turns - 1, gen_start_s=(gen_start - t0) / 1e9, gen_end_s=(gen_end - t0) / 1e9,
                        input_tokens=len(ids) - len(out.token_ids), output_tokens=len(out.token_ids),
                        finish_reason="degenerate" if aborted else out.finish_reason, text=text)
            rec["turns"].append(turn)
            if aborted:
                rec["stop_reason"] = f"degenerate:{aborted}"
                break
            if out.finish_reason == "length":  # rollout budget exhausted mid-generation
                rec["stop_reason"] = "length"
                break
            if "<solution>" in text and "</solution>" in text:
                match = re.search(r"<solution>(.*?)</solution>", text, re.DOTALL)
                rec["solution"] = match.group(1).strip() if match else None
                rec["stop_reason"] = "solution"
                break
            if turns >= MAX_TURNS:
                rec["stop_reason"] = "max_turns"
                break
            match = re.search(r"<sql>(.*?)</sql>", text, re.DOTALL)
            obs, call = await tool_call(pool, db_file, match.group(1) if match else None, MAX_TURNS - turns)
            for key in ("submit_ns", "exec_start_ns", "exec_end_ns"):
                if key in call:
                    call[key.replace("_ns", "_s")] = (call.pop(key) - t0) / 1e9
            turn["tool"] = call
            ids = ids + tokenizer.encode(obs, add_special_tokens=False)
            turn["observation_tokens"] = len(ids) - turn["input_tokens"] - turn["output_tokens"]
    except Exception as exc:  # keep partial rollouts: their prefixes are still valid accesses
        rec["status"] = "error"
        rec["error"] = "".join(traceback.format_exception_only(exc)).strip()
    rec["start_s"] = (started - t0) / 1e9
    rec["end_s"] = (time.monotonic_ns() - t0) / 1e9
    rec["total_tokens"] = len(ids)
    return rec


def gold_check(rec, row, db_file):
    """Execution-match reward signal (SkyRL compares result sets). Recorded for sanity only."""
    if rec["solution"] is None:
        return None
    try:
        def rows(sql):
            conn = sqlite3.connect(f"file:{db_file}?mode=ro&immutable=1", uri=True)
            deadline = time.monotonic() + SQL_TIMEOUT_S
            conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
            try:
                return frozenset(conn.execute(sql).fetchall())
            finally:
                conn.close()
        return rows(rec["solution"]) == rows(row["reward_spec"]["ground_truth"])
    except Exception:
        return False


async def main_async(args):
    import pyarrow.parquet as pq
    import torch
    from vllm import AsyncEngineArgs
    try:
        from vllm import AsyncLLMEngine as Engine
    except ImportError:
        from vllm.v1.engine.async_llm import AsyncLLM as Engine

    rows = pq.read_table(args.dataset).to_pylist()
    db_root = args.databases
    db_files = []
    for row in rows:
        path = db_root / DB_SUBDIRS[row["data"]] / row["db_id"] / f"{row['db_id']}.sqlite"
        if not path.is_file():
            raise FileNotFoundError(path)
        db_files.append(path)
    orders = epoch_orders(len(rows), args.epochs)
    steps_per_epoch = len(rows) // args.batch_size
    out = args.output
    (out / "steps").mkdir(parents=True, exist_ok=True)
    config = dict(model=str(args.model.resolve()), dataset=str(args.dataset.resolve()),
                  dataset_sha256=hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
                  epochs=args.epochs, batch_size=args.batch_size, samples=args.samples,
                  steps_per_epoch=steps_per_epoch, max_turns=MAX_TURNS, max_rollout_tokens=MAX_ROLLOUT,
                  temperature=args.temperature, top_p=0.95, stop=STOP, shuffle_seed=42, sql_timeout_s=SQL_TIMEOUT_S,
                  read_only_databases=True, degenerate_check="non_latin>=40/800ch or distinct 8-grams<0.25/512tok",
                  concurrent_epochs=args.concurrent_epochs)
    config_path = out / "capture-config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise SystemExit("Capture settings differ from existing output; use a new --output")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    last_step = min(steps_per_epoch, args.max_steps or steps_per_epoch)
    todo = [(e, s) for e in range(args.rank, args.epochs, args.world_size) for s in range(last_step)
            if not (out / "steps" / f"e{e:02d}-s{s:02d}.jsonl").exists()]
    print(f"rank {args.rank}/{args.world_size}: {len(todo)} steps to capture", flush=True)
    if not todo:
        return
    engine = Engine.from_engine_args(AsyncEngineArgs(
        model=str(args.model.resolve()), dtype="bfloat16", max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_num_seqs=args.batch_size * args.samples * args.concurrent_epochs,
        enable_prefix_caching=True, seed=0, disable_log_stats=False,
    ))
    tokenizer = engine.get_tokenizer()
    if asyncio.iscoroutine(tokenizer):
        tokenizer = await tokenizer
    pool = ThreadPoolExecutor(max_workers=args.sql_threads, thread_name_prefix="sql")
    meta = dict(host=os.uname().nodename, gpu=torch.cuda.get_device_name(0), rank=args.rank,
                world_size=args.world_size, slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                sql_threads=args.sql_threads, concurrent_epochs=args.concurrent_epochs,
                gpu_memory_utilization=args.gpu_memory_utilization)

    async def log_stats():  # prints "GPU KV cache usage" lines for the memory check
        while True:
            await asyncio.sleep(5)
            try:
                await engine.do_log_stats()
            except Exception:
                return

    stats_task = asyncio.create_task(log_stats())
    lanes = {}
    for epoch, step in todo:
        lanes.setdefault(epoch, []).append(step)
    lane_epochs = sorted(lanes)
    groups = [lane_epochs[k::args.concurrent_epochs] for k in range(args.concurrent_epochs)]
    await asyncio.gather(*(run_lane([(e, s) for e in group for s in lanes[e]], engine, tokenizer, pool,
                                    rows, db_files, orders, meta, out, args) for group in groups if group))
    stats_task.cancel()
    pool.shutdown()


async def run_lane(work, engine, tokenizer, pool, rows, db_files, orders, meta, out, args):
    for epoch, step in work:
        tasks = orders[epoch][step * args.batch_size:(step + 1) * args.batch_size]
        t0 = time.monotonic_ns()
        unix0 = time.time_ns()
        coros = [rollout(engine, tokenizer, pool, rows[i], db_files[i], epoch, step, i, k, t0)
                 for i in tasks for k in range(args.samples)]
        records = await asyncio.gather(*coros)
        step_wall = (time.monotonic_ns() - t0) / 1e9
        failed = [r for r in records if r["status"] != "ok"]
        if len(failed) > len(records) // 2:  # systemic failure: do not checkpoint, so a rerun retries it
            raise RuntimeError(f"e{epoch:02d}-s{step:02d}: {len(failed)} rollouts failed, e.g. {failed[0]['error']}")
        loop = asyncio.get_running_loop()
        correct = await asyncio.gather(*(loop.run_in_executor(pool, gold_check, rec, rows[rec["task_index"]],
                                                              db_files[rec["task_index"]]) for rec in records))
        for rec, ok in zip(records, correct):
            rec["correct"] = ok
            rec["step_unix_ns"] = unix0
            rec["step_wall_s"] = step_wall
            rec["meta"] = meta
        path = out / "steps" / f"e{epoch:02d}-s{step:02d}.jsonl"
        partial = path.with_suffix(".partial")
        with partial.open("w") as stream:
            for rec in records:
                stream.write(json.dumps(rec) + "\n")
        partial.replace(path)
        calls = sum(1 for r in records for t in r["turns"] if t.get("tool", {}).get("kind") == "sql")
        errors = sum(r["status"] != "ok" for r in records)
        acc = sum(bool(r["correct"]) for r in records) / len(records)
        gen = sum(t["output_tokens"] for r in records for t in r["turns"])
        print(f"e{epoch:02d}-s{step:02d}: {len(records)} rollouts, {calls} sql calls, {errors} errors, "
              f"acc {acc:.3f}, {gen} gen tokens, {step_wall:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="SkyRL-SQL-653-data-newfmt train.parquet")
    parser.add_argument("--databases", type=Path, required=True, help="OmniSQL data/ directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--rank", type=int, default=int(os.getenv("SLURM_PROCID", "0")))
    parser.add_argument("--world-size", type=int, default=int(os.getenv("SLURM_NTASKS", "1")))
    parser.add_argument("--max-steps", type=int, default=0, help="capture only the first N steps of each epoch (smoke tests)")
    parser.add_argument("--temperature", type=float, default=0.6, help="SkyRL script 0.6; SkyRL default 1.0")
    parser.add_argument("--concurrent-epochs", type=int, default=1,
                        help="epoch step sequences run side by side in one engine")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--sql-threads", type=int, default=16)
    args = parser.parse_args()
    if not 0 <= args.rank < args.world_size:
        parser.error("invalid rank")
    global TEMPERATURE
    TEMPERATURE = args.temperature
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
