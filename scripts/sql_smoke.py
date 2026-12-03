"""Run two sampled SkyRL-SQL trajectories and replay their model-issued database calls."""
import asyncio
from contextlib import nullcontext
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sample_resources import gpu_command

root = Path(os.environ.get("TVCACHE_WORKLOAD_DIR", Path(__file__).resolve().parent)).resolve()
out = Path(os.environ.get("TRACE_DIR", "."))
clock = time.perf_counter
events = []
trace_io = dict(wall_s=0.0, cpu_s=0.0, bytes=0)
capture_only = os.environ.get("TRACE_CAPTURE_ONLY") == "1"
checkpoint_dir = os.environ.get("TRACE_CHECKPOINT_DIR")
epoch = 0
task = "skyrl-sql-train-1"
snapshot = Path(os.environ.get("MODEL_SNAPSHOT", "."))
db = root / "sql-data/data/spider/database/student_1/student_1.sqlite"


def write_trace(name, value, append=False):
    started, cpu = clock(), time.process_time()
    payload = (json.dumps(value, indent=None if append else 2) + "\n").encode()
    with (out / name).open("ab" if append else "wb") as stream:
        trace_io["bytes"] += stream.write(payload)
    trace_io["wall_s"] += clock() - started
    trace_io["cpu_s"] += time.process_time() - cpu


def log(event):
    event["task_id"] = task
    event["epoch"] = epoch
    event["monotonic_ns"] = time.monotonic_ns()
    event["unix_ns"] = time.time_ns()
    events.append(event)
    write_trace("events.jsonl", event, append=True)


def execute(query, database=None):
    # Read-only workload. Restrict SQLite operations to query evaluation.
    permitted = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
    start = clock()
    cpu_clock = time.process_time if database is None else time.thread_time
    cpu = cpu_clock()
    conn = sqlite3.connect((database or db).as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        conn.set_authorizer(lambda op, a, b, c, d: sqlite3.SQLITE_OK if op in permitted else sqlite3.SQLITE_DENY)
        conn.set_progress_handler(lambda: int(clock() - start > 5), 1000)
        rows = conn.execute(query).fetchmany(51)
        result = json.dumps(dict(rows=rows[:50], truncated=len(rows)>50), default=str)
    except (sqlite3.Error, sqlite3.Warning) as exc:
        result = json.dumps(dict(error=str(exc)))
    finally:
        conn.close()
    return result, clock()-start, cpu_clock()-cpu


async def call(client, phase, rollout, turn, kind, sql):
    key = json.dumps([kind, sql], ensure_ascii=False)
    started = clock()
    value, lookup, insert = None, 0, 0
    if client is not None:
        async with await client.find(task, [key]) as found:
            value = found.value
        lookup = clock()-started
    hit = value is not None
    sql_wall = sql_cpu = 0
    if not hit:
        value, sql_wall, sql_cpu = execute(sql)
        if client is not None:
            before_insert = clock()
            await client.insert(task, [key], value, None, round(sql_wall*1000))
            insert = clock() - before_insert
    elapsed = clock()-started
    log(dict(event="tool", phase=phase, rollout=rollout, turn=turn, kind=kind, sql=sql, hit=hit,
             task_id=task, key=[key], start_monotonic_s=started, lookup_s=lookup, insert_s=insert, sql_wall_s=sql_wall, sql_cpu_s=sql_cpu, total_s=elapsed, result=value))
    return value


async def run():
    global task, db, epoch
    if not capture_only:
        from tvclient import TVCacheClient

    rows = pq.read_table(root / "sql-data/train.parquet").to_pylist()
    if checkpoint_dir:
        if not capture_only:
            raise ValueError("Resumable captures require TRACE_CAPTURE_ONLY=1")
        checkpoints = Path(checkpoint_dir)
        checkpoints.mkdir(parents=True, exist_ok=True)
        first = int(os.environ["TRACE_TASK_START"])
        last = min(int(os.environ["TRACE_TASK_END"]), len(rows))
        epochs = int(os.environ.get("TRACE_EPOCHS", "10"))
        per_task = int(os.environ.get("TRACE_PER_TASK", "5"))
        if not (0 <= first < last and epochs > 0 and per_task > 0):
            raise ValueError("Invalid task range or rollout counts")
        databases = {path.stem: path for path in (root / "sql-data/data").rglob("*.sqlite")}
        work = [(e, i, r, checkpoints / f"{e:02d}-{i:04d}-{r:02d}.jsonl")
                for e in range(epochs) for i in range(first, last) for r in range(per_task)]
        work = [item for item in work if not item[3].exists()]
        if not work:
            print("All requested rollouts already checkpointed", flush=True)
            return
    else:
        work = [(0, 1, rollout, None) for rollout in range(2)]
    completed = 0
    tok = AutoTokenizer.from_pretrained(snapshot)
    model = AutoModelForCausalLM.from_pretrained(snapshot, torch_dtype=torch.bfloat16).to("cuda").eval()
    uuids = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True).splitlines()
    cuda_uuid = str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    device_uuid = uuids[0] if len(uuids) == 1 else next(u for u in uuids if u.removeprefix("GPU-") == cuda_uuid)
    torch.cuda.synchronize()
    start, cpu = clock(), time.process_time()
    with (out / "gpu.csv").open("w") as fp:
        sampler = subprocess.Popen(gpu_command(device_uuid, 200), stdout=fp)
        try:
            connection = nullcontext() if capture_only else TVCacheClient(host="127.0.0.179")
            async with connection as client:
                if client is not None:
                    assert not await client.dump_all()
                for epoch, task_index, rollout, checkpoint in work:
                    row = rows[task_index]
                    if checkpoint_dir:
                        task = f"skyrl-sql-train-{task_index}"
                        db = databases[row["db_id"]]
                    first_event = len(events)
                    torch.manual_seed(42 + rollout + 100 * (task_index - 1) + 100000 * epoch if checkpoint_dir else 42 + rollout)
                    conversation = list(row["prompt"])
                    budget = 3000
                    for turn in range(6):
                        inputs = tok.apply_chat_template(conversation, add_generation_prompt=True, return_tensors="pt").to("cuda")
                        with torch.inference_mode():
                            st = clock()
                            output = model.generate(inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=min(768,budget),
                                do_sample=True, temperature=0.6, top_p=0.95, stop_strings=["</sql>", "</solution>"],
                                tokenizer=tok, pad_token_id=tok.eos_token_id)
                            torch.cuda.synchronize()
                            model_time = clock()-st
                        ids = output[0, inputs.shape[1]:]
                        action = tok.decode(ids,skip_special_tokens=True)
                        log(dict(event="generation",rollout=rollout,turn=turn,start_monotonic_s=st,wall_s=model_time,input_tokens=inputs.shape[1],
                                 output_tokens=len(ids),text=action))
                        budget -= len(ids)
                        conversation.append(dict(role="assistant",content=action))
                        match = re.search(r"<(sql|solution)>(.*?)</\1>",action,re.S)
                        if match:
                            kind, query = match.groups()
                            value = await call(client,"sample",rollout,turn,kind,query.strip())
                            if kind=="solution":
                                actual, target = json.loads(value), json.loads(execute(row["sql"])[0])
                                log(dict(event="answer",rollout=rollout,correct=actual==target and "rows" in actual))
                                break
                        else:
                            value = "Invalid format. Use <sql> or <solution>."
                        conversation.append(dict(role="user",content=f"<observation>{value}\n<reminder>You have {5-turn} turns left.</reminder></observation>"))
                        if budget <= 0:
                            break
                    completed += 1
                    if checkpoint is not None:
                        partial = checkpoint.with_suffix(".partial")
                        with partial.open("w") as stream:
                            for event in events[first_event:]:
                                stream.write(json.dumps(event) + "\n")
                        partial.replace(checkpoint)
                        if completed == 1 or completed % 10 == 0 or completed == len(work):
                            print(f"Checkpointed {completed}/{len(work)} remaining rollouts", flush=True)
                elapsed, proc_cpu = clock()-start,time.process_time()-cpu
                sampled_trace_io = trace_io.copy()
                graph_dump_wall_s = 0.0
                sampler.terminate()
                sampler.wait()
                sampled = [e for e in events if e["event"]=="tool"]
                if not checkpoint_dir:
                    assert sampled, "Model did not emit any SQL"
                if client is not None:
                    dump_started = clock()
                    graph = await client.dump_all()
                    graph_dump_wall_s += clock() - dump_started
                    write_trace("tcg-sampled.json", graph)
                    for e in sampled:
                        baseline,wall,cpu_s = execute(e["sql"])
                        value = await call(client,"replay",e["rollout"],e["turn"],e["kind"],e["sql"])
                        assert events[-1]["hit"] and value==baseline==e["result"]
                        log(dict(event="uncached_replay",wall_s=wall,cpu_s=cpu_s))
                    dump_started = clock()
                    graph = await client.dump_all()
                    graph_dump_wall_s += clock() - dump_started
                    write_trace("tcg-after-replay.json", graph)
        finally:
            sampler.terminate()
            sampler.wait()
    gpu = [(r.split(",")[0].strip(),float(r.split(",")[2])) for r in (out/"gpu.csv").read_text().splitlines() if r.count(",") == 6]
    assert gpu, "No GPU activity samples"
    generations = [e for e in events if e["event"]=="generation"]
    replay = [e for e in events if e.get("phase")=="replay"]
    baseline = sum(e["wall_s"] for e in events if e["event"]=="uncached_replay")
    # Sample count weighting assumes uniform polling. The NVML utilization window is coarser than the polling period.
    mean_util = sum(u for _,u in gpu)/len(gpu)/100
    nodes = []
    if not capture_only:
        graph = json.loads((out/"tcg-sampled.json").read_text())[task]
        nodes = list(graph["root"]["children"].values())
        assert len(nodes) == len({(e["kind"],e["sql"]) for e in sampled})
        assert sum(n["number_of_cache_hits"] for n in nodes) == sum(e["hit"] for e in sampled)
    database_hash = None if checkpoint_dir else hashlib.sha256(db.read_bytes()).hexdigest()
    (out/"metrics.json").write_text(json.dumps(dict(capture_only=capture_only, trace_io=trace_io, sampled_trace_io=sampled_trace_io, graph_dump_wall_s=graph_dump_wall_s, tcg_nodes=len(nodes),model=snapshot.name,task=None if checkpoint_dir else task,db_sha256=database_hash,
        gpu=torch.cuda.get_device_name(),gpu_uuid=device_uuid, sampled_rollouts=completed,generated_tool_calls=len(sampled),
        sampled_hits=sum(e["hit"] for e in sampled),sampled_wall_s=elapsed,client_process_cpu_s=proc_cpu,
        sql_wall_s=sum(e["sql_wall_s"] for e in sampled),sql_cpu_s=sum(e["sql_cpu_s"] for e in sampled),
        trace_insert_wall_s=sum(e["insert_s"] for e in sampled), lookup_wall_s=sum(e["lookup_s"] for e in sampled),model_generation_wall_s=sum(e["wall_s"] for e in generations),
        generated_tokens=sum(e["output_tokens"] for e in generations),gpu_utilization_samples=len(gpu),
        peak_gpu_used_mib=max(int(r.split(",")[4]) for r in (out/"gpu.csv").read_text().splitlines() if r.count(",") == 6),
        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(), torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        graph_entry_bytes=sum(n["size_in_bytes"] for n in nodes), gpu_active_s_est=mean_util*elapsed,gpu_idle_s_est=(1-mean_util)*elapsed,
        replay_cache_hits=len(replay),uncached_replay_sql_s=baseline,cached_replay_s=sum(e["total_s"] for e in replay),
        replay_net_savings_s=baseline-sum(e["total_s"] for e in replay),external_api_calls=0,
        monetary_savings=None), indent=2) + "\n")

if __name__ == "__main__":
    if not {"TRACE_DIR", "MODEL_SNAPSHOT"} <= os.environ.keys():
        raise SystemExit("Set TRACE_DIR and MODEL_SNAPSHOT before running the smoke test")
    asyncio.run(run())
