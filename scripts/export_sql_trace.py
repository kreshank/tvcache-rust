"""Export recorded tool accesses to the Rust replay wire schema."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time


def export(source, output, checkpoints=False, model_revision=None, workload="skyrl-sql"):
    wall_start, cpu_start = perf_counter(), process_time()
    if checkpoints:
        if not model_revision:
            raise ValueError("Checkpoint export requires a pinned model revision")
        files = sorted(source.glob("*.jsonl"))
        metrics = {"model": model_revision}
        events = []
        for file in files:
            with file.open() as stream:
                events.extend(event for event in map(json.loads, stream) if event["event"] == "tool")
        # The checkpoints were captured across nodes with distinct monotonic clocks.
        events.sort(key=lambda event: event["unix_ns"] - round(event["total_s"] * 1e9))
    else:
        metrics = json.loads((source / "metrics.json").read_text())
        events = map(json.loads, (source / "events.jsonl").read_text().splitlines())
    graph_path = source / "tcg-sampled.json"
    graphs = json.loads(graph_path.read_text()) if graph_path.exists() else {}
    nodes, accesses, history, last_by_rollout = {}, [], {}, {}
    prefix_by_rollout = {}
    children = defaultdict(set)
    subtree_counts = Counter()
    subtree_last = {}
    elapsed_ms = 0.0
    origin_s = None
    timing = "monotonic tool start"
    for event in events:
        if event.get("phase") == "replay" or event["event"] == "uncached_replay":
            continue
        if event.get("phase") != "sample":
            elapsed_ms += 1000 * event.get("wall_s", 0)
            continue
        task = event.get("task_id") or metrics["task"]
        epoch = event.get("epoch", 0)
        rollout = json.dumps([task, epoch, event["rollout"]], separators=(",", ":"))
        parent = prefix_by_rollout.get(rollout)
        graph = graphs[task]["root"]["children"] if task in graphs else {}
        call = event.get("tool_call")
        server_key = None
        if call is None:
            server_key = event.get("key", [json.dumps([event["kind"], event["sql"]], ensure_ascii=False)])[0]
            call = {"tool": event["kind"], "arguments": {"sql": event["sql"]}, "mutates_state": False}
        key = json.dumps(call, sort_keys=True, separators=(",", ":"))
        path = [*nodes[parent]["key"], key] if parent is not None else [key]
        if checkpoints:
            timing = "cross-node wall clock, estimated tool starts"
            start_ns = event["unix_ns"] - round(event["total_s"] * 1e9)
            if origin_s is None:
                origin_s = start_ns
            time_ms = (start_ns - origin_s) / 1e6
        elif "start_monotonic_s" in event:
            start_s = event["start_monotonic_s"]
            if origin_s is None:
                origin_s = start_s
            time_ms = 1000 * (start_s - origin_s)
        else:
            timing = "cumulative recorded durations (legacy)"
            time_ms = elapsed_ms
        elapsed_ms += 1000 * event["total_s"]
        index = len(accesses)
        node_id = hashlib.sha256(json.dumps([task, key if parent is None else path]).encode()).hexdigest()
        count, last_index, last_ms = history.get(node_id, (0, None, None))
        features = dict(access_count_before=count, last_access_index=last_index,
                        events_since_last_access=None if last_index is None else index-last_index,
                        events_since_subtree_access=index-subtree_last[node_id] if node_id in subtree_last else None,
                        time_since_last_access_ms=None if last_ms is None else time_ms-last_ms,
                        observed_children_before=len(children[node_id]),
                        observed_parent_children_before=len(children[parent]),
                        stateful_prefix_depth=len(path)-1, subtree_access_count_before=subtree_counts[node_id])
        history[node_id] = count + 1, index, time_ms
        if node_id not in nodes:
            if event["hit"]:
                raise ValueError("First access was a hit with no uncached execution cost")
            value_bytes = len(event["result"].encode())
            snapshot = event.get("snapshot_candidate")  # measured by the capture (terminal tools)
            nodes[node_id] = dict(
                node_id=node_id, task_id=task, depth=len(path), parent_id=parent, key=path,
                first_seen_event=index, cache_entry_bytes=(
                    graph[server_key]["size_in_bytes"] - len(server_key.encode()) + len(key.encode())
                    if server_key in graph else len(key.encode()) + value_bytes + 33
                ) + (snapshot["handle_bytes"] if snapshot else 0), value_bytes=value_bytes, runtime_ms=1000 * event.get("tool_wall_s", event.get("sql_wall_s", 0)),
                tool_cost_usd=0, snapshot_candidate=snapshot,
                tool_call=call,
            )
        if parent is not None:
            children[parent].add(node_id)
        ancestor = node_id
        while ancestor is not None:
            subtree_counts[ancestor] += 1
            subtree_last[ancestor] = index
            ancestor = nodes[ancestor]["parent_id"]
        if call["mutates_state"]:
            prefix_by_rollout[rollout] = node_id
        previous = last_by_rollout.get(rollout)
        step = 0
        if previous is not None:
            previous["is_last"] = False
            step = previous["step"] + 1
        access = dict(event="access", event_index=index, time_ms=time_ms, task_id=task,
                      node_id=node_id, rollout_id=rollout, step=step, phase=epoch,
                      features=features, is_last=True)
        accesses.append(access)
        last_by_rollout[rollout] = access
    if not accesses:
        raise ValueError("No model-generated accesses")
    output.mkdir(parents=True)
    byte_count = 0
    for name, records in (("nodes.jsonl", nodes.values()), ("events.jsonl", accesses)):
        with (output / name).open("wb") as stream:
            for record in records:
                byte_count += stream.write((json.dumps(record) + "\n").encode())
    manifest = dict(format="tvcache-synthetic-v1", source=f"{workload}-model-rollouts",
                    source_run=source.name, model_revision=metrics["model"],
                    database_sha256=metrics.get("db_sha256"), event_time_basis=timing,
                    entry_bytes_basis="result-only server charge adjusted to the replay key encoding",
                    events=len(accesses), nodes=len(nodes), output_jsonl_bytes=byte_count,
                    export_wall_s=perf_counter()-wall_start, export_cpu_s=process_time()-cpu_start)
    if checkpoints:
        manifest["completed_rollouts"] = len(files)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoints", action="store_true", help="read completed rollout files")
    parser.add_argument("--model-revision")
    parser.add_argument("--workload", default="skyrl-sql")
    args = parser.parse_args()
    export(args.run, args.output, args.checkpoints, args.model_revision, args.workload)
