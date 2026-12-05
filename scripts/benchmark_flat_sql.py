"""Replay read-only SQL with a flat LRU cache and optionally audit Rust decisions."""

import argparse
from collections import Counter, OrderedDict
from itertools import islice
import json
from pathlib import Path

from tvcache_eval.trace import TraceError, load_trace, read_jsonl


# The server charges five 8-byte or 4-byte fields totaling 32 bytes, plus the
# 1-byte TTL-present flag. The SQL export adds the serialized key and value.
SQL_ENTRY_FIXED_BYTES = 33


def benchmark(trace, capacity_bytes, limit_events=None, tree_decisions=None):
    entries = {}
    lookup_keys = set()
    catalog_key_bytes = catalog_value_bytes = 0
    for node_id, node in trace.nodes.items():
        call = node["tool_call"]
        if (call["tool"] != "sql" or call["mutates_state"] or node["parent_id"] is not None
                or node["snapshot_candidate"] is not None):
            raise TraceError(f"{node_id}: flat SQL replay requires read-only SQL root entries")

        arguments = call.get("arguments")
        query = arguments.get("sql") if isinstance(arguments, dict) else None
        if not isinstance(query, str):
            raise TraceError(f"{node_id}: missing SQL query")
        key_bytes = len(node["key"][0].encode("utf-8"))
        value_bytes = node["value_bytes"]
        charge = key_bytes + value_bytes + SQL_ENTRY_FIXED_BYTES
        if charge != node["cache_entry_bytes"]:
            raise TraceError(f"{node_id}: computed charge {charge} differs from trace charge "
                             f"{node['cache_entry_bytes']}")
        # One trace supplies a fixed database for each task. Never share across tasks.
        key = (node["task_id"], query)
        if key in lookup_keys:
            raise TraceError(f"{node_id}: duplicate task-scoped SQL query")
        lookup_keys.add(key)
        entries[node_id] = (key, charge, node["runtime_ms"])
        catalog_key_bytes += key_bytes
        catalog_value_bytes += value_bytes

    resident = OrderedDict()
    used = peak = requests = hits = admissions = bypasses = evicted_entries = 0
    gross_tool_ms_saved = 0.0
    for event in islice(trace.events, limit_events):
        node_id = event["node_id"]
        key, charge, runtime_ms = entries[node_id]
        requests += 1
        hit = key in resident
        admit = not hit and charge <= capacity_bytes
        evicted = []
        if hit:
            resident.move_to_end(key)
            hits += 1
            gross_tool_ms_saved += runtime_ms
        elif admit:
            while used + charge > capacity_bytes:
                _, (victim, victim_charge) = resident.popitem(last=False)
                used -= victim_charge
                evicted.append(victim)
            evicted_entries += len(evicted)
            resident[key] = (node_id, charge)
            used += charge
            peak = max(peak, used)
            admissions += 1
        else:
            bypasses += 1

        if tree_decisions is not None:
            actual = dict(event_index=event["event_index"], node_id=node_id, hit=hit,
                          admit=admit, evict=evicted, store_snapshot=False)
            expected = next(tree_decisions, None)
            if expected != actual:
                raise TraceError(f"event {event['event_index']}: flat/tree decision mismatch "
                                 f"(flat {actual}, tree {expected})")
    if tree_decisions is not None and next(tree_decisions, None) is not None:
        raise TraceError("tree decision log has extra events")

    catalog_fixed_bytes = len(entries) * SQL_ENTRY_FIXED_BYTES
    return dict(workload=trace.name, policy="flat-lru", capacity_bytes=capacity_bytes,
                requests=requests, hits=hits, misses=requests - hits, admissions=admissions,
                bypassed_oversized=bypasses, evicted_entries=evicted_entries,
                peak_bytes=peak, final_bytes=used, gross_tool_ms_saved=gross_tool_ms_saved,
                catalog_entries=len(entries), catalog_key_bytes=catalog_key_bytes,
                catalog_value_bytes=catalog_value_bytes, catalog_fixed_bytes=catalog_fixed_bytes,
                catalog_bytes=catalog_key_bytes + catalog_value_bytes + catalog_fixed_bytes,
                matched_tree_decisions=requests if tree_decisions is not None else None)


def audit_raw_steps(trace, directory):
    steps = sorted(directory.glob("*.jsonl"))
    if not steps:
        raise TraceError(f"{directory}: no raw step JSONL files")
    nodes_by_query = {(node["task_id"], node["tool_call"]["arguments"]["sql"]): node
                      for node in trace.nodes.values()}
    expected_calls = Counter(event["node_id"] for event in trace.events)
    actual_calls = Counter()
    task_databases = {}
    rollouts = other_tool_records = 0
    for step in steps:
        for rollout in read_jsonl(step):
            rollouts += 1
            task = rollout["task_id"]
            database = rollout["db_id"]
            if task_databases.setdefault(task, database) != database:
                raise TraceError(f"{step}: task {task} uses multiple databases")
            for turn in rollout["turns"]:
                tool = turn.get("tool")
                if tool is None:
                    continue
                if tool["kind"] != "sql":
                    other_tool_records += 1
                    continue
                node = nodes_by_query.get((task, tool["sql"]))
                if node is None:
                    raise TraceError(f"{step}: SQL call for task {task} is absent from the trace")
                length = len(tool["result"].encode("utf-8"))
                if length != tool["result_bytes"] or length != node["value_bytes"]:
                    raise TraceError(f"{step}: raw result length differs for node {node['node_id']}")
                actual_calls[node["node_id"]] += 1
    if actual_calls != expected_calls:
        raise TraceError("raw SQL call counts differ from trace counts")
    return dict(rollouts=rollouts, sql_calls=sum(actual_calls.values()),
                unique_sql_results=len(actual_calls), non_sql_tool_records=other_tool_records,
                unique_result_bytes=sum(trace.nodes[node_id]["value_bytes"]
                                        for node_id in actual_calls))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("budget_mib", type=int)
    parser.add_argument("--limit-events", type=int)
    parser.add_argument("--tree-decisions", type=Path, help="matching Rust LRU decision JSONL")
    parser.add_argument("--raw-steps", type=Path, help="audit the full capture's raw step JSONL directory")
    args = parser.parse_args()
    if args.budget_mib < 0 or (args.limit_events is not None and args.limit_events < 1):
        parser.error("budget must be nonnegative and event limit must be positive")
    try:
        trace = load_trace(args.trace)
        decisions = read_jsonl(args.tree_decisions) if args.tree_decisions is not None else None
        report = benchmark(trace, args.budget_mib * 1024**2, args.limit_events, decisions)
        if args.raw_steps is not None:
            report["raw_capture_audit"] = audit_raw_steps(trace, args.raw_steps)
    except TraceError as exc:
        parser.exit(1, f"error: {exc}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
