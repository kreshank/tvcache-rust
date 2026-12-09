"""Split a tvcache-synthetic-v1 trace by task into train/val/test sub-traces.

python -m tvcache_learn.split_trace SRC OUT --fractions 0.6 0.1 0.3 --seed 0
python -m tvcache_learn.split_trace SRC OUT --folds 3 --seed 0   # OUT/fold{k}/{train,test}

With --folds K, tasks are shuffled with the seed and dealt into K disjoint folds;
fold k's test is that fold and its train is every other task, so each task is
tested exactly once.

Each sub-trace keeps its tasks' events in original order, renumbered from 0,
with original timestamps. Stored per-event history features are dropped: they
depend on numbering, Rust replay recomputes them, and tvcache_eval only checks
fields that are present. Every output is validated before the command returns.
"""

import argparse
import json
import math
import random
from pathlib import Path

from tvcache_eval.trace import load_trace

NAMES = ("train", "val", "test")


def split_tasks(tasks, fractions, seed):
    if len(fractions) != len(NAMES) or any(f <= 0 for f in fractions) or not math.isclose(sum(fractions), 1.0):
        raise ValueError("need three positive fractions that sum to 1")
    order = sorted(tasks)
    random.Random(seed).shuffle(order)
    bounds = [round(sum(fractions[:i]) * len(order)) for i in range(len(NAMES))] + [len(order)]
    parts = [set(order[a:b]) for a, b in zip(bounds, bounds[1:])]
    if any(not p for p in parts):
        raise ValueError(f"{len(order)} tasks are too few for fractions {fractions}")
    return parts


def fold_tasks(tasks, folds, seed):
    """K disjoint, near-equal task sets covering every task."""
    if folds < 2:
        raise ValueError("need at least two folds")
    order = sorted(tasks)
    random.Random(seed).shuffle(order)
    if len(order) < folds:
        raise ValueError(f"{len(order)} tasks are too few for {folds} folds")
    return [set(order[k::folds]) for k in range(folds)]


def read_jsonl(path):
    with open(path) as stream:
        return [json.loads(line) for line in stream]


def write_jsonl(path, rows):
    with open(path, "w") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def subtrace(nodes, events, tasks):
    """(nodes, events) of `tasks`, renumbered; nodes ordered by first use."""
    kept, first_seen = [], {}
    for event in events:
        if event["task_id"] in tasks:
            index = len(kept)
            first_seen.setdefault(event["node_id"], index)
            row = {k: v for k, v in event.items() if k != "features"}
            row["event_index"] = index
            kept.append(row)
    by_id = {n["node_id"]: n for n in nodes}
    return [{**by_id[nid], "first_seen_event": i} for nid, i in first_seen.items()], kept


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fractions", nargs=3, type=float, default=[0.6, 0.1, 0.3])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--folds", type=int, help="k-fold by task instead of train/val/test fractions")
    args = parser.parse_args(argv)
    nodes = read_jsonl(args.src / "nodes.jsonl")
    events = read_jsonl(args.src / "events.jsonl")
    manifest_path = args.src / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"format": "tvcache-synthetic-v1"}
    all_tasks = {n["task_id"] for n in nodes}
    if args.folds:
        folds = fold_tasks(all_tasks, args.folds, args.seed)
        outputs = []
        for k, test in enumerate(folds):
            outputs += [(f"fold{k}/train", all_tasks - test), (f"fold{k}/test", test)]
    else:
        outputs = list(zip(NAMES, split_tasks(all_tasks, args.fractions, args.seed)))
    for name, tasks in outputs:
        out = args.out / name
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").unlink(missing_ok=True)
        sub_nodes, sub_events = subtrace(nodes, events, tasks)
        write_jsonl(out / "nodes.jsonl", sub_nodes)
        write_jsonl(out / "events.jsonl", sub_events)
        meta = {k: v for k, v in manifest.items() if k != "files_sha256"}
        meta.update(events=len(sub_events), nodes=len(sub_nodes),
                    split={"source": str(args.src.resolve()), "name": name, "seed": args.seed,
                           "fractions": None if args.folds else args.fractions, "folds": args.folds,
                           "tasks": sorted(tasks)})
        (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        stats = {k: v for k, v in load_trace(out).validation.items() if k not in ("valid", "sha256_verified")}
        (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
        load_trace(out)  # recheck with the summary in place
        print(f"{name:<11} {len(tasks):>4} tasks {len(sub_events):>7} events {len(sub_nodes):>6} nodes "
              f"{stats['unique_cache_entry_bytes'] / 2**20:7.2f} MiB", flush=True)


if __name__ == "__main__":
    main()
