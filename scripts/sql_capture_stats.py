"""Summarize a sql_rollouts.py capture: per-epoch unbounded-cache hit rates and trace shape.

Hit rates use exact (task, SQL) matches in step order; within a step, calls are ordered by
measured tool start time. "persistent" keeps the cache across epochs (as during training);
"per-epoch" clears it at each epoch boundary. Compare with TVCache Figure 5(a): 27.0%-57.2%
per epoch, 33.11% average.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    files = sorted((args.capture / "steps").glob("e*-s*.jsonl"))
    persistent, fresh = set(), set()
    per_epoch = defaultdict(Counter)
    stops, rollouts, step_walls = Counter(), 0, []
    current_epoch = None
    for path in files:
        records = [json.loads(line) for line in path.open()]
        epoch = records[0]["epoch"]
        if epoch != current_epoch:
            fresh, current_epoch = set(), epoch
        step_walls.append(records[0]["step_wall_s"])
        calls = []
        for rec in records:
            rollouts += 1
            stops[rec["stop_reason"].split(":")[0]] += 1
            per_epoch[epoch]["correct"] += bool(rec["correct"])
            per_epoch[epoch]["rollouts"] += 1
            for turn in rec["turns"]:
                call = turn.get("tool")
                if call and call["kind"] == "sql":
                    calls.append((call["exec_start_s"], rec["task_id"], call["sql"]))
        for _, task, sql in sorted(calls):
            key = (task, sql)
            stats = per_epoch[epoch]
            stats["calls"] += 1
            stats["hit_persistent"] += key in persistent
            stats["hit_fresh"] += key in fresh
            persistent.add(key)
            fresh.add(key)
    print(f"{len(files)} steps, {rollouts} rollouts, stop reasons {dict(stops)}")
    print(f"step wall s: mean {sum(step_walls) / len(step_walls):.1f}, max {max(step_walls):.1f}, "
          f"total {sum(step_walls) / 60:.1f} min")
    print("epoch  rollouts  sql_calls  hit%(persistent)  hit%(per-epoch)  acc%")
    totals = Counter()
    for epoch, s in sorted(per_epoch.items()):
        totals.update(s)
        print(f"{epoch:5d}  {s['rollouts']:8d}  {s['calls']:9d}  {100 * s['hit_persistent'] / s['calls']:16.1f}"
              f"  {100 * s['hit_fresh'] / s['calls']:15.1f}  {100 * s['correct'] / s['rollouts']:4.1f}")
    print(f"  all  {totals['rollouts']:8d}  {totals['calls']:9d}  {100 * totals['hit_persistent'] / totals['calls']:16.1f}"
          f"  {100 * totals['hit_fresh'] / totals['calls']:15.1f}  {100 * totals['correct'] / totals['rollouts']:4.1f}")


if __name__ == "__main__":
    main()
