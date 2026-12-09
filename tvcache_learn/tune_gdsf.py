"""Tune GdsfPolicy parameters by grid search on TRAIN traces only.

python -m tvcache_learn.tune_gdsf --train TRACE_DIR[:MIB,MIB] ... --out params.json [--snapshots]

Every grid point is replayed on every train trace and budget; the objective is
the mean of net tool time saved / the trace's repeat tool time (as in
fit_linear), scored by tvcache_eval. With --snapshots, results and snapshots
share the budget, GDSF picks its own snapshots (`--snapshot-rule=policy`) and
snapshots are created in the background (`snapshot_timing="async"`).
Writes the best parameters plus the full grid (OUT with .csv suffix).
"""

import argparse
import csv
import itertools
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .common import run_replay, score, trace_stats

SNAPSHOT_GRID = dict(snapshot_factor=[0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0], chain=[True, False],
                     snapshot_weight=[0.0, 0.5, 1.0, 2.0], min_value_ms=[1.0])
RESULT_GRID = dict(snapshot_factor=[1.0], chain=[True], snapshot_weight=[1.0],
                   min_value_ms=[0.01, 0.1, 1.0, 10.0, 100.0])


def run_one(job):
    trace, mib, params, snapshots, cost = job
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(params, f)
    try:
        extra = ["--snapshot-rule=policy"] if snapshots else []
        _, log = run_replay(trace, "gdsf", mib, model=f.name, extra=extra, decisions=True)
    finally:
        os.unlink(f.name)
    m = score(trace, mib, log, snapshots=snapshots, timing="async" if snapshots else "blocking", **cost)
    ceiling = trace_stats(trace)["repeat_tool_time_ms"]
    return dict(trace=trace, mib=mib, **params, saved_frac=m["net_time_saved_ms"] / ceiling,
                speedup=m["speedup"], hit_rate=m["hit_rate"], snapshots=m["snapshot_creations"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", action="append", required=True, metavar="TRACE_DIR:MIB,MIB")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--snapshots", action="store_true")
    p.add_argument("--jobs", type=int, default=os.cpu_count())
    p.add_argument("--hit-execution", choices=["lazy", "background"], default="lazy")
    p.add_argument("--prefork", action="store_true")
    args = p.parse_args(argv)
    grid = SNAPSHOT_GRID if args.snapshots else RESULT_GRID
    points = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    runs = [(trace, int(mib)) for spec in args.train for trace, budgets in [spec.rsplit(":", 1)]
            for mib in budgets.split(",")]
    cost = dict(hit_execution=args.hit_execution, prefork=args.prefork)
    jobs = [(str(Path(t).resolve()), m, params, args.snapshots, cost) for params in points for t, m in runs]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(run_one, jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = list(grid)
    mean = {}
    for row in rows:
        mean.setdefault(tuple(row[k] for k in keys), []).append(row["saved_frac"])
    ranked = sorted(mean.items(), key=lambda kv: -sum(kv[1]) / len(kv[1]))
    for values, fracs in ranked[:5]:
        print(f"{dict(zip(keys, values))}  mean saved/ceiling {sum(fracs) / len(fracs):.4f}")
    best = dict(zip(keys, ranked[0][0]))
    args.out.write_text(json.dumps(best, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
