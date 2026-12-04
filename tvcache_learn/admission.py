"""Learned admission: collect rows, train a reuse classifier, tune, evaluate.

python -m tvcache_learn.admission collect SPLIT.json runs/adm/dumps
python -m tvcache_learn.admission train runs/adm/dumps --horizon 1000 --out runs/adm/models/h1000.json
python -m tvcache_learn.admission tune SPLIT.json runs/adm/models --out runs/adm/tuned
python -m tvcache_learn.admission evaluate SPLIT.json --tuned runs/adm/tuned --out results/admission-sql/summary.csv

Budgets are fractions of each trace's unique entry bytes, passed to replay in
KiB, so small sub-traces still get tight budgets. Rows come from
`replay --admission=record:FILE` with LRU as the behavior policy. The label is
"this node is requested again within H events", from the trace's future;
never-again rows are negative. Tuned files are keyed by fraction (f0.05.json)
because one fraction is a different size on val and test.
"""

import argparse
import copy
import functools
import json
import math
import os
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .common import load_split, run_replay
from .dataset import trace_index

DUMP_FORMAT = "tvcache-admissions-v1"
MODEL_FORMAT = "tvcache-admission-v1"


def read_fractions(split):
    return json.loads(Path(split).read_text())["budget_fractions"]


def budgets_kib(trace_dir, fractions):
    total = json.loads((Path(trace_dir) / "summary.json").read_text())["unique_cache_entry_bytes"]
    return {f: max(1, math.ceil(f * total / 1024)) for f in fractions}


@functools.lru_cache(maxsize=8)
def positions_of(trace_dir):
    return trace_index(trace_dir)[0]


def load_rows(paths):
    """Features, next-request distance (inf if never) and feature names."""
    xs, distance, names = [], [], None
    for path in paths:
        with Path(path).open() as stream:
            header = json.loads(next(stream))
            if header.get("format") != DUMP_FORMAT:
                raise ValueError(f"{path}: not an admission dump")
            if names is None:
                names = header["feature_names"]
            elif header["feature_names"] != names:
                raise ValueError(f"{path}: feature names differ from earlier dumps")
            positions = positions_of(str(header["trace_dir"]))
            for line in stream:
                row = json.loads(line)
                seen = positions[row["node_id"]]
                k = bisect_right(seen, row["event_index"])
                distance.append(seen[k] - row["event_index"] if k < len(seen) else math.inf)
                xs.append(row["x"])
    return np.asarray(xs, dtype=np.float32), np.asarray(distance, dtype=np.float64), names


def labels(distance, horizon):
    return (distance <= horizon).astype(np.float32)


def collect(args):
    splits, _ = load_split(args.split)
    fractions = read_fractions(args.split)
    out = args.out.resolve()
    jobs = [(name, trace, f, kib) for name in ("train", "val") for trace in splits[name]
            for f, kib in budgets_kib(trace, fractions).items()]

    def run(job):
        name, trace, f, kib = job
        path = out / name / f"{trace.name}.f{f}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        report, _ = run_replay(trace, "lru", f"{kib}KiB", extra=[f"--admission=record:{partial}"])
        partial.rename(path)
        return f"{name:<5} {trace.name:<6} f={f:<5} {kib:>6} KiB  lru hit {report['hit_rate']:.3f}"

    with ThreadPoolExecutor(args.workers) as pool:
        for line in pool.map(run, jobs):
            print(line, flush=True)


def train(args):
    import torch
    from torch import nn
    from .train import export, make_model

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    x_tr, d_tr, names = load_rows(sorted((args.dumps / "train").glob("*.jsonl")))
    x_va, d_va, _ = load_rows(sorted((args.dumps / "val").glob("*.jsonl")))
    if not len(x_tr) or not len(x_va):
        raise SystemExit("need train and val admission rows")
    mean = x_tr.astype(np.float64).mean(0)
    std = x_tr.astype(np.float64).std(0)
    std[std < 1e-8] = 1.0  # constant features pass through unscaled
    tensor = lambda x: torch.from_numpy(((x - mean) / std).astype(np.float32))
    xt, xv = tensor(x_tr), tensor(x_va)
    yt, yv = torch.from_numpy(labels(d_tr, args.horizon)), torch.from_numpy(labels(d_va, args.horizon))
    model = make_model(len(names), [16])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bce = nn.functional.binary_cross_entropy_with_logits
    print(f"H={args.horizon}: train {len(xt)} rows ({float(yt.mean()):.1%} positive), "
          f"val {len(xv)} rows ({float(yv.mean()):.1%} positive)")
    best, best_state, stale, epochs = math.inf, None, 0, 0
    for epoch in range(args.epochs):
        model.train()
        for idx in torch.randperm(len(xt)).split(1024):
            loss = bce(model(xt[idx]).squeeze(-1), yt[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = float(bce(model(xv).squeeze(-1), yv))
        epochs = epoch + 1
        print(f"epoch {epochs:>3}  val bce {val:.4f}", flush=True)
        if val < best:
            best, best_state, stale = val, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= args.patience:
                break
    model.load_state_dict(best_state)
    meta = SimpleNamespace(name=f"admit-h{args.horizon}", model="small", output="score",
                           protect_incoming=False, max_candidates=None,
                           target=f"reuse:{args.horizon}", data=args.dumps, seed=args.seed)
    metrics = {"val_bce": best, "val_positive_rate": float(yv.mean()), "epochs_run": epochs}
    doc = {"format": MODEL_FORMAT, "threshold": 0.5, "horizon": args.horizon,
           "model": export(model, mean, std, names, "rich", meta, metrics)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=1) + "\n")
    print(f"best val bce {best:.4f}; wrote {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("split", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--workers", type=int, default=os.cpu_count())
    t = sub.add_parser("train")
    t.add_argument("dumps", type=Path)
    t.add_argument("--horizon", type=int, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--patience", type=int, default=5)
    t.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    {"collect": collect, "train": train}[args.command](args)


if __name__ == "__main__":
    main()
