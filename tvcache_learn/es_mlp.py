"""Train an MLP eviction scorer by evolution strategies on the replay objective.

python -m tvcache_learn.es_mlp SPLIT.json --init-linear W.json --hidden 32 32 \
    --budgets-mib 512 1024 2048 --snapshots --out model.json

The objective is the one we report: mean over the split's TRAIN traces and
budgets of net tool time saved / the trace's repeat tool time, scored by
tvcache_eval from Rust replay decisions (same as fit_linear). It is not
differentiable, so the MLP is trained with antithetic evolution strategies
(OpenAI-ES: Gaussian perturbations, centered ranks, Adam).

The MLP starts as an exact copy of a linear scorer (`--init-linear`): the first
hidden layer carries ReLU(x) and ReLU(-x), the next ones pass them through,
and the output layer recombines them as w.x. Extra hidden units start with
zero output weight. Training therefore starts from the fitted linear policy
and can only keep a change that scores better on train.

Models use basic features, ReLU, no input normalization and no incoming-entry
protection, so they run on the compact engine (and the CUDA scorer).
"""

import argparse
import csv
import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .common import budget_rule, ensure_replay, load_split, run_replay, score, trace_stats
from .train import LINEAR_WEIGHT_NAMES

N_FEATURES = len(LINEAR_WEIGHT_NAMES)


def shapes(hidden):
    widths = [N_FEATURES, *hidden, 1]
    return [(widths[i + 1], widths[i]) for i in range(len(widths) - 1)]


def unflatten(theta, hidden):
    layers, at = [], 0
    for out, inp in shapes(hidden):
        w = theta[at:at + out * inp].reshape(out, inp)
        at += out * inp
        b = theta[at:at + out]
        at += out
        layers.append((w, b))
    return layers


def flatten(layers):
    return np.concatenate([np.concatenate([w.ravel(), b]) for w, b in layers])


def linear_init(weights, hidden, rng, noise=1e-3):
    """Layers computing exactly w.x (plus tiny noise on units that do not reach the output)."""
    if any(h < 2 * N_FEATURES for h in hidden):
        raise ValueError(f"hidden layers need at least {2 * N_FEATURES} units to carry the linear score")
    w = np.asarray([weights[n] for n in LINEAR_WEIGHT_NAMES], dtype=float)
    layers = []
    for i, (out, inp) in enumerate(shapes(hidden)):
        W = rng.normal(scale=noise, size=(out, inp))
        b = np.zeros(out)
        if i == 0:                        # ReLU(x) and ReLU(-x)
            W[:N_FEATURES, :] = 0.0
            W[N_FEATURES:2 * N_FEATURES, :] = 0.0
            W[:N_FEATURES, :N_FEATURES] += np.eye(N_FEATURES)
            W[N_FEATURES:2 * N_FEATURES, :N_FEATURES] -= np.eye(N_FEATURES)
        elif i < len(hidden):             # pass the 2*9 carriers through
            W[:2 * N_FEATURES, :] = 0.0
            W[:2 * N_FEATURES, :2 * N_FEATURES] += np.eye(2 * N_FEATURES)
        else:                             # w.ReLU(x) - w.ReLU(-x) = w.x
            W[:] = 0.0
            W[0, :N_FEATURES] = w
            W[0, N_FEATURES:2 * N_FEATURES] = -w
        layers.append((W, b))
    return flatten(layers)


def residual_mask(hidden):
    """1 for parameters ES may change: everything except the linear-carrier units
    (first 2*9 units of each hidden layer, with their biases). The output layer stays
    free, so ES adjusts the linear weights and learns a nonlinear correction on top."""
    parts = []
    for i, (out, inp) in enumerate(shapes(hidden)):
        w, b = np.ones((out, inp)), np.ones(out)
        if i < len(hidden):
            w[:2 * N_FEATURES, :] = 0.0
            b[:2 * N_FEATURES] = 0.0
        parts.append(np.concatenate([w.ravel(), b]))
    return np.concatenate(parts)


def model_json(theta, hidden, name="es-mlp", metadata=None):
    layers = unflatten(np.asarray(theta, dtype=float), hidden)
    return dict(
        format="tvcache-mlp-v1", name=name, features="basic", feature_names=list(LINEAR_WEIGHT_NAMES),
        input_mean=[0.0] * N_FEATURES, input_std=[1.0] * N_FEATURES,
        layers=[dict(weight=w.tolist(), bias=b.tolist(), activation="relu" if i < len(layers) - 1 else "none")
                for i, (w, b) in enumerate(layers)],
        output="score", protect_incoming=False, max_candidates=None, metadata=metadata or {})


def evaluate(job):
    """Net saved / ceiling for one model on one (trace, budget)."""
    trace, mib, model, snapshots, cost = job
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(model, f)
    try:
        extra = ["--backend=cpu-compact"] + (["--snapshot-rule=paper"] if snapshots else [])
        report, log = run_replay(trace, "mlp", mib, model=f.name, extra=extra, decisions=snapshots)
    finally:
        os.unlink(f.name)
    if snapshots:
        saved = score(trace, mib, log, snapshots=True, timing="async", **cost)["net_time_saved_ms"]
    else:
        # Result-only: with no snapshots and no stateful prefixes to rebuild (read-only SQL),
        # the evaluator's saving equals replay's hit-time sum (checked on the SQL halves).
        saved = report["gross_tool_ms_saved"]
    return saved / trace_stats(trace)["repeat_tool_time_ms"]


class Fitness:
    def __init__(self, runs, hidden, snapshots, pool, cost):
        self.runs, self.hidden, self.snapshots, self.pool, self.cost = runs, hidden, snapshots, pool, cost

    def __call__(self, thetas):
        models = [model_json(t, self.hidden) for t in thetas]
        jobs = [(str(t), m, model, self.snapshots, self.cost) for model in models for t, m in self.runs]
        values = np.asarray(list(self.pool.map(evaluate, jobs))).reshape(len(thetas), len(self.runs))
        return values.mean(axis=1)


def centered_ranks(x):
    ranks = np.empty(len(x))
    ranks[np.argsort(x)] = np.arange(len(x))
    return ranks / (len(x) - 1) - 0.5


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("split", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--init-linear", type=Path, required=True, help="fitted linear weights to start from")
    p.add_argument("--hidden", type=int, nargs="+", default=[32, 32])
    p.add_argument("--budgets-mib", type=int, nargs="+")
    p.add_argument("--fractions", type=float, nargs="+")
    p.add_argument("--snapshots", action="store_true", help="combined budget, paper snapshot rule, async creation")
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--pairs", type=int, default=12, help="antithetic pairs per iteration")
    p.add_argument("--sigma", type=float, default=0.02)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--hit-execution", choices=["lazy", "background"], default="lazy")
    p.add_argument("--prefork", action="store_true")
    p.add_argument("--residual", action="store_true",
                   help="keep the linear-carrier units fixed; learn the output weights and a correction")
    args = p.parse_args(argv)
    splits, budgets = load_split(args.split)
    if args.fractions or args.budgets_mib:
        budgets = budget_rule(args.fractions, args.budgets_mib)
    runs = [(t, m) for t in splits["train"] for m in budgets(t)]
    ensure_replay()
    rng = np.random.default_rng(args.seed)
    theta = linear_init(json.loads(args.init_linear.read_text()), args.hidden, rng)
    m_adam, v_adam = np.zeros_like(theta), np.zeros_like(theta)
    mask = residual_mask(args.hidden) if args.residual else np.ones_like(theta)
    log_path = args.out.with_suffix(".es.csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool, log_path.open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["iter", "center", "best", "pop_mean", "pop_max", "seconds"])
        fitness = Fitness(runs, args.hidden, args.snapshots, pool,
                          dict(hit_execution=args.hit_execution, prefork=args.prefork))
        best_value = float(fitness([theta])[0])
        best_theta, start_value = theta.copy(), best_value
        print(f"{len(runs)} train runs, {len(theta)} parameters; linear init {start_value:.4f}", flush=True)
        for it in range(1, args.iters + 1):
            eps = rng.normal(size=(args.pairs, len(theta))) * mask
            thetas = [theta + args.sigma * e for e in eps] + [theta - args.sigma * e for e in eps]
            values = fitness(thetas)
            ranks = centered_ranks(values)
            grad = (ranks[:args.pairs] - ranks[args.pairs:]) @ eps / (2 * args.pairs * args.sigma)
            # Adam ascent
            m_adam = 0.9 * m_adam + 0.1 * grad
            v_adam = 0.999 * v_adam + 0.001 * grad ** 2
            step = m_adam / (1 - 0.9 ** it) / (np.sqrt(v_adam / (1 - 0.999 ** it)) + 1e-8)
            theta = theta + args.lr * step
            # the best perturbation is a real, evaluated candidate too
            top = int(np.argmax(values))
            if values[top] > best_value:
                best_value, best_theta = float(values[top]), thetas[top].copy()
            center = ""
            if it % args.eval_every == 0 or it == args.iters:
                center = float(fitness([theta])[0])
                if center > best_value:
                    best_value, best_theta = center, theta.copy()
            elapsed = time.monotonic() - started
            writer.writerow([it, center, best_value, values.mean(), values.max(), round(elapsed)])
            log.flush()
            print(f"iter {it:3d}: pop mean {values.mean():.4f} max {values.max():.4f} "
                  f"center {center if center == '' else f'{center:.4f}'} best {best_value:.4f} ({elapsed:.0f}s)",
                  flush=True)
    meta = dict(trainer="es", init="linear:" + str(args.init_linear), split=str(args.split),
                hidden=args.hidden, snapshots=args.snapshots, residual=args.residual,
                hit_execution=args.hit_execution, prefork=args.prefork,
                runs=[[str(t), m] for t, m in runs],
                train_objective=best_value, linear_init_objective=start_value,
                iters=args.iters, pairs=args.pairs, sigma=args.sigma, lr=args.lr, seed=args.seed)
    args.out.write_text(json.dumps(model_json(best_theta, args.hidden, name=args.out.stem, metadata=meta)) + "\n")
    print(f"linear init {start_value:.4f} -> best {best_value:.4f}; wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
