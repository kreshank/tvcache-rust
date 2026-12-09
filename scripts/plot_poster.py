#!/usr/bin/env python3
"""Poster figures: hit rate, tool time saved and dollar cost saved per policy and workload,
for the simulation (lines over the cache budget) and the live GRPO runs (vertical bars, plus
rollout wall time). Legends are drawn once, in separate files.

python3 scripts/plot_poster.py --sweep SWEEP_DIR --live LIVE_DIR --traces ROLLOUTS --out DIR

SWEEP_DIR holds refresh_tvcache.py summary.csv files (any depth; */summary.csv is read).
SQL and Terminal-Bench are evaluated on two held-out halves (*-fold0/1); counts and
dollars are summed so each pooled point covers every task once, and half budgets are
reported as full-trace budgets. The paper's enforcer breaks ties between equally-hit subtrees in
Rust's per-process random hash order, so each of its runs differs; pass several sweep folders
to average it (the poster plots the mean of its runs; dollars only from runs with full work
accounting).

Dollar model (AWS Fargate, Linux/x86, us-east-1, https://aws.amazon.com/fargate/pricing/):
every second of sandbox work is billed as one 1-vCPU / 2-GB task, and cached bytes
(results and snapshots) at the Fargate memory rate per GB-hour held.
  simulation work = miss commands + prefix replays + background hit execution that ran
                    (queued work is dropped when the sandbox is replaced or the rollout ends)
                    + snapshot creation + every fork (restores and pre-forks)
  live work       = timed miss commands + background catch-up batches (at the run's mean
                    measured batch time) + snapshot creation and pre-forks (at the trace's
                    measured mean create/restore time; pre-forks bounded by the warm-pool cap)
Tool time saved is the time rollouts wait on tools (no cache / with cache); hidden
background work costs dollars but no time.
"""
import argparse
import csv
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches
import matplotlib.ticker

VCPU_USD_S, GB_USD_S = 0.000011244, 0.000001235       # Fargate Linux/x86 us-east-1, per second
SANDBOX_USD_MS = (1 * VCPU_USD_S + 2 * GB_USD_S) / 1000
GIB_HOUR_USD = GB_USD_S * 3600 * 1.073741824           # memory per GiB-hour
MAX_WARM = 16                                          # live warm-fork pool cap (tb_env.max_warm)

WORKLOADS = [("skysql", "SkyRL-SQL"), ("tbeasy", "Terminal-Bench easy"), ("tbmedium", "Terminal-Bench medium")]
HALVES = {"skysql-fold": ("skysql", {1: 2, 2: 4, 8: 16, 32: 32}),
          "tbeasy-fold": ("tbeasy", {256: 512, 512: 1024, 1024: 2048}),
          "tbmedium-fold": ("tbmedium", {256: 512, 512: 1024, 1024: 2048})}
# Fixed entity colors (reference categorical palette); a policy keeps its color in every figure.
POLICIES = [("mlp-es", "MLP", "#2a78d6", "o"), ("linear-fit", "Linear", "#1baf7a", "D"),
            ("gdsf", "GDSF", "#eb6834", "s"), ("lfu-persistent", "Persistent LFU", "#e87ba4", "v"),
            ("lru", "LRU", "#008300", "P"), ("lfu", "LFU", "#e34948", "*"),
            ("original", "Original (paper)", "#6250d6", "X")]
LIVE_ARMS = [("linear", "linear-fit"), ("mlp", "mlp-es")]   # live arm -> simulation policy entity
NO_CACHE = ("No cache", "#8a8985")
INK, GRID, SURFACE = "#000000", "#e4e3df", "#ffffff"
SUMMED = ["calls", "baseline_tool_ms", "net_ms_saved", "command_ms", "prefix_ms", "background_tool_ms",
          "background_dropped_ms",
          "create_work_ms", "fork_work_ms", "result_gib_hours", "snapshot_gib_hours"]


def style():
    plt.rcParams.update({"font.size": 12, "axes.edgecolor": INK, "axes.labelcolor": INK, "axes.linewidth": 1.1,
                         "xtick.color": INK, "ytick.color": INK, "text.color": INK, "font.family": "DejaVu Sans"})


def clean(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def simulation(sweeps):
    """Pooled metrics per (workload, budget, policy), averaged over the sweep folders that
    hold it. The paper's enforcer breaks ties between equally-hit subtrees in hash-map order,
    which Rust randomizes per process, so its runs differ; repeated folders average them."""
    runs = defaultdict(list)
    for sweep in sweeps:
        for key, d in pooled(sweep).items():
            runs[key].append(d)
    out = {}
    for key, ds in runs.items():
        out[key] = {k: statistics.mean(d[k] for d in ds) for k in ds[0]}
        # dollars only from runs that account for all sandbox work (see pooled)
        valid = [d for d in ds if d["dollar_valid"]]
        for k in ("dollar", "baseline_usd", "cost_usd"):
            out[key][k] = statistics.mean(d[k] for d in valid) if valid else float("nan")
        out[key]["runs"], out[key]["dollar_runs"] = len(ds), len(valid)
        out[key]["tool_min"], out[key]["tool_max"] = min(d["tool"] for d in ds), max(d["tool"] for d in ds)
    return out


def pooled(sweep):
    cells = defaultdict(lambda: defaultdict(float))
    for path in glob.glob(str(sweep / "*" / "summary.csv")):
        for r in csv.DictReader(open(path)):
            w, budget = r["workload"], int(float(r["cache_budget_mib"]))
            for prefix, (name, budgets) in HALVES.items():
                if w.startswith(prefix):
                    w, budget = name, budgets[budget]
            c = cells[(w, budget, r["policy"])]
            # Older sweeps lack the work columns; their dollars are valid only without
            # background or snapshot work to account for.
            complete = all(k in r for k in ("create_work_ms", "fork_work_ms", "background_dropped_ms"))
            idle = float(r["background_tool_ms"] or 0) == 0 and float(r["snapshots_created"] or 0) == 0
            c["invalid"] += 0 if complete or idle else 1
            c["hits"] += float(r["hit_rate_pct"]) / 100 * float(r["calls"])
            for k in SUMMED:
                c[k] += float(r.get(k) or 0)
            c["parts"] += 1
    out = {}
    for key, c in cells.items():
        background = c["background_tool_ms"] - c["background_dropped_ms"]    # only the part that ran
        work = c["command_ms"] + c["prefix_ms"] + background + c["create_work_ms"] + c["fork_work_ms"]
        cost = work * SANDBOX_USD_MS + (c["result_gib_hours"] + c["snapshot_gib_hours"]) * GIB_HOUR_USD
        base = c["baseline_tool_ms"] * SANDBOX_USD_MS
        out[key] = dict(hit_rate=c["hits"] / c["calls"],
                        tool=c["baseline_tool_ms"] / (c["baseline_tool_ms"] - c["net_ms_saved"]),
                        dollar=base / cost, baseline_usd=base, cost_usd=cost, parts=c["parts"],
                        dollar_valid=c["invalid"] == 0)
    return out


def live(root, traces):
    nodes = [json.loads(line) for line in open(traces / "terminalbench_easy_temp1" / "replay" / "nodes.jsonl")]
    snaps = [n["snapshot_candidate"] for n in nodes if n.get("snapshot_candidate")]
    create_s = statistics.mean(s["create_ms"] for s in snaps) / 1000
    fork_s = statistics.mean(s["restore_ms"] for s in snaps) / 1000
    out = {}
    for workload in ("sql", "tbeasy"):
        for arm in ("none", "linear", "mlp"):
            runs = sorted(root.glob(f"{workload}-{arm}-*"))
            if not runs:
                continue
            run = runs[-1]
            steps = [json.loads(line) for line in open(run / "metrics.jsonl")]
            t = defaultdict(float)
            for path in glob.glob(str(run / "rollouts/step-*.jsonl")):
                for line in open(path):
                    for k, v in json.loads(line).items():
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            t[k] += v
            deleted = steps[-1].get("snapshots_deleted_total") or 0
            prewarms = min(t["snapshots_admitted"], MAX_WARM + deleted) if json.load(
                open(run / "config.json")).get("prefork") == "True" else 0
            batch_s = t["exec_s"] / t["misses"] if t["misses"] else 0.0
            work_s = (t["exec_s"] + t["background_batches"] * batch_s + t["snapshots"] * create_s
                      + (prewarms + t["forks"] - t["warm_forks"]) * fork_s)
            cached_gib_h = sum(s["server_cache_total"].get("used_bytes", 0) * (s["rollout_s"] + s.get("train_s", 0))
                               for s in steps if s.get("server_cache_total")) / 2**30 / 3600
            out[(workload, arm)] = dict(
                hit_rate=t["hits"] / max(1, t["hits"] + t["misses"]),
                wait_s=t["exec_s"] + t["snapshot_wait_s"] + t["background_wait_s"],
                cost_usd=work_s * SANDBOX_USD_MS * 1000 + cached_gib_h * GIB_HOUR_USD,
                rollout_s=sum(s["rollout_s"] for s in steps), work_s=work_s, prewarms=prewarms, run=run.name)
    for workload in ("sql", "tbeasy"):
        base = out[(workload, "none")]
        for arm in ("linear", "mlp"):
            d = out[(workload, arm)]
            d.update(tool=base["wait_s"] / d["wait_s"], dollar=base["cost_usd"] / d["cost_usd"],
                     wall=base["rollout_s"] / d["rollout_s"])
    return out


def sim_figure(data, metric, ylabel, path, baseline):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), facecolor=SURFACE, layout="constrained")
    for ax, (workload, title) in zip(axes, WORKLOADS):
        clean(ax)
        budgets = sorted({b for (w, b, _) in data if w == workload})
        for policy, _, color, marker in reversed(POLICIES):
            ys = [data.get((workload, b, policy), {}).get(metric) for b in budgets]
            ys = [100 * y if metric == "hit_rate" and y is not None else y for y in ys]
            ax.plot(range(len(budgets)), ys, color=color, marker=marker, lw=2, ms=11 if marker == "*" else 8,
                    mec=SURFACE, mew=1.2, zorder=3)
        if baseline:
            ax.axhline(1.0, color=INK, lw=1, ls="--", zorder=2)
            ax.text(len(budgets) - 1, 1.0, " no cache", va="bottom", ha="right", fontsize=10)
        ax.set_xticks(range(len(budgets)), [f"{b:,} MiB" for b in budgets])
        ax.set_xlim(-0.3, len(budgets) - 0.7)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%" if metric == "hit_rate" else f"{v:.2f}×")
        ax.set_title(title, loc="left", fontsize=13)
        ax.set_xlabel("cache budget")
        ax.tick_params(axis="y", labelsize=14)
    axes[0].set_ylabel(ylabel, fontsize=18)
    save(fig, path)


LIVE_ABS = {"tool": ("wait_s", "s"), "dollar": ("cost_usd", "$"), "wall": ("rollout_s", "s")}


def live_figure(data, metric, ylabel, path):
    """Absolute values per arm (one panel per workload, each with its own y-axis); the multiplier
    over no cache (no cache / arm, so >1 is better) is printed on top of each bar."""
    key, unit = LIVE_ABS[metric]
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 3.6), facecolor=SURFACE, layout="constrained")
    arms = [("none", NO_CACHE[1])] + [(arm, next(c for p, _, c, _ in POLICIES if p == entity))
                                      for arm, entity in LIVE_ARMS]
    for ax, (workload, title) in zip(axes, (("sql", "SkyRL-SQL"), ("tbeasy", "Terminal-Bench easy"))):
        clean(ax)
        base = data[(workload, "none")][key]
        values = [data[(workload, arm)][key] for arm, _ in arms]
        ax.bar(range(3), values, width=0.72, color=[c for _, c in arms], zorder=3)
        for x, v in enumerate(values):
            ax.text(x, v, f"{base / v:.2f}×", ha="center", va="bottom", fontsize=12.5, color=INK)
        ax.set_ylim(0, max(values) * 1.16)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        if unit == "$":
            digits = 3 if max(values) < 0.01 else 2
            ax.yaxis.set_major_formatter(lambda v, _, d=digits: f"${v:.{d}f}")
        else:
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
        ax.set_xticks([])
        ax.set_xlabel(title, fontsize=13)
        ax.tick_params(axis="y", labelsize=13)
    axes[0].set_ylabel(f"{ylabel} ({'$' if unit == '$' else 's'})", fontsize=17)
    save(fig, path)


def live_hit_figure(data, path):
    """Live hit rate of the cached arms (no cache has none), value on top of each bar."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6), facecolor=SURFACE, layout="constrained")
    clean(ax)
    width = 0.32
    top = 0
    for i, (arm, entity) in enumerate(LIVE_ARMS):
        color = next(c for p, _, c, _ in POLICIES if p == entity)
        xs = [j + (i - 0.5) * (width + 0.04) for j in range(2)]
        ys = [100 * data[(w, arm)]["hit_rate"] for w in ("sql", "tbeasy")]
        top = max(top, *ys)
        ax.bar(xs, ys, width=width, color=color, zorder=3)
        for x, y in zip(xs, ys):
            ax.text(x, y, f"{y:.1f}%", ha="center", va="bottom", fontsize=12.5, color=INK)
    ax.set_ylim(0, top * 1.15)
    ax.set_xticks([0, 1], ["SkyRL-SQL", "Terminal-Bench easy"])
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_ylabel("hit rate", fontsize=17)
    ax.tick_params(axis="y", labelsize=13)
    ax.tick_params(axis="x", length=0, labelsize=13)
    save(fig, path)


def legend_figures(out):
    handles = [plt.Line2D([], [], color=c, marker=m, lw=2.5, ms=14 if m == "*" else 10, mec=SURFACE, mew=1.2,
                          label=name)
               for _, name, c, m in POLICIES]
    handles.append(matplotlib.patches.Patch(color=NO_CACHE[1], label=NO_CACHE[0]))
    for name, ncol, size in (("legend", len(handles), (18, 0.6)), ("legend-vertical", 1, (2.8, 3.8))):
        fig = plt.figure(figsize=size, facecolor=SURFACE)
        fig.legend(handles=handles, loc="center", ncol=ncol, frameon=False, fontsize=13,
                   handlelength=2.4, columnspacing=1.6)
        save(fig, out / name)


def save(fig, path):
    for suffix in (".png", ".pdf"):
        fig.savefig(Path(path).with_suffix(suffix), dpi=220, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sweep", type=Path, nargs="+", required=True,
                   help="sweep folders; a policy found in several is averaged over them")
    p.add_argument("--live", type=Path, required=True)
    p.add_argument("--traces", type=Path, required=True, help="final-sweep/rollouts (trace snapshot costs)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    sim, liv = simulation(args.sweep), live(args.live, args.traces)
    sim_figure(sim, "hit_rate", "hit rate", args.out / "sim-hit-rate", baseline=False)
    sim_figure(sim, "tool", "tool-time (saved)", args.out / "sim-tool-time", baseline=True)
    sim_figure(sim, "dollar", "dollar cost (saved)", args.out / "sim-dollar", baseline=True)
    live_figure(liv, "tool", "tool-time", args.out / "live-tool-time")
    live_figure(liv, "dollar", "dollar cost", args.out / "live-dollar")
    live_figure(liv, "wall", "rollout wall time", args.out / "live-wall-time")
    live_hit_figure(liv, args.out / "live-hit-rate")
    legend_figures(args.out)
    with (args.out / "sim.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workload", "budget_mib", "policy", "hit_rate", "tool_time_saved_x", "dollar_saved_x",
                    "baseline_usd", "cost_usd", "halves", "runs", "dollar_runs", "tool_min_x", "tool_max_x"])
        for (workload, budget, policy), d in sorted(sim.items()):
            w.writerow([workload, budget, policy, f"{d['hit_rate']:.4f}", f"{d['tool']:.4f}", f"{d['dollar']:.4f}",
                        f"{d['baseline_usd']:.4f}", f"{d['cost_usd']:.4f}", f"{d['parts']:g}", d["runs"],
                        d["dollar_runs"],
                        f"{d['tool_min']:.4f}", f"{d['tool_max']:.4f}"])
    with (args.out / "live.csv").open("w", newline="") as f:
        w = csv.writer(f)
        keys = ["run", "hit_rate", "wait_s", "work_s", "prewarms", "cost_usd", "rollout_s", "tool", "dollar", "wall"]
        w.writerow(["workload", "arm"] + keys)
        for (workload, arm), d in sorted(liv.items()):
            w.writerow([workload, arm] + [d.get(k, "") if isinstance(d.get(k), str) else
                                          (f"{d[k]:.4f}" if k in d else "") for k in keys])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
