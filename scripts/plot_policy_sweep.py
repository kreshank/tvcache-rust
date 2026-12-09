#!/usr/bin/env python3
"""Pool the policy sweep and plot speedup and hit rate against the cache budget.

python3 scripts/plot_policy_sweep.py SWEEP_DIR [--out DIR]

SWEEP_DIR holds refresh_tvcache.py's summary.csv. Each workload is evaluated on
the two held-out halves of a 2-fold task split (*-fold0/1, each scored with the
policies fitted on the other half); their counts are summed, so the pooled row
covers every task once. Half budgets are reported as full-trace budgets:
SQL 1/2/8/32 -> 2/4/16/32 MiB, Terminal-Bench 256/512/1024 -> 512/1024/2048 MiB.

Writes pooled.csv, results.md (every policy), and speedup/hit-rate figures
(PNG and PDF) with one panel per workload.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORKLOADS = [("skysql", "SkyRL-SQL"), ("tbeasy", "Terminal-Bench easy"), ("tbmedium", "Terminal-Bench medium")]
# Held-out halves of a 2-fold task split, pooled; half budgets -> full-trace budgets.
HALVES = {"skysql-fold": ("skysql", {1: 2, 2: 4, 8: 16, 32: 32}),
          "tbeasy-fold": ("tbeasy", {256: 512, 512: 1024, 1024: 2048}),
          "tbmedium-fold": ("tbmedium", {256: 512, 512: 1024, 1024: 2048})}
NAMES = {"original": "Original (paper)", "fifo": "FIFO", "lru": "LRU", "lfu": "LFU",
         "lfu-persistent": "Persistent LFU", "linear": "Linear (default weights)",
         "mlp": "MLP (synthetic-trained)", "gdsf": "GDSF", "linear-fit": "Linear (fitted)",
         "mlp-es": "MLP (ES, 2 hidden layers)", "mlp-es1": "MLP (ES, 1 hidden layer)"}
# Plotted series, in the fixed categorical order of the reference palette (light mode).
PLOTTED = ["mlp-es", "gdsf", "linear-fit", "mlp", "lfu-persistent", "lru", "original", "lfu"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "D", "^", "v", "P", "X", "*"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
ADDITIVE = ["calls", "baseline_tool_ms", "net_ms_saved", "tool_ms_saved", "snapshots_created",
            "snapshots_restored", "evicted_entries"]


def pool(rows):
    """{(workload, budget, policy): metrics}, with the SQL halves summed."""
    out = defaultdict(lambda: defaultdict(float))
    for r in rows:
        w, budget = r["workload"], int(r["cache_budget_mib"])
        for prefix, (name, budgets) in HALVES.items():
            if w.startswith(prefix):
                w, budget = name, budgets[budget]
        cell = out[(w, budget, r["policy"])]
        cell["parts"] += 1
        for k in ADDITIVE:
            cell[k] += float(r[k])
        cell["hits"] += float(r["hit_rate_pct"]) / 100 * float(r["calls"])
    for cell in out.values():
        cell["speedup"] = cell["baseline_tool_ms"] / (cell["baseline_tool_ms"] - cell["net_ms_saved"])
        cell["hit_rate"] = cell["hits"] / cell["calls"]
        cell["net_saved_pct"] = 100 * cell["net_ms_saved"] / cell["baseline_tool_ms"]
    return out


def figure(data, metric, ylabel, path):
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=SURFACE, layout="constrained")
    legend = {}
    for ax, (workload, title) in zip(axes, WORKLOADS):
        ax.set_facecolor(SURFACE)
        budgets = sorted({b for (w, b, _) in data if w == workload})
        if not budgets:
            ax.set_visible(False)
            continue
        xs = range(len(budgets))
        for i, policy in enumerate(PLOTTED):
            ys = [data.get((workload, b, policy), {}).get(metric) for b in budgets]
            if all(y is None for y in ys):
                continue
            ax.plot(xs, [y if y is not None else float("nan") for y in ys], color=COLORS[i], lw=2,
                    marker=MARKERS[i], ms=7, mec=SURFACE, mew=1.5, label=NAMES[policy], zorder=3)
        if metric == "speedup":
            ax.axhline(1.0, color=INK_2, lw=1, ls=(0, (4, 3)), zorder=1)
            ax.text(len(budgets) - 1, 1.0, " no cache", color=INK_2, va="bottom", ha="right", fontsize=8)
        ax.set_xticks(list(xs), [f"{b:,} MiB" for b in budgets])
        ax.set_xlim(-0.3, len(budgets) - 0.7)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("Cache budget (results + snapshots)")
        for handle, label in zip(*ax.get_legend_handles_labels()):
            legend.setdefault(label, handle)
    next(ax for ax in axes if ax.get_visible()).set_ylabel(ylabel)
    order = [NAMES[p] for p in PLOTTED if NAMES[p] in legend]
    fig.legend([legend[name] for name in order], order, loc="outside lower center", ncol=4, frameon=False)
    for suffix in (".png", ".pdf"):
        fig.savefig(path.with_suffix(suffix), dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sweep", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    out = args.out or args.sweep / "policy-plots"
    out.mkdir(parents=True, exist_ok=True)
    data = pool(list(csv.DictReader((args.sweep / "summary.csv").open())))
    policies = sorted({k[2] for k in data}, key=lambda x: list(NAMES).index(x) if x in NAMES else 99)
    with (out / "pooled.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workload", "budget_mib", "policy", "speedup", "net_saved_pct", "hit_rate", "calls",
                    "snapshots_created", "evicted_entries", "parts"])
        for (workload, budget, policy), c in sorted(data.items()):
            w.writerow([workload, budget, policy, f"{c['speedup']:.4f}", f"{c['net_saved_pct']:.2f}",
                        f"{c['hit_rate']:.4f}", int(c["calls"]), int(c["snapshots_created"]),
                        int(c["evicted_entries"]), int(c["parts"])])
    lines = ["# Policy sweep: modeled tool-time speedup (hit rate)", ""]
    for workload, title in WORKLOADS:
        budgets = sorted({b for (wk, b, _) in data if wk == workload})
        if not budgets:
            continue
        lines += [f"## {title}", "", "| Policy | " + " | ".join(f"{b:,} MiB" for b in budgets) + " |",
                  "|---|" + "---|" * len(budgets)]
        best = {b: max(c["speedup"] for (wk, bb, _), c in data.items() if wk == workload and bb == b)
                for b in budgets}
        for policy in policies:
            cells = []
            for b in budgets:
                c = data.get((workload, b, policy))
                if c is None:
                    cells.append("–")
                    continue
                text = f"{c['speedup']:.3f}× ({100 * c['hit_rate']:.1f}%)"
                cells.append(f"**{text}**" if abs(c["speedup"] - best[b]) < 1e-9 else text)
            lines.append(f"| {NAMES.get(policy, policy)} | " + " | ".join(cells) + " |")
        lines.append("")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    figure(data, "speedup", "Modeled tool-time speedup vs no cache (×)", out / "speedup")
    figure(data, "hit_rate", "Hit rate", out / "hit-rate")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
