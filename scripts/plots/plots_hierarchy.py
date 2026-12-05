"""Plot measured replay phase costs and eviction latency by candidate count."""
import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt


def percentile(values, quantile):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * quantile) - 1] if ordered else None


def plot_workload(workload, runs, output):
    cells = defaultdict(list)
    for run in runs:
        report = run["report"]
        cells[run["budget_mib"], report["profile"]["backend"]].append(report)
    backends = list(dict.fromkeys(backend for _, backend in cells))
    labels, phases = [], []
    for (budget, backend), reports in sorted(cells.items()):
        labels.append(f"{budget} MiB · {backend}")
        prepared = median(r["candidate_build_wall_ns"] for r in reports)
        maintained = median(r["profile"]["metadata_wall_ns"] for r in reports)
        selected = median(sum(e["selection_ns"] for e in r["profile"]["evictions"]) for r in reports)
        phases.append((prepared, maintained, selected))

    fig, (cost, latency) = plt.subplots(1, 2, figsize=(13, max(4, len(labels) * .30)))
    fig.suptitle(f"Measured replay costs · {workload}")
    left = [0.0] * len(labels)
    for name, values in zip(("Candidate preparation", "Metadata updates", "Victim selection"), zip(*phases)):
        width = [v / 1e6 for v in values]
        cost.barh(labels, width, left=left, label=name)
        left = [a + b for a, b in zip(left, width)]
    cost.invert_yaxis()
    cost.set_xlabel("Measured replay phase time (ms)")
    cost.legend()

    for backend in backends:
        buckets = defaultdict(list)
        for reports in (r for (_, name), r in cells.items() if name == backend):
            for report in reports:
                for event in report["profile"]["evictions"]:
                    bucket = 1 << (event["candidate_count"].bit_length() - 1)
                    buckets[bucket].append(event["total_ns"])
        if buckets:
            xs = sorted(buckets)
            latency.plot(xs, [percentile(buckets[x], .95) / 1000 for x in xs],
                         "o-", label=backend)
    latency.set_xscale("log", base=2)
    latency.set_xlabel("Candidate count (lower bound of power-of-two bin)")
    latency.set_ylabel("Eviction p95 (µs)")
    if latency.lines:
        latency.legend()
    else:
        latency.text(.5, .5, "No evictions", transform=latency.transAxes, ha="center")
    fig.tight_layout()
    fig.savefig(output / f"{workload}-phases.png", dpi=160)
    plt.close(fig)


def summarize(runs):
    cells = defaultdict(list)
    for run in runs:
        report = run["report"]
        cells[run["workload"], run["budget_mib"], report["profile"]["backend"]].append(report)
    summary = []
    for (workload, budget, backend), reports in sorted(cells.items()):
        profiles = [report["profile"] for report in reports]
        evictions = [event["total_ns"] / 1000 for profile in profiles for event in profile["evictions"]]
        row = dict(workload=workload, budget_mib=budget, backend=backend, runs=len(reports),
                   requests_per_run=reports[0]["requests"], eviction_samples=len(evictions),
                   setup_ms=median(p["setup_wall_ns"] / 1e6 for p in profiles),
                   replay_ms=median(r["replay_wall_ns"] / 1e6 for r in reports),
                   eviction_p50_us=percentile(evictions, .50),
                   eviction_p95_us=percentile(evictions, .95),
                   eviction_p99_us=percentile(evictions, .99))
        gpu_runs = [[e["gpu"] for e in profile["evictions"] if "gpu" in e] for profile in profiles]
        for field in ("upload_bytes", "download_bytes", "upload_ms", "kernel_ms",
                      "download_ms", "pack_ns", "wait_ns"):
            row[field] = (median(sum(event[field] for event in events) for events in gpu_runs)
                          if any(gpu_runs) or backend.startswith("gpu-") else None)
        summary.append(row)
    return summary


def plot_comparison(workload, rows, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    runtime, latency, transfer, device = axes.flat
    tested_budgets = sorted({row["budget_mib"] for row in rows})
    positive_budgets = [budget for budget in tested_budgets if budget > 0]
    eviction_budgets = {row["budget_mib"] for row in rows if row["eviction_samples"]}
    for backend in dict.fromkeys(row["backend"] for row in rows):
        group = sorted((row for row in rows if row["backend"] == backend),
                       key=lambda row: row["budget_mib"])
        budgets = [row["budget_mib"] for row in group]
        runtime.plot(budgets, [row["replay_ms"] for row in group], "o-", label=backend)
        if any(row["eviction_samples"] for row in group):
            latency.plot(budgets, [row["eviction_p95_us"] for row in group], "o-", label=backend)
        if backend.startswith("gpu-"):
            transfer.plot(budgets, [row["upload_bytes"] / (1024 ** 2) for row in group],
                          "o-", label=backend)
            for field, label, style in (("upload_ms", "H2D", "-"), ("kernel_ms", "device", "--"),
                                         ("download_ms", "D2H", ":")):
                device.plot(budgets, [row[field] for row in group], "o" + style,
                            label=f"{backend} · {label}")
    if tested_budgets[0] > 0:
        runtime.set_xscale("log", base=2)
    elif positive_budgets:
        runtime.set_xscale("symlog", base=2, linthresh=positive_budgets[0])
    runtime.set_xticks(tested_budgets, labels=[str(budget) for budget in tested_budgets])
    runtime.minorticks_off()
    for ax, ylabel in zip(axes.flat, ("Replay loop (ms)", "Eviction p95 (µs)",
                                     "Host-to-device payload (MiB)", "CUDA stream time (ms)")):
        ax.tick_params(axis="x", labelbottom=True)
        ax.set_xlabel("Tool-cache budget (MiB)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=8)
        else:
            message = "No evictions" if ax is latency else "No GPU runs"
            ax.text(.5, .5, message, transform=ax.transAxes, ha="center")
    if eviction_budgets and eviction_budgets != set(tested_budgets):
        empty_budgets = ", ".join(str(budget) for budget in tested_budgets
                                  if budget not in eviction_budgets)
        latency.set_title(f"No evictions at {empty_budgets} MiB", fontsize=9)
    fig.suptitle(f"Replay backend comparison · {workload}")
    fig.tight_layout()
    fig.savefig(output / f"{workload}-comparison.png", dpi=160)
    plt.close(fig)


def write_plots(data, output):
    output.mkdir(parents=True, exist_ok=True)
    workloads = defaultdict(list)
    for run in data["runs"]:
        workloads[run["workload"]].append(run)
    summary = summarize(data["runs"])
    if not summary:
        raise ValueError("benchmark has no runs")
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for workload, runs in workloads.items():
        plot_workload(workload, runs, output)
        plot_comparison(workload, [row for row in summary if row["workload"] == workload], output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.benchmark.read_text())
    if data.get("format") != "tvcache-hierarchy-v1":
        parser.error("expected a hierarchy benchmark JSON")
    write_plots(data, args.output)


if __name__ == "__main__":
    main()
