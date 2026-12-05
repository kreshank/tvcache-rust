"""Plot measured replay phase costs and eviction latency by candidate count."""
import argparse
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.benchmark.read_text())
    if data.get("format") != "tvcache-hierarchy-v1":
        parser.error("expected a hierarchy benchmark JSON")
    args.output.mkdir(parents=True, exist_ok=True)
    workloads = defaultdict(list)
    for run in data["runs"]:
        workloads[run["workload"]].append(run)
    for workload, runs in workloads.items():
        plot_workload(workload, runs, args.output)


if __name__ == "__main__":
    main()
