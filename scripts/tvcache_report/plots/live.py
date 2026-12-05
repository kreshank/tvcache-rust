"""Optional budget curves from measured live rollout telemetry."""

import csv
import math
from .common import COLORS, Plot, axis, legend, note, panels

METRICS = ("lookup_hit_p95_us", "lookup_miss_p95_us", "gpu_idle_pct",
           "rollouts_per_gpu_hour", "peak_rss_mib", "peak_hbm_mib")


def read_measurements(path, coverage):
    workloads = {row["workload"]: set(row["budgets_mib"]) for row in coverage}
    used = set()
    measurements = []
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        missing = {"workload", "cache_budget_mib", "baseline"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing live CSV columns {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, 2):
            workload, baseline = row["workload"], row["baseline"]
            cap = int(row["cache_budget_mib"])
            key = workload, cap, baseline
            if workload not in workloads or cap not in workloads[workload] or not baseline or key in used:
                raise ValueError(f"{path}:{line}: unmatched workload/budget, empty baseline, or duplicate live measurement")
            used.add(key)
            measured = {name: float(row[name]) if row.get(name) else None for name in METRICS}
            for name, value in measured.items():
                if value is not None and (not math.isfinite(value) or value < 0
                                          or name == "gpu_idle_pct" and value > 100):
                    raise ValueError(f"{path}:{line}: invalid {name}")
            measurements.append(dict(workload=workload, cache_budget_mib=cap, baseline=baseline, **measured))
    return measurements


def measured_panels(data, fields, title, analysis):
    rows = data["live"]
    if not any(r[key] is not None for r in rows for key, _ in fields):
        return None
    fig, axs = panels()
    caps = sorted({r["cache_budget_mib"]/1024 for r in rows})
    for ax, (key, label) in zip(axs, fields):
        for i, baseline in enumerate(dict.fromkeys(r["baseline"] for r in rows)):
            group = sorted((r for r in rows if r["baseline"] == baseline and r[key] is not None),
                           key=lambda r: r["cache_budget_mib"])
            if group:
                ax.plot([r["cache_budget_mib"]/1024 for r in group], [r[key] for r in group],
                        "o-", color=COLORS[i % len(COLORS)], label=baseline)
        axis(ax, caps, label)
        if not ax.lines:
            note(ax, "No recorded measurements")
        legend(ax)
    return Plot(fig, title, analysis)


def lookup(_, data):
    return measured_panels(data, [("lookup_hit_p95_us", "Hit lookup p95 (µs)"),
                                  ("lookup_miss_p95_us", "Miss lookup p95 (µs)")],
                           "Live cache lookup latency",
                           "The curves compare measured hit and miss lookup tail latency at the supplied cache budgets.")


def utilization(_, data):
    return measured_panels(data, [("gpu_idle_pct", "GPU idle time (%)"),
                                  ("rollouts_per_gpu_hour", "Completed rollouts per GPU-hour")],
                           "Live GPU utilization and rollout throughput",
                           "These measurements show whether changes in GPU idle time coincide with more completed rollouts per GPU-hour.")


def memory(_, data):
    return measured_panels(data, [("peak_rss_mib", "Peak measured process RSS (MiB)"),
                                  ("peak_hbm_mib", "Peak measured device memory (MiB)")],
                           "Live host and GPU memory",
                           "The footprint curves use measured process and device peaks from live runs.")


PLOTS = {"lookup": lookup, "gpu-idle": utilization, "live-memory": memory}
