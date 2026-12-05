"""Measured MLP timings, CUDA copies, and HBM budget controls."""
from matplotlib import pyplot as plt
from .common import BACKEND_COLORS, COLORS, Plot, axis, legend, note, panels


def baseline_curve(ax, data, caps, field, label, gpu_only=False):
    for name, color in BACKEND_COLORS.items():
        if gpu_only and not name.startswith("gpu"):
            continue
        by_cap = {r["cache_budget_mib"]/1024:r for r in data
                  if r["backend"] == name and r["gpu_percent"] is None}
        if by_cap:
            values = [by_cap[c][field] if c in by_cap else None for c in caps]
            if any(v is not None for v in values):
                ax.plot(caps, values, "o-", label=name, color=color)
    axis(ax, caps, label)
    legend(ax)


def times(rows, data):
    if not data["hardware"]:
        return None
    caps = sorted({r["cache_budget_mib"]/1024 for r in rows})
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    for ax, field, label in zip(axs, ("eviction_p95_us", "eviction_total_ms", "speedup_vs_compact"),
                               ("Eviction p95 (µs)", "Total eviction time (ms)", "Replay speedup vs. compact CPU (×)")):
        baseline_curve(ax, data["hardware"], caps, field, label)
    if not axs[0].lines:
        note(axs[0], "No evictions")
    axs[2].axhline(1, linestyle=":", color="#94a3b8")
    relevant = [r["eviction_p95_us"] for r in data["hardware"] if r["eviction_p95_us"] is not None]
    analysis = (f"MLP eviction p95 spans {min(relevant):.1f}–{max(relevant):.1f} µs across the tested configurations."
                if relevant else "The MLP replay triggered no eviction decisions at these budgets.")
    return Plot(fig, "Measured MLP eviction and replay time", analysis)


def communication(rows, data):
    samples = [r for r in data["hardware"] if r["backend"].startswith("gpu") and r["gpu_percent"] is None]
    if not samples:
        return None
    caps = sorted({r["cache_budget_mib"]/1024 for r in rows})
    fig, (copies, bytes_ax, wait) = plt.subplots(1, 3, figsize=(14,4.4), layout="constrained")
    for backend in ("gpu-upload","gpu-resident"):
        group = sorted((r for r in samples if r["backend"] == backend), key=lambda r:r["cache_budget_mib"])
        x = [r["cache_budget_mib"]/1024 for r in group]
        for field, label, style in [("upload_ms","CPU to GPU","o-"),("download_ms","GPU to CPU","s--")]:
            copies.plot(x, [r[field] for r in group], style, color=BACKEND_COLORS[backend],
                        label=f"{backend} · {label}")
        bytes_ax.plot(x,[r["upload_bytes"]/2**20 for r in group],"o-",color=BACKEND_COLORS[backend],label=backend)
        wait.plot(x,[r["wait_ns"]/1e6 for r in group],"o-",color=BACKEND_COLORS[backend],label=backend)
    for ax, label in [(copies,"CUDA copy time (ms)"),(bytes_ax,"Candidate data sent to GPU (MiB)"),
                      (wait,"Host synchronization wait (ms)")]:
        axis(ax, caps, label)
        legend(ax)
    upl = sum(r["upload_bytes"] for r in samples if r["backend"]=="gpu-upload")
    res = sum(r["upload_bytes"] for r in samples if r["backend"]=="gpu-resident")
    text = (f"HBM residency reduces candidate uploads by {upl/res:.1f}× across the sweep." if res
            else "The HBM-resident backend recorded zero candidate upload bytes in this sweep.")
    return Plot(fig, "CPU–GPU eviction communication", text)


def crossover(_, data):
    samples = [r for r in data["crossover"] if r["samples"] >= 10]
    if not samples:
        return None
    fig, (cold, hot) = panels()
    bands = ("<0.1% changed", "0.1–<1% changed", "1–<10% changed", "≥10% changed")
    for band, label in enumerate(bands):
        group = [r for r in samples if r["update_band"] == band]
        if group:
            xs = [r["candidates"] for r in group]
            cold.scatter(xs, [r["compact_p95_us"] for r in group], color=COLORS[band], label=label)
            hot.scatter(xs, [r["compact_p95_us"]/r["resident_p95_us"] for r in group],
                        color=COLORS[band], label=label)
    cold.set_ylabel("Compact CPU eviction p95 (µs)")
    hot.set_ylabel("Compact CPU ÷ HBM-resident p95 (×)")
    hot.axhline(1, color="#94a3b8", linestyle=":")
    for ax in (cold,hot):
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Candidate-count bin lower bound")
        ax.grid(axis="y", alpha=.22)
        legend(ax)
    ratios = [r["compact_p95_us"]/r["resident_p95_us"] for r in samples]
    return Plot(fig, "CPU/GPU crossover by candidates and updated fraction",
                f"Across bins with at least 10 evictions, compact CPU p95 is {min(ratios):.2f}–{max(ratios):.2f}× resident GPU p95.")


def ratios(_, data):
    samples = [r for r in data["hardware"] if r["gpu_percent"] is not None]
    if not samples:
        return None
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    budgets = sorted({r["cache_budget_mib"] for r in samples})
    fields = (lambda r:(r["gpu_peak_device_bytes"] or 0)/1024,
              lambda r:100*r["budget_fallbacks"]/r["eviction_decisions"] if r["eviction_decisions"] else None,
              lambda r:r["eviction_p95_us"], lambda r:r["speedup_vs_compact"])
    labels = ("Peak device buffers (KiB)", "Evictions scored on CPU due to cap (%)",
              "Eviction p95 (µs)", "Replay speedup vs. compact CPU (×)")
    for i, budget in enumerate(budgets):
        for name, style in [("gpu-upload","s--"),("gpu-resident","o-")]:
            group = sorted((r for r in samples if r["backend"] == name and r["cache_budget_mib"] == budget),
                           key=lambda r:r["gpu_percent"])
            if not group:
                continue
            x = [r["gpu_percent"] for r in group]
            for ax, field in zip(axs.flat, fields):
                y = [field(r) for r in group]
                if any(v is not None for v in y):
                    ax.plot(x,y,style,color=COLORS[i % len(COLORS)],label=f"{budget/1024:g} GiB · {name}")
    for ax, label in zip(axs.flat, labels):
        ax.set_xlabel("GPU buffer cap (% of shared logical cache budget)")
        ax.set_ylabel(label)
        ax.grid(axis="y",alpha=.22)
        legend(ax)
    axs[1,1].axhline(1,color="#94a3b8",linestyle=":")
    useful = [r for r in samples if r["eviction_decisions"] and not r["budget_fallbacks"]]
    if useful:
        smallest = min(useful, key=lambda r:r["gpu_percent"])
        analysis = (f"The smallest tested ratio with no cap fallbacks is {smallest['gpu_percent']:g}% "
                    f"at {smallest['cache_budget_mib']/1024:g} GiB on {smallest['backend']}.")
    else:
        analysis = ("Every capped run with eviction pressure fell back at least once."
                    if any(r["eviction_decisions"] for r in samples)
                    else "There were no eviction decisions to test the GPU-to-cache ratios.")
    return Plot(fig, "CPU/cache-to-GPU size ratios", analysis)


PLOTS = {"eviction-timing": times, "communication": communication, "crossover": crossover, "ratios": ratios}
