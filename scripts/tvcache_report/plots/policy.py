"""Policy outcomes, modeled tool work, and full-epoch trends."""
from .common import COLORS, Plot, chosen_budget, curve, display, legend, note, panels


def hits(rows, _):
    fig, (h, a) = panels()
    curve(h, rows, "hit_rate_pct", "Hit rate (%)")
    curve(a, rows, "admission_rejections", "Admission rejections")
    best = max(rows, key=lambda r: r["hit_rate_pct"])
    return Plot(fig, "Hits and admissions",
                f"The highest hit rate is {best['hit_rate_pct']:.1f}% at {best['cache_budget_mib']/1024:g} GiB.")


def evictions(rows, _):
    fig, (entries, snapshots) = panels()
    curve(entries, rows, "evictions_per_1000", "Entries evicted per 1,000 accesses")
    curve(snapshots, rows, "snapshots_evicted", "Snapshot evictions")
    peak = max(r["evicted_entries"] for r in rows)
    return Plot(fig, "Eviction activity", f"The sweep records up to {peak:,} evicted entries in one replay.")


def tool_time(rows, _):
    fig, (tool, net) = panels()
    for ax, field, label in [(tool, "tool_ms_saved", "Tool work saved before snapshot costs (%)"),
                             (net, "net_ms_saved", "Net tool work saved (%)")]:
        curve(ax, rows, lambda r: 100*r[field]/r["baseline_tool_ms"] if r["baseline_tool_ms"] else None, label)
        ax.axhline(0, color="#94a3b8", linestyle=":")
    best = max(rows, key=lambda r: r["modeled_speedup"] or 0)
    value = 100*best["net_ms_saved"]/best["baseline_tool_ms"] if best["baseline_tool_ms"] else 0
    return Plot(fig, "Tool time saved", f"The best modeled net time saving is {value:+.1f}% with {display(best['policy'])}.")


def speedup(rows, _):
    fig, (factor, wall) = panels()
    curve(factor, rows, "modeled_speedup", "Modeled speedup vs. cache off (×)")
    factor.axhline(1, color="#94a3b8", linestyle=":")
    curve(wall, rows, "replay_wall_ms", "Measured Rust replay loop (ms)")
    values = [r["modeled_speedup"] for r in rows if r["modeled_speedup"] is not None]
    analysis = (f"Modeled tool-path speedup ranges from {min(values):.2f}× to {max(values):.2f}×."
                if values else "This trace has no measured tool time for a modeled speedup.")
    return Plot(fig, "Speedup and replay time", analysis)


def phases(rows, _):
    cap = chosen_budget(rows)
    selected = [r for r in rows if r["cache_budget_mib"] == cap]
    labels = [display(r["policy"]) for r in selected]
    fig, (work, latency) = panels()
    heights = [0.0]*len(selected)
    for field, label, color in [("command_ms","Current commands",COLORS[3]),
                               ("prefix_ms","Re-execute prefix","#93c5fd"),
                               ("create_ms","Create snapshots",COLORS[1]),
                               ("restore_ms","Restore snapshots",COLORS[4])]:
        y = [r[field]/1000 for r in selected]
        if any(y):
            work.bar(labels, y, bottom=heights, label=label, color=color)
            heights = [a+b for a,b in zip(heights,y)]
    work.axhline(selected[0]["baseline_tool_ms"]/1000, color="#94a3b8", linestyle=":", label="Cache off")
    work.set_ylabel("Summed modeled work (seconds)")
    for field, style, label in [("snapshot_create_p95_ms","o","Creation"),("snapshot_restore_p95_ms","s","Restore")]:
        y = [r[field] for r in selected]
        if any(value is not None for value in y):
            latency.plot(labels, y, style, label=label)
    if not latency.lines:
        note(latency, "No snapshot operations at this budget")
    latency.set_ylabel("Snapshot operation p95 (ms)")
    for ax in (work,latency):
        ax.tick_params(axis="x", labelrotation=25)
        legend(ax)
    largest = max(r["create_ms"]+r["restore_ms"] for r in selected)
    return Plot(fig, f"Replay phases at {cap/1024:g} GiB",
                f"At {cap/1024:g} GiB, snapshot creation and restores contribute up to {largest/1000:,.1f} seconds of summed work.")


def epochs(rows, data):
    cap = chosen_budget(rows)
    fig, (hits_ax, writes) = panels()
    selected = [r for r in data["epochs"] if r["cache_budget_mib"] == cap]
    for i, policy in enumerate(dict.fromkeys(r["policy"] for r in selected)):
        samples = [r for r in selected if r["policy"] == policy]
        for ax, field in [(hits_ax,"hit_rate_pct"),(writes,"snapshot_write_gib")]:
            ax.plot([r["epoch"] for r in samples], [r[field] for r in samples],
                    "o-", color=COLORS[i % len(COLORS)], label=display(policy))
    hits_ax.set_ylabel("Hit rate (%)")
    writes.set_ylabel("Snapshot creation (GiB)")
    for ax in (hits_ax, writes):
        ax.set_xlabel("Trace epoch")
        legend(ax)
    n = len({r["epoch"] for r in selected})
    return Plot(fig, f"Epochs at {cap/1024:g} GiB", f"The plot includes all {n} selected epochs with cache state carried across them.")


PLOTS = {"hits": hits, "evictions": evictions, "tool-time": tool_time,
         "speedup": speedup, "phases": phases, "epochs": epochs}
