"""Shared cache footprint, capture timelines, and storage-cost quantities."""
from .common import COLORS, Plot, chosen_budget, curve, display, legend, panels


def footprint(rows, data):
    fig, (peak, clock) = panels()
    curve(peak, rows, "peak_combined_gib", "Peak combined cache charge (GiB)")
    caps = sorted({r["cache_budget_mib"]/1024 for r in rows})
    peak.plot(caps, caps, ":", color="#94a3b8", label="Budget")
    legend(peak)
    cap = chosen_budget(rows)
    for i, policy in enumerate(dict.fromkeys(r["policy"] for r in rows)):
        sample = [r for r in data["timeline"] if r["cache_budget_mib"] == cap and r["policy"] == policy]
        clock.step([r["minute"]/60 for r in sample], [r["combined_gib"] for r in sample],
                   where="post", label=display(policy), color=COLORS[i % len(COLORS)])
    clock.set_xlabel("Hours along the capture timeline")
    clock.set_ylabel(f"Peak per minute at {cap/1024:g} GiB (GiB)")
    legend(clock)
    maximum = max(r["peak_combined_gib"] for r in rows)
    return Plot(fig, "Combined cache footprint", f"Peak logical cache occupancy reaches {maximum:.3g} GiB in the sweep.")


def costs(rows, _):
    fig, (occupancy, writes) = panels()
    curve(occupancy, rows, "snapshot_gib_hours", "Integrated snapshot occupancy (GiB-hours)")
    curve(writes, rows, "snapshot_write_gib", "Cumulative snapshot writes (GiB)")
    maximum = max(r["snapshot_write_gib"] for r in rows)
    return Plot(fig, "Storage and write costs", f"Cumulative snapshot creation reaches {maximum:,.2f} GiB in one run.")


PLOTS = {"footprint": footprint, "costs": costs}
