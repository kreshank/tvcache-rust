"""Shared axes and figure metadata for the refresh plot groups."""
from dataclasses import dataclass
import matplotlib.pyplot as plt

NAMES = {"original": "Original", "fifo": "FIFO", "linear": "Linear", "lru": "LRU",
         "lfu": "LFU", "lfu-persistent": "Persistent LFU", "mlp": "MLP (synthetic)", "gdsf": "GDSF",
         "linear-fit": "Linear (fitted)", "mlp-es": "MLP (ES, 2 layers)", "mlp-es1": "MLP (ES, 1 layer)"}
COLORS = ("#475569", "#a64d00", "#6d28d9", "#1d4ed8", "#0e766e", "#be185d", "#0284c7", "#15803d")
BACKEND_COLORS = {"cpu-reference":"#475569", "cpu-compact":"#1d4ed8",
                  "gpu-upload":"#a64d00", "gpu-resident":"#0e766e"}


@dataclass
class Plot:
    figure: object
    title: str
    analysis: str


def panels():
    return plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")


def display(name):
    return NAMES.get(name, name)


def axis(ax, caps, label):
    ax.set_xscale("log", base=2)
    ax.set_xticks(caps, labels=[f"{cap:g}" for cap in caps])
    ax.minorticks_off()
    ax.set_xlabel("Shared cache budget (GiB)")
    ax.set_ylabel(label)
    ax.grid(axis="y", alpha=.22)


def legend(ax):
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, ncol=2)


def note(ax, message):
    ax.text(.5, .54, message, ha="center", transform=ax.transAxes, color="#475569")


def by_policy(rows):
    return {name: sorted((r for r in rows if r["policy"] == name),
                         key=lambda r: r["cache_budget_mib"])
            for name in dict.fromkeys(r["policy"] for r in rows)}


def curve(ax, rows, field, y_label):
    def value(row):
        return field(row) if callable(field) else row[field]

    data = [(name, [r["cache_budget_mib"]/1024 for r in group], [value(r) for r in group])
            for name, group in by_policy(rows).items()]
    identical = all((x, y) == data[0][1:] for _, x, y in data)
    for i, (name, x, y) in enumerate(data[:1] if identical else data):
        ax.plot(x, y, "o-", label=None if identical else display(name), color=COLORS[i % len(COLORS)])
    axis(ax, data[0][1], y_label)
    legend(ax)


def chosen_budget(rows):
    caps = sorted({r["cache_budget_mib"] for r in rows})
    return caps[len(caps)//2]
