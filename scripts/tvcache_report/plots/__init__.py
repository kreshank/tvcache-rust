"""Generate individual figures or groups from saved refresh data."""
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import hardware, live, policy, storage
from ..replay import write_json

GROUPS = {"policy": policy.PLOTS, "storage": storage.PLOTS,
          "hardware": {key: fn for key, fn in hardware.PLOTS.items() if key != "ratios"},
          "ratios": {"ratios": hardware.ratios}, "live": live.PLOTS}
PLOTS = {key: fn for group in GROUPS.values() for key, fn in group.items()}


@dataclass
class Figure:
    workload: str
    figure: str
    title: str
    analysis: str
    png: str
    pdf: str


def generate(data, output, selected):
    folder = output / "plots"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = output / "plots.json"
    old = []
    if manifest.exists():
        import json
        old = json.loads(manifest.read_text())
    # Preserve plots outside the selected slice when refreshing a subset.
    figures = {(f["workload"], f["figure"]): f for f in old if f["figure"] not in selected}
    for coverage in data["coverage"]:
        workload = coverage["workload"]
        assert Path(workload).name == workload and workload not in {".", ".."}
        local = {name: [row for row in data.get(name, []) if row["workload"] == workload]
                 for name in ("summary", "epochs", "timeline", "hardware", "crossover", "live")}
        for name in selected:
            plot = PLOTS[name](local["summary"], local)
            if plot is None:
                continue
            stem = f"{workload}-{name}"
            title = f"{workload} · {plot.title}"
            plot.figure.suptitle(title)
            for suffix in ("png", "pdf"):
                plot.figure.savefig(folder / f"{stem}.{suffix}", dpi=150)
            plt.close(plot.figure)
            figures[workload, name] = asdict(Figure(workload, name, title, plot.analysis,
                                                   f"plots/{stem}.png", f"plots/{stem}.pdf"))
    result = list(figures.values())
    write_json(manifest, result)
    (output / "plot-analysis.md").write_text("# Replay plot analyses\n\n" + "".join(
        f"{i}. [{figure['title']}]({figure['png']}) — {figure['analysis']}\n"
        for i, figure in enumerate(result, 1)))
    return result
