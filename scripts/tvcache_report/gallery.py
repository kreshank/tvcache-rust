"""Build the portable HTML report from individual benchmark figures."""
import base64
from html import escape
import json
from pathlib import Path


def encoded(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def create(output, data, figures, archives):
    sections = []
    for row in data["coverage"]:
        workload = row["workload"]
        cards = []
        for figure in figures:
            if figure["workload"] != workload:
                continue
            png = output / figure["png"]
            pdf = output / figure["pdf"]
            cards.append(
                f'<article><h3>{escape(figure["title"])}</h3>'
                f'<img loading="lazy" alt="{escape(figure["title"])}" src="data:image/png;base64,{encoded(png)}">'
                f'<p>{escape(figure["analysis"])}</p>'
                f'<p><a class="png" download="{escape(png.name)}">PNG</a> · '
                f'<a download="{escape(pdf.name)}" href="data:application/pdf;base64,{encoded(pdf)}">PDF</a></p></article>'
            )
        sections.append(f"<section><h2>{escape(workload)}</h2><div class='grid'>{''.join(cards)}</div></section>")

    coverage = "".join(
        f'<tr><td>{escape(r["workload"])}</td><td>{r["events"]:,} / {r["full_events"]:,}</td>'
        f'<td>{len(r["epochs"])}</td><td>{r["rollouts"]:,}</td>'
        f'<td>{"On" if r["snapshots"] else "Off"}</td></tr>' for r in data["coverage"]
    )
    costs = "".join(
        f'<tr data-r="{r["result_gib_hours"]:.12g}" data-s="{r["snapshot_gib_hours"]:.12g}" '
        f'data-w="{r["snapshot_write_gib"]:.12g}"><td>{escape(r["workload"])}</td>'
        f'<td>{escape(r["policy"])}</td><td>{r["cache_budget_mib"]/1024:g}</td>'
        f'<td>{r["result_gib_hours"]:.3f}</td><td>{r["snapshot_gib_hours"]:.3f}</td>'
        f'<td>{r["snapshot_write_gib"]:.2f}</td><td class="estimate">—</td></tr>' for r in data["summary"]
    )
    available = ("summary", "epochs", "timeline", "hardware", "crossover", "live")
    downloads = "".join(
        f'<li><a download="{name}.csv" href="data:text/csv;base64,{encoded(output / (name+".csv"))}">{name}.csv</a></li>'
        for name in available if (output / (name+".csv")).is_file() and (output / (name+".csv")).stat().st_size
    )
    downloads += (f'<li><a download="plot-analysis.md" href="data:text/markdown;base64,'
                  f'{encoded(output / "plot-analysis.md")}">Plot analyses</a></li>')
    archive_panels = "".join(
        f'<details data-archive="{index}"><summary>{escape(path.name)}</summary></details>'
        for index, path in enumerate(archives)
    )
    archive_data = json.dumps([encoded(path) for path in archives])
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>TVCache replay report</title><style>
body{{font:16px/1.55 system-ui,sans-serif;color:#172033;max-width:1280px;margin:2rem auto;padding:0 1rem}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:1rem}}
article{{border:1px solid #cbd5e1;border-radius:.4rem;padding:.7rem 1rem}}
article h3{{margin:.25rem 0;font-size:1rem}}img{{width:100%;display:block}}a{{color:#1d4ed8}}
td,th{{border-bottom:1px solid #cbd5e1;text-align:right;padding:.35rem .7rem}}td:first-child,th:first-child{{text-align:left}}
table{{border-collapse:collapse}}.scroll{{overflow:auto}}label{{display:inline-block;margin:.4rem .8rem .4rem 0}}
input{{width:8rem}}iframe{{width:100%;height:760px;border:1px solid #cbd5e1}}section{{margin:2rem 0}}
</style></head><body><h1>TVCache replay report</h1>
<p>One shared logical budget covers result keys and values, snapshot handles, and retained snapshot contents.
CUDA transfers carry policy candidate metadata. GPU caps apply to scorer device buffers, accounting for temporary buffer growth and excluding CUDA context memory.
The GPU-to-cache ratio uses the shared logical cache budget as its denominator, which can include external snapshot storage.</p>
<p>Snapshot timings and occupancy are modeled from captured traces. Live lookup latency, GPU idle time, rollout throughput, and process memory plots use the optional measured input CSV.</p>
<div class="scroll"><table><thead><tr><th>Workload</th><th>Accesses run / available</th><th>Epochs</th><th>Rollouts with calls</th><th>Snapshots</th></tr></thead>
<tbody>{coverage}</tbody></table></div>
{''.join(sections)}
<section><h2>Estimated storage cost</h2>
<p><strong>Cost = result GiB-hours × result rate + snapshot GiB-hours × snapshot rate + snapshot GiB written × write rate.</strong>
GiB-hours integrate retained contents over the trace. Snapshot bytes count every admission, including after eviction.
The calculator uses your rates and excludes compute, reads, and retention after the last recorded access.</p>
<label>Result $/GiB-hour <input id="result-rate" type="number" min="0" step="any"></label>
<label>Snapshot $/GiB-hour <input id="snapshot-rate" type="number" min="0" step="any"></label>
<label>Write $/GiB <input id="write-rate" type="number" min="0" step="any"></label>
<div class="scroll"><table><thead><tr><th>Workload</th><th>Policy</th><th>Budget (GiB)</th><th>Result GiB-hours</th><th>Snapshot GiB-hours</th><th>GiB written</th><th>Estimated $</th></tr></thead>
<tbody>{costs}</tbody></table></div></section>
<section><h2>Download data</h2><ul>{downloads}</ul></section>
{('<section><h2>Earlier reports</h2>'+archive_panels+'</section>') if archives else ''}
<script>
const rates = ["result-rate","snapshot-rate","write-rate"].map(id => document.getElementById(id));
for (const input of rates) input.addEventListener("input", () => {{
  const values = rates.map(input => Number(input.value));
  const active = rates.some(input => input.value !== "") && values.every(rate => Number.isFinite(rate) && rate >= 0);
  for (const row of document.querySelectorAll("tr[data-r]")) {{
    const cost = ["r","s","w"].reduce((sum,key,i) => sum + Number(row.dataset[key])*values[i], 0);
    row.querySelector(".estimate").textContent = active ? cost.toLocaleString(undefined,{{maximumFractionDigits:4}}) : "—";
  }}
}});
for (const link of document.querySelectorAll("a.png")) link.href = link.closest("article").querySelector("img").src;
const archives = {archive_data};
for (const panel of document.querySelectorAll("details[data-archive]")) panel.addEventListener("toggle", () => {{
  if (!panel.open || panel.querySelector("iframe")) return;
  const bytes = Uint8Array.from(atob(archives[Number(panel.dataset.archive)]), c => c.charCodeAt(0));
  const frame = document.createElement("iframe");
  frame.title = panel.querySelector("summary").textContent;
  frame.src = URL.createObjectURL(new Blob([bytes], {{type:"text/html;charset=utf-8"}}));
  panel.append(frame);
}});
</script></body></html>
"""
    target = output / "report.html"
    stage = target.with_suffix(".html.tmp")
    stage.write_text(page, encoding="utf-8")
    stage.replace(target)
    return target
