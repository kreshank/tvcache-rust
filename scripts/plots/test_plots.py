"""Small input-contract and end-to-end checks for plotting only."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from common import (ORIGINAL, Run, num, read_csv, select_budget, eviction_cells,
                    capacity_axis, zero_capacity_control, aggregate_seeds, seed_errors,
                    LEARNED_POLICIES, color, line_style)
from plots_hierarchy import summarize, write_plots
from plots_epochs import render as render_epochs
from plots_seed_summary import render as render_seed_summary

SCRIPTS = Path(__file__).resolve().parent


def fixture(directory, workloads=("example",)):
    directory.mkdir(parents=True)
    rows = []
    for workload in workloads:
        for policy, elapsed in ((ORIGINAL, 200), ("linear", 100), ("future-policy", 150)):
            rows.append(dict(engine="rust", snapshots="False", workload=workload,
                policy=policy, budget_mib=1, hit_rate=.75, baseline_tool_time_ms=1000,
                baseline_tool_cost_usd=0, net_time_saved_ms=1000-elapsed,
                modeled_request_ms=elapsed, gross_hit_time_ms=900, net_cost_saved_usd=0,
                rust_policy_ns_per_request=1000))
    write_rows(directory, rows)
    return rows


def write_rows(directory, rows):
    with (directory / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


class PlotTests(unittest.TestCase):
    def test_saved_policy_selection_filters_plots_without_changing_inputs(self):
        source = self.root / "input"
        original = fixture(source)
        (source/'run.json').write_text(json.dumps({'plot_policies':[ORIGINAL,'linear']}))
        args = self.args(source)
        self.assertEqual({r['policy'] for r in Run(args).rows},{ORIGINAL,'linear'})
        self.assertEqual(len(read_csv(source/'summary.csv',['policy'])),len(original))
        args.all_policies = True
        self.assertEqual(len(Run(args).rows),3)
        args.all_policies = False
        args.policies = ['future-policy']
        self.assertEqual([r['policy'] for r in Run(args).rows],['future-policy'])
        args.policies = ['missing-policy']
        with self.assertRaisesRegex(ValueError,'requested policies absent'):
            Run(args)

    def test_learned_policy_colors_and_solid_lines(self):
        from matplotlib.colors import to_hex
        self.assertEqual(len({to_hex(color(p)) for p in LEARNED_POLICIES}),len(LEARNED_POLICIES))
        self.assertEqual(to_hex(color('lin-belady')),to_hex(color('linear')))
        self.assertEqual(line_style('lin-belady'),'-')
        self.assertEqual(line_style('small-belady'),'-')
        self.assertEqual(line_style('big-belady'),'-')
        self.assertEqual(line_style(ORIGINAL),'-')

    def test_aggregation_keeps_seed_ratios_and_rejects_unmatched_seeds(self):
        rows = []
        for seed, baseline, remaining in ((42, 100, 50), (43, 200, 100), (44, 400, 100)):
            for policy in (ORIGINAL, "lru"):
                rows.append(dict(family="example", seed=seed, workload=f"example-{seed}",
                    policy=policy, budget_mib=1024,
                    improvement=0 if policy==ORIGINAL else 1-remaining/baseline))
        grouped = aggregate_seeds(rows, ["improvement"])
        lru = next(r for r in grouped if r['policy']=="lru")
        self.assertEqual(lru['workload'], 'example')
        self.assertEqual(lru['seeds'], 3)
        self.assertAlmostEqual(lru['improvement'], (0.5+0.5+0.75)/3)
        self.assertNotAlmostEqual(lru['improvement'], 1-250/700)
        lower, upper = seed_errors([lru], 'improvement')
        self.assertAlmostEqual(lru['improvement']-lower[0], .5)
        self.assertAlmostEqual(lru['improvement']+upper[0], .75)
        for invalid in (rows[:-1], rows+[rows[-1]]):
            with self.assertRaisesRegex(ValueError, "same completed seeds"):
                aggregate_seeds(invalid, ["improvement"])

    def test_seed_summary_normalizes_each_trace_and_reports_observed_range(self):
        source = self.root / "seed-suite"
        source.mkdir()
        rows = []
        for family in ("a", "b"):
            for seed, fraction in ((42, .5), (43, .7)):
                for policy in (ORIGINAL, "lru"):
                    for budget in (1024, 2048):
                        rows.append(dict(engine="rust", snapshots="False", family=family, seed=seed,
                            workload=f"{family}-{seed}", policy=policy, budget_mib=budget,
                            hit_rate=fraction, baseline_tool_time_ms=1000*(seed-41),
                            net_time_saved_ms=fraction*1000*(seed-41), requests=100, evictions=10))
        write_rows(source, rows)
        paths = render_seed_summary(self.args(source))
        self.assertEqual(len(paths), 3)
        data = read_csv(paths[1].with_suffix('.csv'), ["mean", "minimum", "maximum", "seeds"])
        for row in data:
            self.assertAlmostEqual(float(row['mean']), .6)
            self.assertAlmostEqual(float(row['minimum']), .5)
            self.assertAlmostEqual(float(row['maximum']), .7)
            self.assertEqual(int(row['seeds']), 2)
        write_rows(source, rows[:-1])
        with self.assertRaisesRegex(ValueError, "same completed seeds"):
            render_seed_summary(self.args(source))

    def test_rollout_epoch_plot_uses_selected_capacity_and_engine(self):
        source = self.root / "rollouts"
        rows = fixture(source, ("skysql_temp1", "terminalbench_easy_temp1"))
        rows += [{**row, "budget_mib": 4} for row in rows]
        write_rows(source, rows)
        with (source / "epochs.csv").open("w", newline="") as stream:
            epochs = [{**row, "epoch": epoch, "carried_hit_rate": .5, "reset_hit_rate": .2}
                      for row in rows for epoch in (0, 1)]
            writer = csv.DictWriter(stream, fieldnames=list(epochs[0]))
            writer.writeheader()
            writer.writerows(epochs)
        args = self.args(source)
        args.budget_position = "largest"
        args.policies = ["linear"]
        [figure] = render_epochs(args)
        plotted = read_csv(figure.with_suffix(".csv"), ["epoch", "carried_hit_rate", "reset_hit_rate"])
        self.assertEqual(len(plotted), 4)
        self.assertEqual({(row["policy"], row["budget_mib"]) for row in plotted}, {("linear", "4")})
        self.assertEqual({row["workload"] for row in plotted}, {"skysql_temp1", "terminalbench_easy_temp1"})

    def test_capacity_axis_spaces_doublings_equally_and_keeps_zero_off_axis(self):
        fig, ax = plt.subplots()
        self.addCleanup(plt.close, fig)
        capacity_axis(ax)
        ax.set_xlim(1, 16)
        fig.canvas.draw()
        positions = [ax.transData.transform((v, 0))[0] for v in (1, 2, 4, 8, 16)]
        gaps = [b-a for a, b in zip(positions, positions[1:])]
        for gap in gaps:
            self.assertAlmostEqual(gap, gaps[0])
        zero_capacity_control(ax, [0, 0])
        self.assertEqual(ax.get_xscale(), "log")
        self.assertEqual(len(ax.lines), 0)
        self.assertIn("0 MiB control", ax.texts[0].get_text())
        capacity_axis(ax, [512,1024,1536,2048])
        self.assertEqual(list(ax.get_xticks()),[512,1024,1536,2048])
        self.assertLess(ax.get_xlim()[1],4096)

    def test_equal_hits_do_not_imply_absence_of_eviction(self):
        rows = [dict(workload="x", policy=p, budget_mib=1, evictions=e, hit_rate=.5)
                for p, e in (("lru", 2), ("lfu", 3))]
        cell = eviction_cells(rows)[0]
        self.assertEqual(cell["hit_rate_spread"], 0)
        self.assertEqual(cell["maximum_evictions"], 3)
        for row in rows:
            row["evictions"] = 0
        self.assertEqual(eviction_cells(rows)[0]["maximum_evictions"], 0)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def args(self, source, engine="rust", snapshots="off"):
        return argparse.Namespace(input=source, output=self.root / "plots", engine=engine,
                                  snapshots=snapshots, budget_position="smallest")

    def test_capacity_selection_uses_tested_positive_budgets(self):
        rows = [{"budget_mib": v} for v in (0, 64, 256, 1024, 2048, 4096)]
        for position, expected in (("smallest", 64), ("middle", 1024), ("largest", 4096)):
            budget, chosen = select_budget(rows, position)
            self.assertEqual(budget, expected)
            self.assertEqual(len(chosen), 1)

    def test_duplicates_are_rejected(self):
        source = self.root / "input"
        rows = fixture(source)
        write_rows(source, rows + [rows[0]])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            Run(self.args(source))

    def test_bad_columns_and_nonfinite_values(self):
        path = self.root / "bad.csv"
        path.write_text("other\n1\n")
        with self.assertRaisesRegex(ValueError, "missing columns"):
            read_csv(path, ["hit_rate"])
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            num({"value": "nan"}, "value")

    def test_engines_and_snapshot_modes_stay_separate(self):
        source = self.root / "input"
        rows = fixture(source)
        for snapshots in ("True", "False"):
            rows.append({**rows[0], "engine": "python-reference", "snapshots": snapshots})
        write_rows(source, rows)
        rust = Run(self.args(source))
        reference = Run(self.args(source, "python-reference", "on"))
        self.assertEqual(len(rust.rows), 3)
        self.assertEqual(len(reference.rows), 1)
        self.assertNotEqual(rust.output, reference.output)

    def test_batch_directories_arithmetic_and_zero_costs(self):
        one, three = self.root / "run-one", self.root / "run-three"
        fixture(one)
        fixture(three, ("one", "two", "three"))
        for source in (one, three):
            rows = read_csv(source / "summary.csv", ["policy"])
            controls = [{**r, "budget_mib": 0, "hit_rate": 0, "net_time_saved_ms": 0,
                         "modeled_request_ms": 1000, "gross_hit_time_ms": 0} for r in rows]
            write_rows(source, rows + controls)
        result = subprocess.run([sys.executable, str(SCRIPTS / "plots_all.py"),
            "--inputs", str(one), str(three), "--output", str(self.root / "plots"), "--skip", "paper"],
            cwd=self.root, capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("skip cost_saved: no defined normalized values", result.stdout)
        for source in (one, three):
            gallery = self.root / "plots" / source.name
            self.assertTrue((gallery / "index.html").exists())
            self.assertEqual(len(list(gallery.rglob("*.png"))), 5)
            csv_path = gallery / "rust-snapshots-off/tradeoffs/vs_original.csv"
            rows = read_csv(csv_path, ["time_reduction_vs_original"])
            for r in rows:
                expected = (0 if num(r, "budget_mib") == 0 else
                            {ORIGINAL: 0, "linear": .5, "future-policy": .25}[r["policy"]])
                self.assertAlmostEqual(num(r, "time_reduction_vs_original"), expected)
                self.assertEqual(r["display_role"], "off-axis zero control" if num(r, "budget_mib") == 0 else "curve")
            metadata = json.loads(csv_path.with_suffix(".json").read_text())
            self.assertIn(str(source / "summary.csv"), metadata["sources_sha256"])
            capacity_rows = read_csv(gallery / "rust-snapshots-off/capacity/hit_rate.csv", ["display_role"])
            self.assertTrue(any(r["display_role"] == "off-axis zero control" for r in capacity_rows))
        self.assertTrue((self.root / "plots/index.html").exists())


class HierarchyPlotTests(unittest.TestCase):
    def test_cpu_gpu_comparison_keeps_no_eviction_cases(self):
        def run(backend, budget):
            gpu = dict(upload_bytes=96, download_bytes=8, upload_ms=.01, kernel_ms=.02,
                       download_ms=.01, pack_ns=100, wait_ns=40000)
            samples = []
            if budget == 1:
                samples.append(dict(candidate_count=2, selection_ns=1000, total_ns=2000))
                if backend.startswith("gpu-"):
                    samples[0]["gpu"] = gpu
            return dict(workload="test", budget_mib=budget, report=dict(
                requests=10, replay_wall_ns=20000, candidate_build_wall_ns=0,
                profile=dict(backend=backend, setup_wall_ns=50, metadata_wall_ns=100,
                             evictions=samples)))

        budgets = [1, 2, 4, 8, 16, 32]
        runs = [run(backend, budget) for budget in budgets
                for backend in ("cpu-reference", "cpu-compact", "gpu-upload", "gpu-resident")]
        rows = {(row["backend"], row["budget_mib"]): row for row in summarize(runs)}
        self.assertEqual(rows["gpu-resident", 1]["upload_bytes"], 96)
        self.assertEqual(rows["cpu-compact", 1]["eviction_p99_us"], 2)
        self.assertIsNone(rows["cpu-compact", 1]["upload_bytes"])
        self.assertIsNone(rows["gpu-resident", 32]["eviction_p95_us"])
        self.assertEqual(rows["gpu-resident", 32]["upload_bytes"], 0)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch.object(Figure, "savefig", autospec=True, side_effect=Figure.savefig) as save:
                write_plots({"runs": runs}, output)
            comparison, _ = next(call.args for call in save.call_args_list
                                 if call.args[1].name == "test-comparison.png")
            for axis in comparison.axes:
                self.assertEqual(axis.get_xscale(), "log")
                self.assertEqual(list(axis.get_xticks()), budgets)
                self.assertEqual([tick.get_text() for tick in axis.get_xticklabels()],
                                 [str(budget) for budget in budgets])
            self.assertIn("No evictions at 2, 4, 8, 16, 32 MiB", comparison.axes[1].get_title())
            self.assertEqual({f.name for f in output.iterdir()},
                             {"summary.csv", "test-comparison.png", "test-phases.png"})


if __name__ == "__main__":
    unittest.main()
