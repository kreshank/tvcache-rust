#!/usr/bin/env python3
"""Full-trace replay, individual benchmark plots, and a portable TVCache report."""

import argparse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

# Benchmark defaults. Budget "MB" is binary MiB (1,048,576 bytes), as in Rust replay.
WORKLOADS = {
    "skysql_temp1": [512, 1024, 2048],
    "terminalbench_easy_temp1": [512, 1024, 2048],
    "terminalbench_medium_temp1": [512, 1024, 2048],
}
SNAPSHOTS = True
SNAPSHOT_RULE = "all"
ROLLOUTS = ROOT.parent / "tvcache-rollouts"
MODEL = ROOT / "results/learned-1g-val/models/small-belady.json"
REPLAY = ROOT / "target/release/replay"
PERSISTENT_WEIGHTS = ROOT / "configs/lfu-persistent.json"
OUTPUT = ROOT / "results/tvcache-refresh"
# Actual device-buffer caps as a percentage of the shared logical cache budget.
GPU_PERCENT = (0, 0.005, 0.025, 0.1)
HARDWARE = "auto"
ARCHIVES = ()


# Support both direct execution and python -m scripts.refresh_tvcache.
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from scripts.tvcache_report import gallery, replay


def hardware_mode(mode):
    if mode != "auto":
        return mode
    # Login nodes can expose a GPU without an allocation. Use CPU unless a
    # CUDA device has been assigned explicitly or through Slurm.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    assigned = visible not in ("", "-1") and (visible is not None or os.environ.get("SLURM_JOB_GPUS"))
    if assigned and shutil.which("nvidia-smi"):
        result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False)
        if result.returncode == 0 and result.stdout.strip():
            return "cuda"
    return "cpu"


def serve(output, port):
    handler = partial(SimpleHTTPRequestHandler, directory=str(output))
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        actual = server.server_address[1]
        print(f"Serving http://127.0.0.1:{actual}/report.html", flush=True)
        print(f"SSH forwarding: ssh -L {actual}:127.0.0.1:{actual} YOUR_SSH_HOST", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", type=Path, default=ROLLOUTS, help="root containing WORKLOAD/replay")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--replay", type=Path, default=REPLAY, help="built Rust replay binary")
    parser.add_argument("--persistent-weights", type=Path, default=PERSISTENT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workload", action="append", metavar="NAME[:MB,MB,...]",
                        help="repeat to select workloads and optionally override their budgets in MiB")
    parser.add_argument("--snapshots", action=argparse.BooleanOptionalAction, default=SNAPSHOTS)
    parser.add_argument("--snapshot-rule", choices=replay.SNAPSHOT_RULES, default=SNAPSHOT_RULE,
                        help="which admitted entries keep snapshots under baseline policies: "
                             "all, or the paper's runtime > create + restore rule; gdsf chooses its own")
    parser.add_argument("--hit-execution", choices=("lazy", "background"), default="lazy",
                        help="background: return hits at once and run stateful calls in the rollout's "
                             "sandbox during generation, so later misses need no prefix replay")
    parser.add_argument("--prefork", action="store_true",
                        help="keep one warm fork per stored snapshot (proactive forking)")
    parser.add_argument("--snapshot-timing", choices=("blocking", "async"), default="blocking",
                        help="async: snapshots are taken while the model generates; only the part "
                             "outlasting the gap before the rollout's next call is charged")
    parser.add_argument("--policies", nargs="+", choices=replay.POLICIES, default=replay.POLICIES)
    parser.add_argument("--policy-files", type=Path,
                        help="JSON {workload: {linear|mlp|mlp1|gdsf: path}} of per-trace fitted policies")
    parser.add_argument("--limit-events", type=int, help="optional prefix length for smoke tests")
    parser.add_argument("--hardware", choices=("auto", "off", "cpu", "cuda"), default=HARDWARE)
    parser.add_argument("--gpu-percent", type=float, nargs="+", default=GPU_PERCENT,
                        help="GPU buffer caps as percentages of the logical shared cache budget")
    parser.add_argument("--plots-only", action="store_true", help="reuse saved replay data")
    parser.add_argument("--plots", nargs="+", default=["all"], metavar="GROUP_OR_NAME")
    parser.add_argument("--list-plots", action="store_true")
    parser.add_argument("--live-csv", type=Path, help="optional measured lookup, GPU idle, throughput, and footprint data")
    parser.add_argument("--archive", action="append", type=Path,
                        help="embed an earlier self-contained HTML report (repeatable)")
    parser.add_argument("--serve", action="store_true", help="serve the generated directory on loopback")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    from scripts.tvcache_report import plots

    if args.list_plots:
        for group, entries in plots.GROUPS.items():
            print(f"{group}: {', '.join(entries)}")
        return 0
    if args.limit_events is not None and args.limit_events < 1:
        parser.error("--limit-events must be positive")
    if len(set(args.policies)) != len(args.policies):
        parser.error("duplicate policies")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    if any(not math.isfinite(p) or not 0 <= p <= 100 for p in args.gpu_percent):
        parser.error("--gpu-percent values must be finite and between 0 and 100")
    args.gpu_percent = tuple(sorted(set(args.gpu_percent)))
    for key in ("rollouts", "model", "replay", "persistent_weights", "output"):
        setattr(args, key, getattr(args, key).resolve())
    if args.policy_files:
        args.policy_files = json.loads(args.policy_files.read_text())

    workloads = {}
    for value in args.workload or WORKLOADS:
        name, sep, override = value.partition(":")
        if not name or Path(name).name != name or name in {".", ".."} or name in workloads:
            parser.error(f"invalid or duplicate workload {name!r}")
        try:
            budgets = [int(x) for x in override.split(",")] if sep else WORKLOADS[name]
        except (ValueError, KeyError):
            parser.error(f"workload {name!r} needs a valid MiB budget list")
        if not budgets or len(set(budgets)) != len(budgets) or any(not 0 < b <= 2**32-1 for b in budgets):
            parser.error(f"workload {name!r} needs distinct positive MiB budgets")
        workloads[name] = sorted(budgets)
    groups = []
    for value in args.plots:
        if value == "all":
            groups.extend(plots.PLOTS)
        elif value in plots.GROUPS:
            groups.extend(plots.GROUPS[value])
        elif value in plots.PLOTS:
            groups.append(value)
        else:
            parser.error(f"unknown plot group or name {value!r}; use --list-plots")
    groups = list(dict.fromkeys(groups))

    output = args.output
    data_file = output / "benchmark.json"
    try:
        if args.plots_only:
            if args.workload:
                parser.error("workloads and budgets are fixed by benchmark.json in --plots-only mode")
            data = json.loads(data_file.read_text())
        else:
            args.hardware = hardware_mode(args.hardware)
            required = [args.replay]
            if "mlp" in args.policies or args.hardware != "off":
                required.append(args.model)
            if "lfu-persistent" in args.policies:
                required.append(args.persistent_weights)
            for path in required:
                if not path.is_file():
                    parser.error(f"required input does not exist: {path}")
            rule = f" ({args.snapshot_rule})" if args.snapshots else ""
            print(f"Snapshots {'on' if args.snapshots else 'off'}{rule} · backend profiling {args.hardware}", flush=True)
            data = replay.benchmark(args, workloads)
            data["settings"] = dict(workloads=workloads, snapshots=args.snapshots,
                                    snapshot_rule=args.snapshot_rule if args.snapshots else None,
                                    snapshot_timing=args.snapshot_timing,
                                    hardware=args.hardware, gpu_percent=args.gpu_percent,
                                    policies=args.policies, limit_events=args.limit_events,
                                    rollout_root=str(args.rollouts), model=str(args.model),
                                    model_sha256=replay.digest(args.model) if args.model.is_file() else None,
                                    replay_binary=str(args.replay), replay_sha256=replay.digest(args.replay))
            output.mkdir(parents=True, exist_ok=True)
            replay.write_json(data_file, data)
            (output / "plots.json").unlink(missing_ok=True)
            for name in ("summary", "epochs", "timeline", "hardware", "crossover"):
                replay.write_csv(output / f"{name}.csv", data[name])
        if args.live_csv:
            data["live"] = plots.live.read_measurements(args.live_csv, data["coverage"])
        replay.write_csv(output / "live.csv", data.get("live", []))
        saved_archives = data.get("settings", {}).get("archives", ARCHIVES)
        archives = [Path(p).resolve() for p in (args.archive if args.archive is not None else saved_archives)]
        if output / "report.html" in archives:
            parser.error("--archive must point to an earlier report outside the current report path")
        for path in archives:
            if not path.is_file():
                parser.error(f"archive report does not exist: {path}")
        figures = plots.generate(data, output, groups)
        report = gallery.create(output, data, figures, archives)
        if archives or args.archive is not None or args.live_csv:
            data.setdefault("settings", {})["archives"] = [str(path) for path in archives]
            replay.write_json(data_file, data)
        print(f"{len(figures)} figures · {report}", flush=True)
        if args.serve:
            serve(output, args.port)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
