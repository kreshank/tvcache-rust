"""Measure replay backends on identical traces and reject decision mismatches."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import tempfile

from benchmark_compatibility import DEFAULT_CONFIG, ROOT, default_budgets, load_budget_config, validate_budgets
from tvcache_eval.trace import load_trace

CPU_BACKENDS = ("cpu-reference", "cpu-compact")
BACKENDS = (*CPU_BACKENDS, "gpu-upload", "gpu-resident")
DEFAULT_MODEL = ROOT / "results/learned-1g-val/models/small-belady.json"


def signature(report, path):
    digest = hashlib.sha256()
    file, = path.glob("*.decisions.jsonl")
    with file.open("rb") as decisions:
        for chunk in iter(lambda: decisions.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest(), [sample["victim"] for sample in report["profile"]["evictions"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--replay", type=Path, default=ROOT / "target/release/replay")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--budgets-mib", type=int, nargs="+")
    parser.add_argument("--limit-events", type=int)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--backends", nargs="+", choices=BACKENDS, default=CPU_BACKENDS)
    args = parser.parse_args()
    if args.repeats < 1 or (args.limit_events is not None and args.limit_events < 1):
        parser.error("repeats and event limit must be positive")
    if CPU_BACKENDS[0] not in args.backends or len(args.backends) != len(set(args.backends)):
        parser.error("select distinct backends including cpu-reference for decision checks")
    config = load_budget_config(args.config)
    override = validate_budgets(args.budgets_mib) if args.budgets_mib else None
    reports = []
    for directory in args.traces:
        trace = load_trace(directory)
        workload = trace.name
        budgets = override or config.get(workload, {}).get("budgets_mib")
        if budgets is None:
            budgets = default_budgets(trace.validation["unique_cache_entry_bytes"])
        for budget in budgets:
            reference = None
            for repeat in range(args.repeats):
                # Rotate order so warm file caches and machine drift favor no backend.
                order = args.backends[repeat % len(args.backends):] + args.backends[:repeat % len(args.backends)]
                group = []
                for backend in order:
                    with tempfile.TemporaryDirectory(prefix="tvcache-hierarchy-") as tmp:
                        cmd = [str(args.replay.resolve()), str(directory.resolve()), "mlp", str(budget),
                               str(args.model.resolve()), f"--backend={backend}", "--profile",
                               f"--decisions={tmp}"]
                        if args.limit_events is not None:
                            cmd.append(f"--limit-events={args.limit_events}")
                        report, = json.loads(subprocess.check_output(cmd))
                        if report["profile"]["backend"] != backend:
                            raise ValueError(f"expected backend {backend}")
                        if report["profile"]["gpu_fallbacks"]:
                            raise ValueError(f'{backend} used CPU fallback: {report["profile"]["gpu_error"]}')
                        checksum, victims = signature(report, Path(tmp))
                    group.append((backend, checksum, victims, report))
                expected = next((checksum, victims) for backend, checksum, victims, _ in group
                                if backend == "cpu-reference")
                if reference is not None and reference != expected:
                    raise ValueError(f"reference decisions changed for {workload} at {budget} MiB")
                reference = expected
                for backend, checksum, victims, report in group:
                    if (checksum, victims) != reference:
                        raise ValueError(f"{workload} {budget} MiB {backend} differs from CPU decisions")
                    reports.append(dict(workload=workload, budget_mib=budget, repeat=repeat,
                                        decisions_sha256=checksum, report=report))
                print(f"{workload} {budget} MiB repeat {repeat + 1}: decision parity", flush=True)
    result = dict(format="tvcache-hierarchy-v1", hostname=socket.gethostname(),
                  git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                                       text=True).strip(),
                  model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  limit_events=args.limit_events, backends=list(args.backends), runs=reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
