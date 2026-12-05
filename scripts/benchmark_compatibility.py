#!/usr/bin/env python3
"""Run every implemented replay policy and independently score its decisions.

Run from any directory after `cargo build --release --bin replay`. By default,
replay the SkyRL-SQL and Terminal-Bench captures under ../tvcache-rollouts.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tvcache_eval.__main__ import bytes_from_mib
from tvcache_eval.evaluator import evaluate
from tvcache_eval.policies import ReferencePolicy
from tvcache_eval.trace import TraceError, load_trace, read_json, read_jsonl, read_manifest, trace_name

MIB = 1024**2
MAX_CAPACITY_MIB = 2**32 - 1
DEFAULT_CONFIG = ROOT / "configs/rollout-budgets.json"

DATASETS = ("skysql_temp1", "terminalbench_easy_temp1", "terminalbench_medium_temp1")


def default_budgets(catalog_bytes):
    # Span pressure and full retention using logical entry bytes, not JSONL size.
    return sorted({0, *(max(1, math.ceil(catalog_bytes / (MIB * divisor)))
                        for divisor in (32, 8, 4, 2, 1))})


def validate_budgets(budgets):
    if not isinstance(budgets, list) or not budgets or any(
        type(budget) is not int or not 0 <= budget <= MAX_CAPACITY_MIB for budget in budgets
    ):
        raise ValueError("budgets must be a nonempty list of nonnegative MiB integers fitting Rust's u32 capacity")
    if len(set(budgets)) != len(budgets):
        raise ValueError("duplicate budgets would overwrite decision logs")
    return sorted(budgets)


def load_budget_config(path):
    workloads = read_json(path)
    if not isinstance(workloads, dict):
        raise ValueError(f"{path}: expected an object keyed by workload name")
    for workload, settings in workloads.items():
        if not isinstance(settings, dict) or settings.keys() - {"budgets_mib", "external_budget_mib"}:
            raise ValueError(f"{path}: {workload} must specify budgets_mib and may specify external_budget_mib")
        try:
            settings["budgets_mib"] = validate_budgets(settings.get("budgets_mib"))
        except ValueError as exc:
            raise ValueError(f"{path}: {workload}: {exc}") from exc
        external = settings.get("external_budget_mib")
        if external is not None and (type(external) is not int or external < 0):
            raise ValueError(f"{path}: {workload}: external_budget_mib must be a nonnegative integer or null")
    return workloads


def epoch_reference(trace):
    """Exact-history reuse with an unlimited cache, carried or reset each epoch."""
    seen_by_phase = defaultdict(set)
    carried_hits = Counter()
    requests = Counter()
    for event in trace.events:
        phase = event["phase"]
        node_id = event["node_id"]
        requests[phase] += 1
        carried_hits[phase] += event["event_index"] != trace.nodes[node_id]["first_seen_event"]
        seen_by_phase[phase].add(node_id)
    return {str(phase): {"carried_hit_rate": carried_hits[phase] / count,
                         "reset_hit_rate": 1 - len(seen_by_phase[phase]) / count}
            for phase, count in requests.items()}


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(r.keys() for r in rows))))
        writer.writeheader()
        writer.writerows(rows)


def add_result(rows, epochs, scored, cell, reference, **native_metrics):
    rows.append({**cell, **native_metrics, **scored["metrics"]})
    epochs.extend({**cell, "epoch": int(phase), "requests": metrics["requests"],
                   "hits": metrics["hits"], "hit_rate": metrics["hit_rate"], **reference[phase]}
                  for phase, metrics in scored["by_phase"].items() if phase in reference)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def check_rust_bytes(trace, decisions, report):
    """Also check Rust's full-entry accounting (Python subtracts unused handles)."""
    resident = {}
    used = peak = 0
    for event, d in zip(trace.events, decisions, strict=True):
        assert (d["event_index"], d["node_id"]) == (event["event_index"], event["node_id"])
        assert d["hit"] == (d["node_id"] in resident)
        assert not d["store_snapshot"]
        for victim in d["evict"]:
            used -= resident.pop(victim)
        if d["admit"]:
            assert not d["hit"]
            size = trace.nodes[d["node_id"]]["cache_entry_bytes"]
            resident[d["node_id"]] = size
            used += size
        assert used <= report["capacity_bytes"]
        peak = max(peak, used)
    assert (used, peak) == (report["final_bytes"], report["peak_bytes_after_enforcement"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/rollout-replay")
    parser.add_argument("--rollouts-root", type=Path, default=ROOT.parent / "tvcache-rollouts")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help="JSON file with per-workload cache and snapshot storage budgets")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--datasets", nargs="+", choices=DATASETS)
    selection.add_argument("--traces", nargs="+", type=Path, help="explicit replay directories")
    parser.add_argument("--external-budget-mib", type=bytes_from_mib,
                        help="override the external snapshot storage cap for all selected workloads")
    parser.add_argument("--budgets-mib", nargs="+", type=int,
                        help="override each selected workload's default capacity grid (integer MiB)")
    args = parser.parse_args()
    try:
        config = load_budget_config(args.config.resolve())
        if args.budgets_mib is not None:
            args.budgets_mib = validate_budgets(args.budgets_mib)
    except ValueError as exc:
        parser.error(str(exc))
    paths = [path.resolve() for path in (args.traces or [
        args.rollouts_root / name / "replay" for name in (args.datasets or DATASETS)
    ])]
    if len(set(paths)) != len(paths):
        parser.error("duplicate traces would overwrite results")
    output = args.output.resolve()
    try:
        names = [trace_name(path, read_manifest(path)) for path in paths]
    except TraceError as exc:
        parser.error(str(exc))
    if len(set(names)) != len(names):
        parser.error("duplicate workload names would overwrite results")
    if output in paths:
        parser.error("choose an output directory separate from the replay inputs")
    output.mkdir(parents=True, exist_ok=True)
    (output / "completion.json").unlink(missing_ok=True)
    (output / "epochs.csv").unlink(missing_ok=True)
    rows, epochs, validation = [], [], []
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    run = {"git_revision": revision, "budget_config": str(args.config.resolve()),
           "budgets_mib": {}, "inputs": {}, "external_snapshot_budget_bytes_by_workload": {},
           "costs": "trace runtimes and prices; default zero cache overheads and storage prices",
           "external_snapshot_budget_bytes": args.external_budget_mib}
    for path in paths:
        trace = load_trace(path)
        dataset = trace.name
        settings = config.get(dataset, {})
        budgets = args.budgets_mib or settings.get("budgets_mib")
        if budgets is None:
            budgets = default_budgets(trace.validation["unique_cache_entry_bytes"])
        external_budget = args.external_budget_mib
        if external_budget is None and settings.get("external_budget_mib") is not None:
            external_budget = settings["external_budget_mib"] * MIB
        run["budgets_mib"][dataset] = budgets
        run["external_snapshot_budget_bytes_by_workload"][dataset] = external_budget
        run["inputs"][dataset] = {"trace_directory": str(path), "manifest": trace.manifest}
        dump(output / "run.json", run)
        validation.append({"workload": dataset, **trace.validation})
        reference = (epoch_reference(trace) if trace.manifest.get("capture_config", {}).get("epochs")
                     and all("phase" in event for event in trace.events) else {})
        for mib in budgets:
            run_dir = output / dataset / f"{mib}mib"
            run_dir.mkdir(parents=True, exist_ok=True)
            commands = [(["all"], run_dir / "rust"),
                        (["linear", "configs/lfu-persistent.json"], run_dir / "rust-persistent")]
            for mode, decisions_dir in commands:
                command = [str(ROOT / "target/release/replay"), str(path),
                           mode[0], str(mib), *mode[1:], f"--decisions={decisions_dir}"]
                reports = json.loads(subprocess.check_output(command, cwd=ROOT, text=True))
                dump(decisions_dir / "replay.json", reports)
                for report in reports:
                    label = "lfu-persistent" if len(mode) > 1 else report["policy"]
                    decisions = list(read_jsonl(decisions_dir / f"{report['policy']}.decisions.jsonl"))
                    check_rust_bytes(trace, decisions, report)
                    scored = evaluate(trace, memory_budget_bytes=mib * MIB, decisions=decisions)
                    metrics = scored["metrics"]
                    assert metrics["hits"] == report["hits"]
                    assert math.isclose(metrics["gross_hit_time_ms"], report["gross_tool_ms_saved"], rel_tol=1e-9, abs_tol=1e-7)
                    assert math.isclose(metrics["gross_hit_cost_usd"], report["gross_tool_cost_usd_saved"], rel_tol=1e-9, abs_tol=1e-7)
                    if mib == 0:
                        assert metrics["hits"] == metrics["peak_memory_bytes"] == 0
                    if mib * MIB >= trace.validation["unique_cache_entry_bytes"]:
                        assert metrics["hits"] == trace.validation["repeat_accesses"]
                    dump(decisions_dir / f"{label}.scored.json", scored)
                    add_result(
                        rows, epochs, scored, {"engine": "rust", "workload": dataset, "budget_mib": mib,
                                              "policy": label, "snapshots": False}, reference,
                        rust_peak_bytes=report["peak_bytes_after_enforcement"],
                        rust_final_bytes=report["final_bytes"],
                        rust_policy_ns_per_request=report["policy_ns"] / report["requests"],
                        rust_bypassed_missing_parent=report["bypassed_missing_parent"],
                        rust_peak_bytes_before_enforcement=report["peak_bytes_before_enforcement"],
                    )
            for snapshots in (False, True):
                for name in ("none", "lru", "lfu"):
                    scored = evaluate(trace, memory_budget_bytes=mib * MIB,
                                      policy=ReferencePolicy(name, snapshots=snapshots),
                                      external_budget_bytes=external_budget if snapshots else None)
                    metrics = scored["metrics"]
                    if name == "none" or mib == 0:
                        assert metrics["hits"] == metrics["peak_memory_bytes"] == 0
                    if name == "none":
                        assert metrics["net_time_saved_ms"] == metrics["net_cost_saved_usd"] == 0
                    if name != "none" and mib * MIB >= trace.validation["unique_cache_entry_bytes"]:
                        assert metrics["hits"] == trace.validation["repeat_accesses"]
                    dump(run_dir / f"python-{name}-snapshots-{snapshots}.json", scored)
                    add_result(rows, epochs, scored, {"engine": "python-reference", "workload": dataset,
                               "budget_mib": mib, "policy": name, "snapshots": snapshots}, reference)
            # Save after every budget so partial output remains inspectable.
            write_csv(output / "summary.csv", rows)
            if epochs:
                write_csv(output / "epochs.csv", epochs)
            print(f"{dataset} {mib} MiB: Rust policies scored and reference runs passed ({len(rows)} total)", flush=True)
        del trace
    dump(output / "validation.json", validation)
    dump(output / "completion.json", {"complete": True, "runs": len(rows),
         "rust_runs": sum(r["engine"] == "rust" for r in rows),
         "python_reference_runs": sum(r["engine"] == "python-reference" for r in rows),
         "checks": ["trace hashes and causal features", "decision residency and budgets",
                    "Rust full-entry peak/final bytes", "hit and gross savings agreement",
                    "no-cache controls; zero-budget controls when included",
                    "repeat ceiling whenever capacity holds the full entry catalog"]})
    print(f"Completed {len(rows)} runs. Reports: {output}")


if __name__ == "__main__":
    main()
