"""Run the Rust policies and independently account for results and snapshots."""

from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import csv
import json
from pathlib import Path
import subprocess
import tempfile

from tvcache_eval.evaluator import evaluate, percentile
from tvcache_eval.policies import ReferencePolicy
from tvcache_eval.trace import load_trace, read_jsonl

MIB = 2**20
GIB = 2**30
POLICIES = ("original", "fifo", "linear", "lru", "lfu", "lfu-persistent", "mlp", "gdsf",
            "linear-fit", "mlp-es", "mlp-es1")
# Policies that choose their own snapshots (Rust `--snapshot-rule=policy`).
OWN_SNAPSHOTS = {"gdsf"}
# Policies fitted per trace: name -> (replay mode, key in --policy-files). Without a
# file they are skipped; gdsf without a file runs with its default parameters.
FITTED = {"linear-fit": ("linear", "linear"), "mlp-es": ("mlp", "mlp"), "mlp-es1": ("mlp", "mlp1"),
          "gdsf": ("gdsf", "gdsf")}
SNAPSHOT_RULES = ("all", "paper")
MAX_SNAPSHOT_CHARGE = 2**32 - 1  # src/policy/snapshot.rs
BACKENDS = ("cpu-reference", "cpu-compact", "gpu-upload", "gpu-resident")


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    else:
        path.write_text("")


def snapshot_sizes(trace, cap):
    """External bytes of every snapshot that could fit the combined budget."""
    sizes = {}
    for node_id, node in trace.nodes.items():
        snapshot = node["snapshot_candidate"]
        if snapshot is not None:
            combined = node["cache_entry_bytes"] + snapshot["external_bytes"]
            if combined <= min(cap, MAX_SNAPSHOT_CHARGE):
                sizes[node_id] = snapshot["external_bytes"]
    return sizes


def charge_catalog(trace, directory, cap, snapshots):
    """Encode the combined cap in the Rust runner's single entry-size field.

    Used for result-only runs and for the MLP hardware profile (the compact
    and GPU backends are result-only engines). Policy outcomes with snapshots
    use the Rust snapshot rule instead; with rule `all` the two agree."""
    eligible = {}
    with (directory / "nodes.jsonl").open("w") as output:
        for node_id, node in trace.nodes.items():
            row = {**node, "snapshot_candidate": None}
            snapshot = node["snapshot_candidate"]
            if snapshot is not None:
                size = snapshot["external_bytes"]
                combined = node["cache_entry_bytes"] + size
                if snapshots and combined <= cap:
                    row["cache_entry_bytes"] = combined
                    eligible[node_id] = size
                else:
                    row["cache_entry_bytes"] -= snapshot["handle_bytes"]
            output.write(json.dumps(row, separators=(",", ":")) + "\n")
    return eligible


def snapshot_rule(args, mode):
    if not args.snapshots:
        return None
    return "policy" if mode in OWN_SNAPSHOTS else args.snapshot_rule


def fitted_file(args, workload, mode):
    """Per-trace fitted file for a FITTED policy, or None."""
    files = (getattr(args, "policy_files", None) or {}).get(workload, {})
    path = files.get(FITTED[mode][1]) if mode in FITTED else None
    return path if path and Path(path).is_file() else None


def run_rust(args, trace_dir, budget, mode, decisions, *, backend=None, gpu_bytes=None, rule=None, workload=None):
    native_mode = "linear" if mode == "lfu-persistent" else FITTED.get(mode, (mode,))[0]
    cmd = [str(args.replay), str(trace_dir), native_mode, str(budget)]
    if rule is not None:
        cmd.append(f"--snapshot-rule={rule}")
    if mode == "mlp":
        cmd.append(str(args.model))
    if mode == "lfu-persistent":
        cmd.append(str(args.persistent_weights))
    fitted = fitted_file(args, workload, mode)
    if fitted:
        cmd.append(str(fitted))
    if native_mode == "mlp" and mode != "mlp" and backend is None:
        cmd.append("--backend=cpu-compact")  # identical decisions, faster
    cmd.append(f"--decisions={decisions}")
    if backend is not None:
        cmd.extend((f"--backend={backend}", "--profile"))
    if gpu_bytes is not None:
        cmd.append(f"--gpu-budget-bytes={gpu_bytes}")
    if args.limit_events is not None:
        cmd.append(f"--limit-events={args.limit_events}")
    try:
        return json.loads(subprocess.check_output(cmd, text=True))
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Rust replay failed for {mode} at {budget} MiB (exit {exc.returncode})") from exc


def decision_path(directory, report):
    return directory / f"{report['policy']}.decisions.jsonl"


def digest(path):
    with path.open("rb") as stream:
        return sha256_stream(stream)


def sha256_stream(stream):
    result = sha256()
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        result.update(chunk)
    return result.hexdigest()


def score(trace, cap, eligible, decision_file, saved, timing="blocking", hit_execution="lazy", prefork=False):
    key = (digest(decision_file), cap if eligible else None, timing, hit_execution, prefork)
    if key in saved:
        return saved[key]
    active = {}
    phases = defaultdict(Counter)
    minutes = {}
    create_ms, restore_ms = [], []
    start = trace.events[0]["time_ms"]
    last_minute = 0
    last_bytes = (0, 0)

    def decisions():
        # Rust records which admissions keep their snapshot.
        for row in read_jsonl(decision_file):
            if row["store_snapshot"] and row["node_id"] not in eligible:
                raise ValueError(f"{trace.name}: snapshot {row['node_id']} cannot fit the budget")
            yield row

    def on_decision(row):
        phase = trace.events[row["event_index"]]["phase"]
        for victim in row["evict"]:
            if victim in active:
                del active[victim]
                phases[phase]["snapshot_evictions"] += 1
        if row["store_snapshot"]:
            node_id = row["node_id"]
            active[node_id] = eligible[node_id]
            phases[phase]["written"] += active[node_id]

    def on_event(row):
        nonlocal last_minute, last_bytes
        minute = int((trace.events[row["event_index"]]["time_ms"] - start) // 60_000)
        for slot in range(last_minute + 1, minute + 1):
            minutes[slot] = [*last_bytes, sum(last_bytes)]
        current = row["memory_bytes_after"], row["external_bytes_after"]
        maximum = minutes.setdefault(minute, [0, 0, 0])
        maximum[:] = map(max, zip(maximum, (*current, sum(current))))
        last_minute, last_bytes = minute, current
        if row["snapshot_creations"]:
            create_ms.append(row["snapshot_create_ms"])
        if row["snapshot_restores"]:
            restore_ms.append(row["snapshot_restore_ms"])

    report = evaluate(trace, memory_budget_bytes=cap, total_cache_budget_bytes=cap,
                      decisions=decisions(), decision_sink=on_decision, event_sink=on_event,
                      snapshot_timing=timing, hit_execution=hit_execution, prefork=prefork)
    metrics = report["metrics"]
    if (max(values[2] for values in minutes.values()) != metrics["peak_combined_cache_bytes"]
            or sum(active.values()) != metrics["final_external_snapshot_bytes"]):
        raise ValueError(f"{trace.name}: occupancy checks disagree")
    output = report, phases, minutes, percentile(create_ms, .95), percentile(restore_ms, .95)
    saved[key] = output
    return output


def summarize(trace, policy, budget, native, scored, snapshots):
    report, phases, minutes, create_p95, restore_p95 = scored
    m = report["metrics"]
    skipped = sum(native[field] for field in
                  ("bypassed_oversized", "bypassed_missing_parent", "bypassed_by_policy"))
    if (native["requests"] != m["requests"] or native["hits"] != m["hits"]
            or native["evicted_entries"] != m["evictions"] + m["admission_rejections"] - skipped
            or native["peak_bytes_after_enforcement"] != m["peak_combined_cache_bytes"]
            or native["final_bytes"] != m["final_memory_bytes"] + m["final_external_snapshot_bytes"]):
        raise ValueError(f"{trace.name} {budget} MiB {policy}: Rust and independent accounting disagree")
    identity = dict(workload=trace.name, policy=policy, cache_budget_mib=budget, snapshots=snapshots)
    if native.get("snapshots_stored") is not None and native["snapshots_stored"] != m["snapshot_creations"]:
        raise ValueError(f"{trace.name} {budget} MiB {policy}: snapshot counts disagree")
    row = dict(**identity, calls=m["requests"], rollouts=m["rollouts"],
               hit_rate_pct=100*m["hit_rate"], admission_rejections=m["admission_rejections"],
               evicted_entries=m["evictions"], evictions_per_1000=1000*m["evictions"]/m["requests"],
               snapshots_created=m["snapshot_creations"], snapshots_restored=m["snapshot_restores"],
               snapshots_evicted=sum(x["snapshot_evictions"] for x in phases.values()),
               baseline_tool_ms=m["baseline_tool_time_ms"], tool_ms_saved=m["tool_time_saved_ms"],
               net_ms_saved=m["net_time_saved_ms"], modeled_speedup=m["speedup"],
               command_ms=m["executed_tool_time_ms"]-m["replay_time_ms"], prefix_ms=m["replay_time_ms"],
               create_ms=m["snapshot_create_ms"], restore_ms=m["snapshot_restore_ms"],
               catchup_wait_ms=m.get("catchup_wait_ms", 0.0), background_tool_ms=m.get("background_tool_ms", 0.0),
               create_work_ms=m.get("snapshot_create_work_ms", 0.0), fork_work_ms=m.get("fork_work_ms", 0.0),
               background_dropped_ms=m.get("background_dropped_ms", 0.0),
               snapshot_create_p95_ms=create_p95, snapshot_restore_p95_ms=restore_p95,
               peak_combined_gib=m["peak_combined_cache_bytes"]/GIB, peak_result_gib=m["peak_memory_bytes"]/GIB,
               peak_snapshot_gib=m["peak_external_snapshot_bytes"]/GIB,
               result_gib_hours=m["memory_byte_ms"]/(GIB*3_600_000),
               snapshot_gib_hours=m["external_snapshot_byte_ms"]/(GIB*3_600_000),
               snapshot_write_gib=sum(x["written"] for x in phases.values())/GIB,
               replay_wall_ms=native["replay_wall_ns"]/1e6,
               candidate_build_ms=native["candidate_build_wall_ns"]/1e6,
               eviction_remove_ms=native["apply_eviction_wall_ns"]/1e6)
    epochs = [dict(**identity, epoch=int(k), calls=s["requests"], hit_rate_pct=100*s["hit_rate"],
                   snapshot_write_gib=phases[int(k)]["written"]/GIB, modeled_speedup=s["speedup"])
              for k, s in sorted(report["by_phase"].items(), key=lambda pair: int(pair[0]))]
    occupancy = [dict(**identity, minute=i, results_gib=r/GIB,
                      snapshots_gib=s/GIB, combined_gib=c/GIB)
                 for i, (r, s, c) in sorted(minutes.items())]
    return row, epochs, occupancy


def profile_rows(args, trace, directory, budget, model_report, model_decisions):
    backends = BACKENDS if args.hardware == "cuda" else BACKENDS[:2]
    reference = digest(model_decisions) if model_decisions else None
    results, crossover = [], []
    cpu = None
    for backend in backends:
        # An uncapped GPU run anchors the ratio sweep.
        ratios = (None, *args.gpu_percent) if backend.startswith("gpu") else (None,)
        for ratio in ratios:
            cap = None if ratio is None else round(budget * MIB * ratio / 100)
            dest = directory / f"{backend}-{cap}"
            if backend == "cpu-reference" and model_report is not None:
                native, file = model_report, model_decisions
            else:
                native = run_rust(args, directory, budget, "mlp", dest, backend=backend, gpu_bytes=cap)[0]
                file = decision_path(dest, native)
            signature = digest(file)
            if reference is None:
                reference = signature
            if signature != reference:
                raise ValueError(f"{trace.name} {budget} MiB {backend} cap {cap}: MLP decisions differ")
            if native["requests"] != len(trace.events):
                raise ValueError("profile replay did not cover the selected events")
            profile = native["profile"]
            evictions = profile["evictions"]
            budget_fallbacks = profile.get("gpu_budget_fallbacks", 0)
            if profile["gpu_error"] or profile["gpu_fallbacks"] != budget_fallbacks:
                raise ValueError(f"{trace.name}: unexpected GPU fallback: {profile['gpu_error']}")
            peak = profile.get("gpu_peak_device_bytes")
            if cap is not None and (peak is None or profile.get("gpu_budget_bytes") != cap or peak > cap):
                raise ValueError("GPU cap requires a rebuild with the current --features cuda-replay")
            samples = [e["gpu"] for e in evictions if "gpu" in e]
            if backend == "cpu-compact":
                cpu = evictions
                cpu_wall_ms = native["replay_wall_ns"]/1e6
            results.append(dict(workload=trace.name, cache_budget_mib=budget, backend=backend,
                                gpu_percent=ratio, gpu_budget_bytes=cap, gpu_peak_device_bytes=peak,
                                budget_fallbacks=budget_fallbacks, eviction_decisions=len(evictions),
                                eviction_p95_us=percentile([e["total_ns"]/1000 for e in evictions], .95),
                                eviction_total_ms=sum(e["total_ns"] for e in evictions)/1e6,
                                replay_ms=native["replay_wall_ns"]/1e6,
                                **{key: sum(e[key] for e in samples) for key in
                                   ("upload_ms", "download_ms", "upload_bytes", "download_bytes", "wait_ns")}))
            if backend == "gpu-resident" and cap is None:
                groups = defaultdict(list)
                if len(cpu) != len(evictions):
                    raise ValueError("CPU and GPU eviction profiles differ in length")
                for c, g in zip(cpu, evictions):
                    if c["victim"] != g["victim"] or c["candidate_count"] != g["candidate_count"]:
                        raise ValueError("CPU and GPU eviction profiles differ")
                    n = g["candidate_count"]
                    updates = g["gpu"]["upload_bytes"] / 104
                    fractions = (0.001, 0.01, 0.1)
                    band = sum(updates/n >= edge for edge in fractions)
                    groups[(1 << (n.bit_length()-1), band)].append((c["total_ns"]/1000, g["total_ns"]/1000))
                for (n, band), pairs in sorted(groups.items()):
                    c, g = zip(*pairs)
                    crossover.append(dict(workload=trace.name, cache_budget_mib=budget, candidates=n,
                                          update_band=band, samples=len(pairs),
                                          compact_p95_us=percentile(c,.95), resident_p95_us=percentile(g,.95)))
    for row in results:
        row["speedup_vs_compact"] = cpu_wall_ms / row["replay_ms"] if row["replay_ms"] else None
    return results, crossover


def benchmark(args, workloads):
    timing = getattr(args, "snapshot_timing", "blocking")
    hit_execution = getattr(args, "hit_execution", "lazy")
    prefork = getattr(args, "prefork", False)
    data = dict(summary=[], epochs=[], timeline=[], hardware=[], crossover=[], coverage=[])
    for workload, budgets in workloads.items():
        source = args.rollouts / workload / "replay"
        trace = load_trace(source)
        if trace.name != workload:
            raise ValueError(f"{source}: manifest names {trace.name!r}, expected {workload!r}")
        full_count = len(trace.events)
        if args.limit_events is not None:
            trace = replace(trace, events=trace.events[:args.limit_events])
        if not trace.events:
            raise ValueError(f"{source}: no events selected")
        data["coverage"].append(dict(workload=trace.name, events=len(trace.events), full_events=full_count,
                                     epochs=sorted({e["phase"] for e in trace.events}),
                                     rollouts=len({e["rollout_id"] for e in trace.events}),
                                     snapshots=args.snapshots, budgets_mib=budgets,
                                     snapshot_rule=args.snapshot_rule if args.snapshots else None,
                                     snapshot_timing=timing, hit_execution=hit_execution, prefork=prefork))
        saved = {}
        for budget in budgets:
            with tempfile.TemporaryDirectory(prefix="tvcache-refresh-") as tmp:
                directory, folded = Path(tmp)/"trace", Path(tmp)/"folded"
                for path in (directory, folded):
                    path.mkdir()
                    for name in ("manifest.json", "events.jsonl"):
                        (path/name).symlink_to((source/name).resolve())
                cap = budget*MIB
                # Results-only runs fold snapshot handles out of the entry sizes.
                if args.snapshots:
                    (directory/"nodes.jsonl").symlink_to((source/"nodes.jsonl").resolve())
                    eligible = snapshot_sizes(trace, cap)
                else:
                    eligible = charge_catalog(trace, directory, cap, False)
                selected = list(args.policies)
                standard = POLICIES[:5]
                modes = ["all", *[mode for mode in selected if mode not in standard]] if all(
                    mode in selected for mode in standard) else selected
                # Fitted policies run only where a per-trace file exists (gdsf has defaults).
                modes = [m for m in modes if m not in FITTED or m == "gdsf" or fitted_file(args, workload, m)]
                model_report = model_decisions = None
                for mode in modes:
                    dest = directory/mode
                    profiling = mode == "mlp" and args.hardware != "off" and not args.snapshots
                    for native in run_rust(args, directory, budget, mode, dest,
                                           backend="cpu-reference" if profiling else None,
                                           rule=snapshot_rule(args, mode), workload=workload):
                        policy = ({"original-ttl-and-watermark": "original"}.get(native["policy"], native["policy"])
                                  if mode == "all" else mode)
                        file = decision_path(dest, native)
                        scored = score(trace, cap, eligible, file, saved, timing, hit_execution, prefork)
                        row, epochs, occupancy = summarize(trace, policy, budget, native, scored, args.snapshots)
                        data["summary"].append(row)
                        data["epochs"].extend(epochs)
                        data["timeline"].extend(occupancy)
                        if profiling:
                            model_report, model_decisions = native, file
                if args.hardware != "off":
                    # The compact and GPU backends are result-only engines: profile
                    # them on the folded catalog, which keeps every snapshot (rule all).
                    if args.snapshots:
                        charge_catalog(trace, folded, cap, True)
                    profile, bins = profile_rows(args, trace, folded if args.snapshots else directory,
                                                 budget, model_report, model_decisions)
                    data["hardware"].extend(profile)
                    data["crossover"].extend(bins)
            print(f"{workload} · {budget} MiB · {len(trace.events):,} accesses checked", flush=True)
    return data
