use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
};
use tvcache::{
    candidates::CandidateDump,
    policy::{
        admission::{parse_gate, AdmissionDump, Admitted, Gate},
        classic::ClassicPolicy,
        fifo::FifoPolicy,
        gdsf::{GdsfParams, GdsfPolicy},
        linear::{LinearPolicy, LinearWeights},
        mlp::MlpPolicy,
        snapshot::SnapshotRule,
        synthetic::*,
        CachePolicy,
    },
    replay::{replay_bytes, replay_mlp_rule, replay_snapshots, ReplayBackend, ReplayReport},
};

const USAGE: &str = "Usage: cargo run --bin replay -- DATASET_DIR original|fifo|both|linear|lru|lfu|mlp|gdsf|all CAPACITY (N MiB or NKiB) [LINEAR_WEIGHTS_JSON|MLP_MODEL_JSON|GDSF_PARAMS_JSON] [--snapshot-rule=off|all|paper|policy] [--decisions=DIR] [--backend=cpu-reference|cpu-compact|gpu-upload|gpu-resident] [--gpu-budget-bytes=N] [--profile] [--limit-events=N] [--dump-candidates=FILE [--dump-per-eviction=K] [--dump-seed=N] [--dump-affected]] [--admission=second|learned:FILE|record:FILE]";

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut decisions_dir = None;
    let mut dump_path = None;
    let mut per_eviction = 32usize;
    let mut dump_seed = 0u64;
    let mut dump_affected = false;
    let mut backend = "cpu-reference".to_owned();
    let mut profile = false;
    let mut gpu_budget = None;
    let mut limit_events: Option<usize> = None;
    let mut admission: Option<String> = None;
    let mut rule = SnapshotRule::Off;
    let mut args = Vec::new();
    for arg in std::env::args().skip(1) {
        if let Some(dir) = arg.strip_prefix("--decisions=") {
            decisions_dir = Some(PathBuf::from(dir));
        } else if let Some(file) = arg.strip_prefix("--dump-candidates=") {
            dump_path = Some(PathBuf::from(file));
        } else if let Some(k) = arg.strip_prefix("--dump-per-eviction=") {
            per_eviction = k.parse()?;
        } else if let Some(n) = arg.strip_prefix("--dump-seed=") {
            dump_seed = n.parse()?;
        } else if let Some(value) = arg.strip_prefix("--backend=") {
            backend = value.to_owned();
        } else if let Some(value) = arg.strip_prefix("--gpu-budget-bytes=") {
            gpu_budget = Some(value.parse()?);
        } else if let Some(value) = arg.strip_prefix("--limit-events=") {
            limit_events = Some(value.parse()?);
        } else if arg == "--profile" {
            profile = true;
        } else if arg == "--dump-affected" {
            dump_affected = true;
        } else if let Some(value) = arg.strip_prefix("--snapshot-rule=") {
            rule = SnapshotRule::parse(value)?;
        } else if let Some(spec) = arg.strip_prefix("--admission=") {
            admission = Some(spec.to_string());
        } else {
            args.push(arg);
        }
    }
    if !(args.len() == 3 || args.len() == 4)
        || !matches!(
            args[1].as_str(),
            "original" | "fifo" | "both" | "linear" | "lru" | "lfu" | "mlp" | "gdsf" | "all"
        )
        || (args.len() == 4 && !matches!(args[1].as_str(), "linear" | "mlp" | "gdsf" | "all"))
        || (args[1] == "mlp" && args.len() != 4)
    {
        return Err(USAGE.into());
    }
    let mode = args[1].as_str();
    if rule != SnapshotRule::Off {
        if dump_path.is_some() || (backend != "cpu-reference" && mode != "mlp") {
            return Err("--snapshot-rule: no candidate dumps; non-reference backends need mlp".into());
        }
        if rule == SnapshotRule::Policy && matches!(mode, "original" | "both" | "all") {
            return Err("--snapshot-rule=policy needs a policy; original has none".into());
        }
    }
    if dump_path.is_some() && matches!(mode, "original" | "both" | "all") {
        return Err("--dump-candidates needs exactly one non-original policy".into());
    }
    let backend = match backend.as_str() {
        "cpu-reference" => ReplayBackend::CpuReference,
        "cpu-compact" => ReplayBackend::CpuCompact,
        "gpu-upload" => ReplayBackend::GpuUpload,
        "gpu-resident" => ReplayBackend::GpuResident,
        _ => return Err(format!("unknown replay backend: {backend}").into()),
    };
    if (profile || backend != ReplayBackend::CpuReference) && (mode != "mlp" || dump_path.is_some()) {
        return Err("--backend and --profile require MLP replay without candidate dumps".into());
    }
    if gpu_budget.is_some() && !matches!(backend, ReplayBackend::GpuUpload | ReplayBackend::GpuResident) {
        return Err("--gpu-budget-bytes requires a GPU replay backend".into());
    }
    if admission.is_some() && (profile || backend != ReplayBackend::CpuReference) {
        return Err("--admission runs on the cpu-reference backend without --profile".into());
    }
    if admission.is_some() && mode == "original" {
        return Err("--admission needs a policy to wrap; original has none".into());
    }
    if admission.as_deref().is_some_and(|s| s.starts_with("record:")) && matches!(mode, "both" | "all") {
        return Err("--admission=record writes one dump; run a single policy".into());
    }
    let dir = PathBuf::from(&args[0]);
    let capacity = parse_capacity(&args[2])?;
    let weights: LinearWeights = match args.get(3) {
        Some(path) if !matches!(mode, "mlp" | "gdsf") => serde_json::from_reader(File::open(path)?)?,
        _ => LinearWeights::default(),
    };
    let linear = LinearPolicy::new(weights)?;
    let manifest: serde_json::Value =
        serde_json::from_reader(File::open(dir.join("manifest.json"))?)?;
    if manifest["format"] != "tvcache-synthetic-v1" {
        return Err("unsupported trace format".into());
    }
    let catalog = TraceCatalog::read(BufReader::new(File::open(dir.join("nodes.jsonl"))?))?;
    let mut events: Vec<AccessRecord> =
        read_jsonl(BufReader::new(File::open(dir.join("events.jsonl"))?))?;
    if let Some(limit) = limit_events {
        events.truncate(limit);
    }
    let mut dumps: Vec<AdmissionDump> = Vec::new();
    let mut gated = |policy: Box<dyn CachePolicy>| -> Result<Box<dyn CachePolicy>, Box<dyn std::error::Error>> {
        let Some(spec) = admission.as_deref() else { return Ok(policy) };
        let header = serde_json::json!({
            "trace": dir.file_name().map(|n| n.to_string_lossy().into_owned()),
            "trace_dir": dir,
            "capacity_bytes": capacity,
            "behavior_policy": policy.name(),
        });
        let gate = parse_gate(spec, header)?;
        if let Gate::Record(dump) = &gate {
            dumps.push(dump.clone());
        }
        Ok(Box::new(Admitted::new(policy, gate)))
    };
    if let Some(path) = dump_path {
        let policy: Box<dyn CachePolicy> = match mode {
            "fifo" => Box::new(FifoPolicy::default()),
            "linear" => Box::new(linear),
            "lru" => Box::new(ClassicPolicy::lru()),
            "lfu" => Box::new(ClassicPolicy::lfu()),
            "mlp" => Box::new(MlpPolicy::from_json(BufReader::new(File::open(&args[3])?))?),
            _ => unreachable!(),
        };
        let policy = gated(policy)?;
        let header = serde_json::json!({
            "trace": dir.file_name().map(|n| n.to_string_lossy().into_owned()),
            "trace_dir": dir,
            "capacity_mib": capacity_mib_json(capacity),
            "behavior_policy": policy.name(),
        });
        let out = BufWriter::new(File::create(&path)?);
        let mut dump =
            CandidateDump::new(out, per_eviction, dump_seed, header)?.with_affected(dump_affected);
        let report = replay_bytes(&catalog, &events, capacity, Some(policy), Some(&mut dump)).await?;
        dump.into_inner().flush()?;
        for dump in &dumps {
            dump.finish()?;
        }
        write_decisions(decisions_dir.as_deref(), std::slice::from_ref(&report))?;
        serde_json::to_writer_pretty(io::stdout().lock(), &[report])?;
        println!();
        return Ok(());
    }
    let mut reports = Vec::new();
    let run = |policy: Option<Box<dyn CachePolicy>>| {
        let (catalog, events) = (&catalog, &events);
        async move {
            if rule == SnapshotRule::Off {
                replay_bytes(catalog, events, capacity, policy, None).await
            } else {
                replay_snapshots(catalog, events, capacity, policy, rule).await
            }
        }
    };
    if matches!(mode, "original" | "both" | "all") {
        reports.push(run(None).await?);
    }
    if matches!(mode, "fifo" | "both" | "all") {
        reports.push(run(Some(gated(Box::<FifoPolicy>::default())?)).await?);
    }
    if matches!(mode, "linear" | "all") {
        reports.push(run(Some(gated(Box::new(linear))?)).await?);
    }
    if matches!(mode, "lru" | "all") {
        reports.push(run(Some(gated(Box::new(ClassicPolicy::lru()))?)).await?);
    }
    if matches!(mode, "lfu" | "all") {
        reports.push(run(Some(gated(Box::new(ClassicPolicy::lfu()))?)).await?);
    }
    if mode == "gdsf" {
        let params: GdsfParams = match args.get(3) {
            Some(path) => serde_json::from_reader(File::open(path)?)?,
            None => GdsfParams::default(),
        };
        reports.push(run(Some(gated(Box::new(GdsfPolicy::new(params)))?)).await?);
    }
    if mode == "mlp" {
        let mlp = MlpPolicy::from_json(BufReader::new(File::open(&args[3])?))?;
        if admission.is_some() {
            reports.push(run(Some(gated(Box::new(mlp))?)).await?);
        } else {
            reports.push(replay_mlp_rule(&catalog, &events, capacity, mlp, backend,
                                         profile, gpu_budget, rule).await?);
        }
    }
    for dump in &dumps {
        dump.finish()?;
    }
    write_decisions(decisions_dir.as_deref(), &reports)?;
    serde_json::to_writer_pretty(io::stdout().lock(), &reports)?;
    println!();
    Ok(())
}

fn write_decisions(dir: Option<&Path>, reports: &[ReplayReport]) -> io::Result<()> {
    let Some(out) = dir else { return Ok(()) };
    std::fs::create_dir_all(out)?;
    for report in reports {
        let mut file = BufWriter::new(File::create(
            out.join(format!("{}.decisions.jsonl", report.policy)),
        )?);
        for decision in &report.decisions {
            serde_json::to_writer(&mut file, decision)?;
            file.write_all(b"\n")?;
        }
        file.flush()?;
    }
    Ok(())
}

/// `N` is MiB, `NKiB` is KiB; anything else is an error.
fn parse_capacity(text: &str) -> Result<u64, String> {
    let (digits, unit) = match text.strip_suffix("KiB") {
        Some(digits) => (digits, 1024),
        None => (text, 1024 * 1024),
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("bad capacity {text:?}: expected N (MiB) or NKiB"));
    }
    let n: u64 = digits.parse().map_err(|_| format!("capacity {text:?} too large"))?;
    n.checked_mul(unit).ok_or_else(|| format!("capacity {text:?} too large"))
}

/// Header value: an integer for whole MiB (as before), else fractional MiB.
fn capacity_mib_json(bytes: u64) -> serde_json::Value {
    const MIB: u64 = 1024 * 1024;
    if bytes.is_multiple_of(MIB) {
        (bytes / MIB).into()
    } else {
        (bytes as f64 / MIB as f64).into()
    }
}

#[cfg(test)]
mod tests {
    use super::parse_capacity;

    #[test]
    fn capacity_accepts_mib_and_kib_only() {
        assert_eq!(parse_capacity("3").unwrap(), 3 * 1024 * 1024);
        assert_eq!(parse_capacity("512KiB").unwrap(), 512 * 1024);
        assert_eq!(parse_capacity("0").unwrap(), 0);
        for bad in ["12kb", "KiB", "-1", "1.5", ""] {
            assert!(parse_capacity(bad).is_err(), "{bad} should be rejected");
        }
    }
}
