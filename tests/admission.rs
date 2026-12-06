use std::{
    fs::File,
    io::{BufRead, BufReader},
    path::Path,
    process::Command,
};
use tvcache::{
    policy::{
        admission::*,
        classic::ClassicPolicy,
        features::{FeatureSet, RICH_NAMES},
        mlp::{Activation, Layer, MlpModel, Output},
        synthetic::*,
        CachePolicy,
    },
    replay::{check_decisions, replay_bytes},
};

fn trace(name: &str) -> (TraceCatalog, Vec<AccessRecord>) {
    let dir = Path::new("data/synthetic").join(name);
    let catalog =
        TraceCatalog::read(BufReader::new(File::open(dir.join("nodes.jsonl")).unwrap())).unwrap();
    let events = read_jsonl(BufReader::new(
        File::open(dir.join("events.jsonl")).unwrap(),
    ))
    .unwrap();
    (catalog, events)
}

fn constant(bias: f64, threshold: f64) -> AdmissionModel {
    let n = RICH_NAMES.len();
    AdmissionModel {
        format: FORMAT.into(),
        threshold,
        horizon: 1000,
        model: MlpModel {
            format: tvcache::policy::mlp::FORMAT.into(),
            name: "const".into(),
            features: FeatureSet::Rich,
            feature_names: RICH_NAMES.iter().map(|s| s.to_string()).collect(),
            input_mean: vec![0.0; n],
            input_std: vec![1.0; n],
            layers: vec![Layer {
                weight: vec![vec![0.0; n]],
                bias: vec![bias],
                activation: Activation::None,
            }],
            output: Output::Score,
            protect_incoming: false,
            max_candidates: None,
            metadata: serde_json::Value::Null,
        },
    }
}

fn gated(gate: Gate) -> Option<Box<dyn CachePolicy>> {
    Some(Box::new(Admitted::new(
        Box::new(ClassicPolicy::lru()),
        gate,
    )))
}

#[tokio::test]
async fn always_admitting_gate_matches_plain_policy() {
    let (catalog, events) = trace("balanced");
    let plain = replay_bytes(
        &catalog,
        &events,
        1 << 20,
        Some(Box::new(ClassicPolicy::lru())),
        None,
    )
    .await
    .unwrap();
    let wrapped = replay_bytes(
        &catalog,
        &events,
        1 << 20,
        gated(Gate::Learned(constant(50.0, 0.5))),
        None,
    )
    .await
    .unwrap();
    assert_eq!(
        serde_json::to_string(&plain.decisions).unwrap(),
        serde_json::to_string(&wrapped.decisions).unwrap()
    );
    assert_eq!(wrapped.policy, "lru+learned");
}

#[tokio::test]
async fn second_gate_bypasses_and_passes_checks() {
    for name in ["balanced", "popularity_shift"] {
        let (catalog, events) = trace(name);
        let r = replay_bytes(&catalog, &events, 1 << 20, gated(Gate::Second), None)
            .await
            .unwrap();
        check_decisions(&r, &catalog, &events).unwrap();
        assert!(r.bypassed_by_policy > 0, "{name}");
    }
}

#[tokio::test]
async fn record_dump_writes_one_row_per_admission_call() {
    let (catalog, events) = trace("balanced");
    let dir = tempdir();
    let path = dir.join("rows.jsonl");
    let dump = AdmissionDump::create(&path, serde_json::json!({"trace": "balanced"})).unwrap();
    let r = replay_bytes(
        &catalog,
        &events,
        1 << 20,
        gated(Gate::Record(dump.clone())),
        None,
    )
    .await
    .unwrap();
    dump.finish().unwrap();
    let lines: Vec<String> = BufReader::new(File::open(&path).unwrap())
        .lines()
        .map(Result::unwrap)
        .collect();
    let header: serde_json::Value = serde_json::from_str(&lines[0]).unwrap();
    assert_eq!(header["format"], DUMP_FORMAT);
    assert_eq!(
        header["feature_names"].as_array().unwrap().len(),
        RICH_NAMES.len()
    );
    let calls = r.misses - r.bypassed_oversized - r.bypassed_missing_parent;
    assert_eq!(lines.len() as u64 - 1, calls);
    let row: serde_json::Value = serde_json::from_str(&lines[1]).unwrap();
    assert_eq!(row["x"].as_array().unwrap().len(), RICH_NAMES.len());
}

#[test]
fn cli_rejects_bad_admission_runs_before_replaying() {
    let bin = env!("CARGO_BIN_EXE_replay");
    for args in [
        vec![
            "data/synthetic/balanced",
            "original",
            "1",
            "--admission=second",
        ],
        vec![
            "data/synthetic/balanced",
            "all",
            "1",
            "--admission=record:/tmp/never.jsonl",
        ],
        vec![
            "data/synthetic/balanced",
            "lru",
            "1",
            "--admission=record:/no/such/dir/x.jsonl",
        ],
        vec![
            "data/synthetic/balanced",
            "lru",
            "1",
            "--admission=sometimes",
        ],
        vec![
            "data/synthetic/balanced",
            "mlp",
            "1",
            "results/learned-1g-val/models/small-belady.json",
            "--backend=cpu-compact",
            "--admission=second",
        ],
    ] {
        let out = Command::new(bin).args(&args).output().unwrap();
        assert!(!out.status.success(), "{args:?} should fail");
    }
}

fn tempdir() -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("tvcache-admission-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}
