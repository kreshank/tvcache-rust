//! Admission gates in front of any eviction policy. `Admitted` forwards every
//! callback to the wrapped policy and can bypass an entry at `admission`.
use super::{
    features::{self, FeatureSet},
    mlp::{MlpModel, Output},
    *,
};
use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Write},
    path::Path,
    sync::{Arc, Mutex},
};

pub const FORMAT: &str = "tvcache-admission-v1";
pub const DUMP_FORMAT: &str = "tvcache-admissions-v1";

/// A `tvcache-mlp-v1` reuse classifier plus the threshold tuned for one budget.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdmissionModel {
    pub format: String,
    pub threshold: f64,
    /// Events: the model predicts "requested again within `horizon` events".
    pub horizon: u64,
    pub model: MlpModel,
}

impl AdmissionModel {
    pub fn validate(&self) -> Result<(), String> {
        if self.format != FORMAT {
            return Err(format!("expected format {FORMAT}"));
        }
        if !(0.0..=1.0).contains(&self.threshold) {
            return Err("threshold must be in [0, 1]".into());
        }
        if self.model.features != FeatureSet::Rich {
            return Err("admission model needs rich features".into());
        }
        if self.model.output != Output::Score {
            return Err("admission model output must be score (a logit)".into());
        }
        self.model.validate()
    }

    pub fn from_json(reader: impl io::Read) -> Result<Self, String> {
        let model: Self = serde_json::from_reader(reader).map_err(|e| e.to_string())?;
        model.validate()?;
        Ok(model)
    }

    pub fn probability(&self, x: &[f64]) -> f64 {
        1.0 / (1.0 + (-self.model.forward(x)).exp())
    }
}

struct DumpState {
    out: BufWriter<File>,
    error: Option<io::Error>,
}

/// One JSONL row per admission decision. Shared, so the caller can flush and
/// see write errors after the replay has consumed the policy.
#[derive(Clone)]
pub struct AdmissionDump(Arc<Mutex<DumpState>>);

impl AdmissionDump {
    pub fn create(path: &Path, mut header: serde_json::Value) -> io::Result<Self> {
        let mut out = BufWriter::new(File::create(path)?);
        header["format"] = DUMP_FORMAT.into();
        header["feature_names"] = features::RICH_NAMES.to_vec().into();
        serde_json::to_writer(&mut out, &header)?;
        out.write_all(b"\n")?;
        Ok(Self(Arc::new(Mutex::new(DumpState { out, error: None }))))
    }

    fn write(&self, entry: &EntryMeta, context: &CacheContext, x: &[f64]) {
        let mut state = self.0.lock().unwrap();
        if state.error.is_some() {
            return;
        }
        let mut line = serde_json::json!({
            "event_index": context.access.event_index,
            "task_id": entry.id.task_id,
            "node_id": entry.id.node_id,
            "entry_bytes": entry.cache_entry_bytes,
            "used_bytes": context.used.resident_bytes,
            "capacity_bytes": context.capacity.resident_bytes,
        })
        .to_string();
        line.pop();
        if let Err(e) = writeln!(state.out, "{line},\"x\":[{}]}}", features::f32_list(x)) {
            state.error = Some(e);
        }
    }

    /// Flush, and return the first write error if any row failed.
    pub fn finish(&self) -> io::Result<()> {
        let mut state = self.0.lock().unwrap();
        if let Some(e) = state.error.take() {
            return Err(e);
        }
        state.out.flush()
    }
}

pub enum Gate {
    /// Admit only entries requested before (history survives eviction).
    Second,
    Learned(AdmissionModel),
    /// Always admit; write a training row per decision.
    Record(AdmissionDump),
}

impl Gate {
    fn label(&self) -> &'static str {
        match self {
            Gate::Second => "second",
            Gate::Learned(_) => "learned",
            Gate::Record(_) => "record",
        }
    }
}

/// `second`, `learned:FILE` or `record:FILE`; `header` describes the run for a dump.
pub fn parse_gate(spec: &str, header: serde_json::Value) -> Result<Gate, String> {
    match spec.split_once(':') {
        None if spec == "second" => Ok(Gate::Second),
        Some(("learned", path)) => {
            let file = File::open(path).map_err(|e| format!("{path}: {e}"))?;
            AdmissionModel::from_json(BufReader::new(file))
                .map(Gate::Learned)
                .map_err(|e| format!("{path}: {e}"))
        }
        Some(("record", path)) => AdmissionDump::create(Path::new(path), header)
            .map(Gate::Record)
            .map_err(|e| format!("{path}: {e}")),
        _ => Err(format!(
            "expected second, learned:FILE or record:FILE, got {spec}"
        )),
    }
}

pub struct Admitted {
    inner: Box<dyn CachePolicy>,
    gate: Gate,
    name: String,
    /// The latest `on_access`, which the contract places in the same event.
    last: Option<(EntryId, AccessFeatures)>,
}

impl Admitted {
    pub fn new(inner: Box<dyn CachePolicy>, gate: Gate) -> Self {
        let name = format!("{}+{}", inner.name(), gate.label());
        Self {
            inner,
            gate,
            name,
            last: None,
        }
    }
}

/// Rich features of the incoming entry, scored as a one-entry candidate.
fn incoming(
    entry: &EntryMeta,
    charge: MemoryCharge,
    seen: &AccessFeatures,
    context: &CacheContext,
) -> Vec<f64> {
    let affected = [entry.id.clone()];
    features::rich(
        &EvictionCandidate {
            root: entry,
            affected: &affected,
            reclaimable: charge,
            features: seen,
        },
        context,
    )
}

impl CachePolicy for Admitted {
    fn name(&self) -> &str {
        &self.name
    }

    fn parameters(&self) -> Option<serde_json::Value> {
        let gate = match &self.gate {
            Gate::Learned(m) => serde_json::json!({
                "gate": "learned", "threshold": m.threshold, "horizon": m.horizon,
                "metadata": m.model.metadata,
            }),
            other => serde_json::json!({ "gate": other.label() }),
        };
        Some(serde_json::json!({ "inner": self.inner.parameters(), "admission": gate }))
    }

    fn on_access(
        &mut self,
        entry: &EntryMeta,
        seen: &AccessFeatures,
        outcome: AccessOutcome,
        context: &AccessContext,
    ) {
        self.last = Some((entry.id.clone(), seen.clone()));
        self.inner.on_access(entry, seen, outcome, context);
    }

    fn admission(
        &mut self,
        entry: &EntryMeta,
        charge: MemoryCharge,
        context: &CacheContext,
    ) -> AdmissionDecision {
        if self.inner.admission(entry, charge, context) == AdmissionDecision::Bypass {
            return AdmissionDecision::Bypass;
        }
        let seen = match &self.last {
            Some((id, seen)) if *id == entry.id => seen.clone(),
            _ => AccessFeatures::default(),
        };
        let admit = match &self.gate {
            Gate::Second => seen.access_count_before >= 1,
            Gate::Learned(model) => {
                model.probability(&incoming(entry, charge, &seen, context)) >= model.threshold
            }
            Gate::Record(dump) => {
                dump.write(entry, context, &incoming(entry, charge, &seen, context));
                true
            }
        };
        if admit {
            AdmissionDecision::Admit
        } else {
            AdmissionDecision::Bypass
        }
    }

    fn store_snapshot(&mut self, entry: &EntryMeta, context: &CacheContext) -> bool {
        self.inner.store_snapshot(entry, context)
    }

    fn on_snapshot_attached(&mut self, entry: &EntryMeta, context: &CacheContext) {
        self.inner.on_snapshot_attached(entry, context)
    }

    fn choose_victim(
        &mut self,
        incoming: Option<&EntryMeta>,
        candidates: &[EvictionCandidate<'_>],
        context: &CacheContext,
    ) -> Option<usize> {
        self.inner.choose_victim(incoming, candidates, context)
    }

    fn on_insert(&mut self, entry: &EntryMeta, context: &CacheContext) {
        self.inner.on_insert(entry, context);
    }

    fn on_remove(&mut self, id: &EntryId, reason: RemovalReason, context: &CacheContext) {
        self.inner.on_remove(id, reason, context);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{
        classic::ClassicPolicy,
        mlp::{Activation, Layer},
    };
    use std::sync::{Arc, Mutex};

    fn meta(node: &str, bytes: u64) -> EntryMeta {
        EntryMeta {
            id: EntryId {
                task_id: "t".into(),
                node_id: node.into(),
            },
            parent: None,
            path: vec![node.into()],
            depth: 1,
            mutates_state: false,
            tool: "sql".into(),
            cache_entry_bytes: bytes,
            value_bytes: bytes,
            runtime_ms: Some(2.0),
            tool_cost_usd: Some(0.0),
            snapshot: None,
        }
    }

    fn ctx(capacity: u64) -> CacheContext {
        CacheContext {
            access: AccessContext {
                event_index: 7,
                time_ms: 1.0,
            },
            used: MemoryCharge::default(),
            capacity: MemoryCharge {
                resident_bytes: capacity,
                external_snapshot_bytes: u64::MAX,
            },
        }
    }

    fn charge(bytes: u64) -> MemoryCharge {
        MemoryCharge {
            resident_bytes: bytes,
            external_snapshot_bytes: 0,
        }
    }

    fn seen(count: u64) -> AccessFeatures {
        AccessFeatures {
            access_count_before: count,
            ..Default::default()
        }
    }

    pub(crate) fn constant_model(bias: f64, threshold: f64) -> AdmissionModel {
        AdmissionModel {
            format: FORMAT.into(),
            threshold,
            horizon: 1000,
            model: MlpModel {
                format: crate::policy::mlp::FORMAT.into(),
                name: "const".into(),
                features: FeatureSet::Rich,
                feature_names: features::RICH_NAMES.iter().map(|s| s.to_string()).collect(),
                input_mean: vec![0.0; features::RICH_NAMES.len()],
                input_std: vec![1.0; features::RICH_NAMES.len()],
                layers: vec![Layer {
                    weight: vec![vec![0.0; features::RICH_NAMES.len()]],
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

    #[derive(Default)]
    struct Recorder(Arc<Mutex<Vec<&'static str>>>);

    impl CachePolicy for Recorder {
        fn name(&self) -> &str {
            "recorder"
        }
        fn on_access(
            &mut self,
            _: &EntryMeta,
            _: &AccessFeatures,
            _: AccessOutcome,
            _: &AccessContext,
        ) {
            self.0.lock().unwrap().push("access");
        }
        fn admission(
            &mut self,
            _: &EntryMeta,
            c: MemoryCharge,
            x: &CacheContext,
        ) -> AdmissionDecision {
            self.0.lock().unwrap().push("admission");
            admit_if_fits(c, x)
        }
        fn choose_victim(
            &mut self,
            _: Option<&EntryMeta>,
            _: &[EvictionCandidate<'_>],
            _: &CacheContext,
        ) -> Option<usize> {
            self.0.lock().unwrap().push("victim");
            Some(0)
        }
        fn on_insert(&mut self, _: &EntryMeta, _: &CacheContext) {
            self.0.lock().unwrap().push("insert");
        }
        fn on_remove(&mut self, _: &EntryId, _: RemovalReason, _: &CacheContext) {
            self.0.lock().unwrap().push("remove");
        }
    }

    #[test]
    fn forwards_every_callback_and_names_both_parts() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut p = Admitted::new(Box::new(Recorder(log.clone())), Gate::Second);
        assert_eq!(p.name(), "recorder+second");
        let e = meta("a", 10);
        p.on_access(&e, &seen(1), AccessOutcome::Miss, &ctx(100).access);
        assert_eq!(
            p.admission(&e, charge(10), &ctx(100)),
            AdmissionDecision::Admit
        );
        p.on_insert(&e, &ctx(100));
        let affected = [e.id.clone()];
        let f = seen(1);
        let c = [EvictionCandidate {
            root: &e,
            affected: &affected,
            reclaimable: charge(10),
            features: &f,
        }];
        assert_eq!(p.choose_victim(Some(&e), &c, &ctx(100)), Some(0));
        p.on_remove(&e.id, RemovalReason::Capacity, &ctx(100));
        assert_eq!(
            *log.lock().unwrap(),
            ["access", "admission", "insert", "victim", "remove"]
        );
    }

    #[test]
    fn second_bypasses_first_request_and_admits_repeat() {
        let mut p = Admitted::new(Box::new(ClassicPolicy::lru()), Gate::Second);
        let e = meta("a", 10);
        p.on_access(&e, &seen(0), AccessOutcome::Miss, &ctx(100).access);
        assert_eq!(
            p.admission(&e, charge(10), &ctx(100)),
            AdmissionDecision::Bypass
        );
        p.on_access(&e, &seen(1), AccessOutcome::Miss, &ctx(100).access);
        assert_eq!(
            p.admission(&e, charge(10), &ctx(100)),
            AdmissionDecision::Admit
        );
    }

    #[test]
    fn admission_without_matching_access_counts_as_unseen() {
        let mut p = Admitted::new(Box::new(ClassicPolicy::lru()), Gate::Second);
        p.on_access(
            &meta("a", 10),
            &seen(5),
            AccessOutcome::Miss,
            &ctx(100).access,
        );
        assert_eq!(
            p.admission(&meta("b", 10), charge(10), &ctx(100)),
            AdmissionDecision::Bypass
        );
    }

    #[test]
    fn inner_bypass_wins_over_gate() {
        let mut p = Admitted::new(
            Box::new(ClassicPolicy::lru()),
            Gate::Learned(constant_model(50.0, 0.1)),
        );
        let e = meta("a", 500);
        p.on_access(&e, &seen(3), AccessOutcome::Miss, &ctx(100).access);
        assert_eq!(
            p.admission(&e, charge(500), &ctx(100)),
            AdmissionDecision::Bypass
        );
    }

    #[test]
    fn learned_admits_exactly_at_threshold() {
        let e = meta("a", 10);
        for (threshold, expected) in [
            (0.5, AdmissionDecision::Admit),
            (0.6, AdmissionDecision::Bypass),
        ] {
            let mut p = Admitted::new(
                Box::new(ClassicPolicy::lru()),
                Gate::Learned(constant_model(0.0, threshold)),
            );
            p.on_access(&e, &seen(0), AccessOutcome::Miss, &ctx(100).access);
            assert_eq!(p.admission(&e, charge(10), &ctx(100)), expected);
        }
    }

    #[test]
    fn rejects_wrong_format_features_output_or_threshold() {
        assert!(constant_model(0.0, 0.5).validate().is_ok());
        let mut m = constant_model(0.0, 0.5);
        m.format = "tvcache-mlp-v1".into();
        assert!(m.validate().is_err());
        let mut m = constant_model(0.0, 0.5);
        m.model.output = Output::ProbBenefitPerByte;
        assert!(m.validate().is_err());
        let mut m = constant_model(0.0, 0.5);
        m.model.features = FeatureSet::Basic;
        assert!(m.validate().is_err());
        assert!(constant_model(0.0, 1.5).validate().is_err());
    }

    #[test]
    fn parse_gate_rejects_unknown_specs_and_missing_files() {
        assert!(matches!(
            parse_gate("second", serde_json::json!({})),
            Ok(Gate::Second)
        ));
        for bad in [
            "first",
            "learned",
            "learned:/no/such/file.json",
            "record:/no/such/dir/x.jsonl",
        ] {
            assert!(parse_gate(bad, serde_json::json!({})).is_err(), "{bad}");
        }
    }
}
