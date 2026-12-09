//! Result-only replay using the actual server graph and original enforcer.
mod compact;
#[cfg(feature = "cuda-replay")]
mod cuda;

use compact::CompactCandidates;
use crate::{
    eviction::{ttl_and_watermark, EvictionPolicyConfig, EvictionPolicyName},
    policy::{snapshot::SnapshotRule, synthetic::*, *},
    tvcache::TVCache,
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    sync::Arc,
    time::Instant,
};
use tokio::sync::Mutex;

/// One decision per event, in tvcache_eval's `Decision` format so
/// `python3 -m tvcache_eval score` can check and rescore a run.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct DecisionRecord {
    pub event_index: u64,
    pub node_id: String,
    pub hit: bool,
    pub admit: bool,
    pub evict: Vec<String>,
    pub store_snapshot: bool,
}

#[derive(Debug, Serialize)]
pub struct ReplayReport {
    pub policy: String,
    pub policy_parameters: Option<serde_json::Value>,
    pub mode: &'static str,
    pub capacity_bytes: u64,
    pub requests: u64,
    pub hits: u64,
    pub misses: u64,
    pub hit_rate: f64,
    pub gross_tool_ms_saved: f64,
    pub gross_tool_cost_usd_saved: Option<f64>,
    pub evicted_entries: u64,
    /// `off` is result-only; otherwise snapshots share the budget with results.
    pub snapshot_rule: &'static str,
    pub snapshots_stored: u64,
    pub bypassed_oversized: u64,
    pub bypassed_missing_parent: u64,
    pub bypassed_by_policy: u64,
    pub peak_bytes_before_enforcement: u64,
    pub peak_bytes_after_enforcement: u64,
    pub final_bytes: u64,
    /// Time inside policy callbacks only; engine candidate building is excluded.
    pub policy_calls: u64,
    pub policy_ns: u64,
    pub replay_wall_ns: u64,
    pub candidate_build_wall_ns: u64,
    pub candidates_scored: u64,
    pub apply_eviction_wall_ns: u64,
    /// Includes candidate selection and removal in the original enforcer.
    pub original_enforcer_wall_ns: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile: Option<ReplayProfile>,
    #[serde(skip)]
    pub decisions: Vec<DecisionRecord>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReplayBackend {
    CpuReference,
    CpuCompact,
    GpuUpload,
    GpuResident,
}

impl ReplayBackend {
    pub fn name(self) -> &'static str {
        match self {
            Self::CpuReference => "cpu-reference",
            Self::CpuCompact => "cpu-compact",
            Self::GpuUpload => "gpu-upload",
            Self::GpuResident => "gpu-resident",
        }
    }

    fn is_gpu(self) -> bool {
        matches!(self, Self::GpuUpload | Self::GpuResident)
    }
}

#[derive(Debug, Serialize)]
pub struct ReplayProfile {
    pub backend: &'static str,
    pub setup_wall_ns: u64,
    pub admission_wall_ns: u64,
    pub metadata_wall_ns: u64,
    pub metadata_rows_refreshed: u64,
    pub gpu_fallbacks: u64,
    pub gpu_budget_fallbacks: u64,
    pub gpu_budget_bytes: Option<u64>,
    pub gpu_peak_device_bytes: u64,
    pub gpu_error: Option<String>,
    pub evictions: Vec<EvictionTiming>,
}

#[derive(Debug, Serialize)]
pub struct EvictionTiming {
    pub victim: EntryId,
    pub candidate_count: usize,
    pub candidates_scored: usize,
    pub preparation_ns: u64,
    pub selection_ns: u64,
    pub removal_ns: u64,
    pub total_ns: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu: Option<GpuTiming>,
}

#[repr(C)]
#[derive(Debug, Default, Serialize)]
pub struct GpuTiming {
    pub upload_bytes: u64,
    pub download_bytes: u64,
    pub pack_ns: u64,
    pub wait_ns: u64,
    pub upload_ms: f64,
    pub kernel_ms: f64,
    pub download_ms: f64,
}

fn elapsed(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn timed<T>(report: &mut ReplayReport, call: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = call();
    report.policy_ns += start.elapsed().as_nanos() as u64;
    report.policy_calls += 1;
    result
}

/// Independent check of a run: rebuild residency from the decision log alone and
/// confirm every hit and victim was resident and the budget held after each event.
pub fn check_decisions(
    report: &ReplayReport,
    catalog: &TraceCatalog,
    events: &[AccessRecord],
) -> Result<(), String> {
    if report.decisions.len() != events.len() {
        return Err(format!(
            "{} decisions for {} events",
            report.decisions.len(),
            events.len()
        ));
    }
    let mut resident: BTreeMap<&str, u64> = BTreeMap::new();
    let mut used = 0u64;
    for (d, event) in report.decisions.iter().zip(events) {
        let at = d.event_index;
        if at != event.event_index || d.node_id != event.node_id {
            return Err(format!("event {at}: decision does not match trace"));
        }
        if d.hit != resident.contains_key(d.node_id.as_str()) {
            return Err(format!("event {at}: hit disagrees with residency"));
        }
        if d.hit && d.admit {
            return Err(format!("event {at}: admission on a hit"));
        }
        for victim in &d.evict {
            used -= resident
                .remove(victim.as_str())
                .ok_or_else(|| format!("event {at}: victim {victim} not resident"))?;
        }
        if d.store_snapshot && !d.admit {
            return Err(format!("event {at}: snapshot without admission"));
        }
        if d.admit {
            let entry = catalog.resolve(event).map_err(|e| e.to_string())?.0;
            if d.store_snapshot && entry.snapshot.is_none() {
                return Err(format!("event {at}: snapshot for a node without a candidate"));
            }
            let bytes = if report.snapshot_rule == SnapshotRule::Off.name() {
                entry.cache_entry_bytes
            } else {
                snapshot::charge(&entry, d.store_snapshot)
            };
            resident.insert(&d.node_id, bytes);
            used += bytes;
        }
        if used > report.capacity_bytes {
            return Err(format!("event {at}: {used} bytes exceeds budget"));
        }
    }
    if report.decisions.iter().filter(|d| d.hit).count() as u64 != report.hits {
        return Err("hit count disagrees with report".into());
    }
    Ok(())
}
struct Resident {
    meta: EntryMeta,
    ancestors: Vec<EntryId>,
    affected: Vec<EntryId>,
    subtree_bytes: u64,
}

/// Maintain exactly the sorted subtree membership previously rebuilt per victim.
fn register_resident(
    residents: &mut BTreeMap<EntryId, Resident>,
    meta: EntryMeta,
    ancestors: Vec<EntryId>,
) {
    let id = meta.id.clone();
    let bytes = meta.cache_entry_bytes;
    residents.insert(
        id.clone(),
        Resident {
            meta,
            ancestors: ancestors.clone(),
            affected: Vec::new(),
            subtree_bytes: 0,
        },
    );
    for ancestor in ancestors {
        if let Some(root) = residents.get_mut(&ancestor) {
            let at = root
                .affected
                .binary_search(&id)
                .expect_err("new resident already in subtree");
            root.affected.insert(at, id.clone());
            root.subtree_bytes += bytes;
        }
    }
}

fn unregister_resident(residents: &mut BTreeMap<EntryId, Resident>, id: &EntryId) {
    let removed = residents.remove(id).expect("victim must be resident");
    for ancestor in removed.ancestors {
        if let Some(root) = residents.get_mut(&ancestor) {
            let at = root
                .affected
                .binary_search(id)
                .expect("ancestor membership missing victim");
            root.affected.remove(at);
            root.subtree_bytes -= removed.meta.cache_entry_bytes;
        }
    }
}

#[cfg(test)]
mod group_tests {
    use super::*;

    #[test]
    fn indexed_groups_match_pairwise_scan_including_task_boundaries_and_pruned_prefixes() {
        let paths = [
            ("a", vec!["x"]),
            ("a", vec!["x", "y"]),
            ("a", vec!["x", "y", "z"]),
            ("a", vec!["x", "q"]),
            ("b", vec!["x"]),
            ("b", vec!["x", "y"]),
            ("a", vec!["x", "y_extra"]),
            ("a", vec!["missing", "child"]),
        ];
        let entries: Vec<_> = paths
            .iter()
            .enumerate()
            .map(|(i, (task, path))| Resident {
                affected: Vec::new(),
                subtree_bytes: 0,
                ancestors: paths
                    .iter()
                    .enumerate()
                    .filter(|(_, (t, p))| t == task && path.starts_with(p))
                    .map(|(j, (t, _))| EntryId {
                        task_id: t.to_string(),
                        node_id: j.to_string(),
                    })
                    .collect(),
                meta: EntryMeta {
                    id: EntryId {
                        task_id: task.to_string(),
                        node_id: i.to_string(),
                    },
                    parent: None,
                    path: path.iter().map(|s| s.to_string()).collect(),
                    depth: path.len() as u64,
                    mutates_state: true,
                    tool: "test".into(),
                    cache_entry_bytes: (i as u64 + 1) * 7,
                    value_bytes: 1,
                    runtime_ms: Some(1.0),
                    tool_cost_usd: Some(0.0),
                    snapshot: None,
                },
            })
            .collect();
        for mask in 0..(1 << entries.len()) {
            let mut insertion_order: Vec<_> = entries
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, r)| r)
                .collect();
            if mask % 2 == 0 {
                insertion_order.reverse();
            }
            // Admission happens after resident prefixes; reverse equal-depth
            // peers to exercise ordering without inventing child-first inserts.
            insertion_order.sort_by_key(|r| r.meta.path.len());
            let mut resident = BTreeMap::new();
            for entry in insertion_order {
                register_resident(&mut resident, entry.meta.clone(), entry.ancestors.clone());
            }
            let check = |resident: &BTreeMap<EntryId, Resident>| {
                for root in resident.values() {
                    let expected: Vec<_> = resident
                        .values()
                        .filter(|r| {
                            r.meta.id.task_id == root.meta.id.task_id
                                && r.meta.path.starts_with(&root.meta.path)
                        })
                        .map(|r| r.meta.id.clone())
                        .collect();
                    assert_eq!(root.affected, expected);
                    assert_eq!(
                        root.subtree_bytes,
                        expected
                            .iter()
                            .map(|id| resident[id].meta.cache_entry_bytes)
                            .sum::<u64>()
                    );
                }
            };
            check(&resident);
            let remove: Vec<_> = resident.keys().step_by(2).cloned().collect();
            for id in remove {
                unregister_resident(&mut resident, &id);
                check(&resident);
            }
        }
    }
}

/// Sees every policy eviction: the legal candidates and the chosen index, before
/// the removal is applied. Used to dump training data for learned policies.
pub trait EvictionObserver {
    fn observe(
        &mut self,
        context: &CacheContext,
        incoming: &EntryMeta,
        candidates: &[EvictionCandidate<'_>],
        chosen: usize,
    ) -> io::Result<()>;
}

fn select_reference(
    residents: &BTreeMap<EntryId, Resident>,
    history: &history::ObservedHistory,
    incoming: &EntryMeta,
    context: &CacheContext,
    policy: &mut dyn CachePolicy,
    observer: &mut Option<&mut dyn EvictionObserver>,
    report: &mut ReplayReport,
) -> io::Result<(EntryId, usize, u64)> {
    let started = Instant::now();
    let roots: Vec<_> = residents.values().collect();
    let features: Vec<_> = roots.iter()
        .map(|r| history.features(&r.meta, context.access))
        .collect();
    let candidates: Vec<_> = roots.iter().zip(&features)
        .map(|(root, features)| EvictionCandidate {
            root: &root.meta,
            affected: &root.affected,
            reclaimable: MemoryCharge {
                resident_bytes: root.subtree_bytes,
                external_snapshot_bytes: 0,
            },
            features,
        })
        .collect();
    let preparation = elapsed(started);
    report.candidate_build_wall_ns += preparation;
    let index = timed(report, || policy.choose_victim(Some(incoming), &candidates, context))
        .ok_or_else(|| invalid("policy declined eviction while over capacity"))?;
    let candidate = candidates.get(index).ok_or_else(|| invalid("invalid victim index"))?;
    if let Some(observer) = observer {
        observer.observe(context, incoming, &candidates, index)?;
    }
    Ok((candidate.root.id.clone(), candidates.len(), preparation))
}

/// None selects the original enforcer. Both modes enforce after insertion and
/// report transient overshoot. Snapshot costs and TTLs are intentionally disabled.
pub async fn replay(
    catalog: &TraceCatalog,
    events: &[AccessRecord],
    capacity_mib: u32,
    policy: Option<Box<dyn CachePolicy>>,
) -> io::Result<ReplayReport> {
    replay_observed(catalog, events, capacity_mib, policy, None).await
}

/// `replay`, also reporting each policy eviction to `observer`. The original
/// enforcer builds no candidates, so it is never observed.
pub async fn replay_observed(
    catalog: &TraceCatalog,
    events: &[AccessRecord],
    capacity_mib: u32,
    policy: Option<Box<dyn CachePolicy>>,
    observer: Option<&mut dyn EvictionObserver>,
) -> io::Result<ReplayReport> {
    replay_bytes(catalog, events, capacity_mib as u64 * MIB, policy, observer).await
}

const MIB: u64 = 1024 * 1024;

/// `replay_observed` with the budget in bytes. The original enforcer works in
/// whole MiB, so it rejects any other budget.
pub async fn replay_bytes(
    catalog: &TraceCatalog,
    events: &[AccessRecord],
    capacity: u64,
    policy: Option<Box<dyn CachePolicy>>,
    observer: Option<&mut dyn EvictionObserver>,
) -> io::Result<ReplayReport> {
    replay_impl(
        catalog, events, capacity, policy, observer, ReplayBackend::CpuReference,
        (None, false, 0), SnapshotRule::Off,
    ).await
}

/// Replay with snapshots charged against the same budget as results. `rule`
/// decides which admitted stateful entries keep their snapshot; the original
/// enforcer (`policy` None) cannot use `SnapshotRule::Policy`.
pub async fn replay_snapshots(
    catalog: &TraceCatalog,
    events: &[AccessRecord],
    capacity: u64,
    policy: Option<Box<dyn CachePolicy>>,
    rule: SnapshotRule,
) -> io::Result<ReplayReport> {
    if policy.is_none() && rule == SnapshotRule::Policy {
        return Err(invalid("the original enforcer has no snapshot policy"));
    }
    replay_impl(
        catalog, events, capacity, policy, None, ReplayBackend::CpuReference,
        (None, false, 0), rule,
    ).await
}

pub async fn replay_mlp(
    catalog: &TraceCatalog,
    events: &[AccessRecord],
    capacity_mib: u32,
    policy: mlp::MlpPolicy,
    backend: ReplayBackend,
    profile: bool,
) -> io::Result<ReplayReport> {
    replay_mlp_with_gpu_budget(catalog, events, capacity_mib, policy, backend, profile, None).await
}

pub async fn replay_mlp_with_gpu_budget(
    catalog: &TraceCatalog,
    events: &[AccessRecord],
    capacity_mib: u32,
    policy: mlp::MlpPolicy,
    backend: ReplayBackend,
    profile: bool,
    gpu_budget_bytes: Option<u64>,
) -> io::Result<ReplayReport> {
    replay_mlp_bytes(catalog, events, capacity_mib as u64 * MIB, policy, backend, profile, gpu_budget_bytes)
        .await
}

/// `replay_mlp_with_gpu_budget` with the budget in bytes.
pub async fn replay_mlp_bytes(
    catalog: &TraceCatalog,
    events: &[AccessRecord],
    capacity: u64,
    policy: mlp::MlpPolicy,
    backend: ReplayBackend,
    profile: bool,
    gpu_budget_bytes: Option<u64>,
) -> io::Result<ReplayReport> {
    replay_mlp_rule(catalog, events, capacity, policy, backend, profile, gpu_budget_bytes, SnapshotRule::Off)
        .await
}

/// `replay_mlp_bytes` with snapshots charged per `rule` (`Policy` is not allowed: the
/// MLP only ranks victims).
#[allow(clippy::too_many_arguments)]
pub async fn replay_mlp_rule(
    catalog: &TraceCatalog,
    events: &[AccessRecord],
    capacity: u64,
    policy: mlp::MlpPolicy,
    backend: ReplayBackend,
    profile: bool,
    gpu_budget_bytes: Option<u64>,
    rule: SnapshotRule,
) -> io::Result<ReplayReport> {
    if rule == SnapshotRule::Policy {
        return Err(invalid("the MLP does not choose snapshots; use all or paper"));
    }
    if gpu_budget_bytes.is_some() && !backend.is_gpu() {
        return Err(invalid("a GPU budget requires a GPU replay backend"));
    }
    let started = Instant::now();
    let compact = (backend != ReplayBackend::CpuReference)
        .then(|| CompactCandidates::new(catalog, policy.model().clone(), backend, gpu_budget_bytes))
        .transpose()?;
    replay_impl(
        catalog, events, capacity, Some(Box::new(policy)), None, backend,
        (compact, profile || backend.is_gpu(), elapsed(started)), rule,
    ).await
}

async fn replay_impl(
    catalog: &TraceCatalog,
    events: &[AccessRecord],
    capacity: u64,
    mut policy: Option<Box<dyn CachePolicy>>,
    mut observer: Option<&mut dyn EvictionObserver>,
    backend: ReplayBackend,
    (mut compact, profile, backend_setup_ns): (Option<CompactCandidates>, bool, u64),
    rule: SnapshotRule,
) -> io::Result<ReplayReport> {
    let mut estimator = snapshot::SnapshotEstimator::default();
    let setup_started = Instant::now();
    if policy.is_none() && !capacity.is_multiple_of(MIB) {
        return Err(invalid("the original enforcer needs a whole-MiB budget"));
    }
    let capacity_mib =
        u32::try_from(capacity / MIB).map_err(|_| invalid("budget too large for the enforcer"))?;
    let config = EvictionPolicyConfig::new(
        EvictionPolicyName::TtlAndWatermark,
        capacity_mib,
        capacity_mib,
    );
    let cache = Arc::new(Mutex::new(TVCache::new()));
    let mut residents: BTreeMap<EntryId, Resident> = BTreeMap::new();
    let mut used = 0u64;
    let mut history = history::ObservedHistory::default();
    let mut report = ReplayReport {
        policy_parameters: policy.as_ref().and_then(|p| p.parameters()),
        policy: policy
            .as_ref()
            .map_or("original-ttl-and-watermark", |p| p.name())
            .into(),
        mode: if rule == SnapshotRule::Off {
            "result-only; no TTL/snapshots; trace entry sizes; post-insert enforcement each event"
        } else {
            "combined result+snapshot budget; no TTL; trace entry sizes; post-insert enforcement each event"
        },
        snapshot_rule: rule.name(),
        snapshots_stored: 0,
        capacity_bytes: capacity,
        requests: 0,
        hits: 0,
        misses: 0,
        hit_rate: 0.0,
        gross_tool_ms_saved: 0.0,
        gross_tool_cost_usd_saved: Some(0.0),
        evicted_entries: 0,
        bypassed_oversized: 0,
        bypassed_missing_parent: 0,
        bypassed_by_policy: 0,
        peak_bytes_before_enforcement: 0,
        peak_bytes_after_enforcement: 0,
        final_bytes: 0,
        policy_calls: 0,
        policy_ns: 0,
        replay_wall_ns: 0,
        candidate_build_wall_ns: 0,
        candidates_scored: 0,
        apply_eviction_wall_ns: 0,
        original_enforcer_wall_ns: 0,
        profile: profile.then(|| ReplayProfile {
            backend: backend.name(),
            setup_wall_ns: backend_setup_ns + elapsed(setup_started),
            admission_wall_ns: 0,
            metadata_wall_ns: 0,
            metadata_rows_refreshed: 0,
            gpu_fallbacks: 0,
            gpu_budget_fallbacks: 0,
            gpu_budget_bytes: None,
            gpu_peak_device_bytes: 0,
            gpu_error: None,
            evictions: Vec::new(),
        }),
        decisions: Vec::new(),
    };
    let started = Instant::now();
    let mut previous = None;
    for event in events {
        let (entry, access) = catalog.resolve(event)?;
        if let Some((index, time)) = previous {
            if access.event_index <= index || access.time_ms < time {
                return Err(invalid(
                    "events must have increasing indices and nondecreasing times",
                ));
            }
        }
        previous = Some((access.event_index, access.time_ms));
        if entry.path.is_empty()
            || entry.cache_entry_bytes == 0
            || entry.cache_entry_bytes > u32::MAX as u64
        {
            return Err(invalid(
                "replay requires nonempty paths and entry sizes in 1..=u32::MAX",
            ));
        }
        let handle = { cache.lock().await.get_tcg(entry.id.task_id.clone()) };
        let hit = handle.lock().await.find(entry.path.clone()).0.is_some();
        let outcome = if hit {
            AccessOutcome::ResultHit
        } else {
            AccessOutcome::Miss
        };
        let features = history.features(&entry, access);
        if let Some(p) = policy.as_mut() {
            timed(&mut report, || {
                p.on_access(&entry, &features, outcome, &access)
            });
        }
        history.observe(&entry, access);
        if let Some(rows) = &mut compact {
            let started = Instant::now();
            let mut refreshed = 0;
            for id in history.ancestors(&entry) {
                if let Some(root) = residents.get(&id) {
                    rows.refresh(root, &history, access);
                    refreshed += 1;
                }
            }
            if let Some(profile) = &mut report.profile {
                profile.metadata_wall_ns += elapsed(started);
                profile.metadata_rows_refreshed += refreshed;
            }
        }
        report.requests += 1;
        report.decisions.push(DecisionRecord {
            event_index: access.event_index,
            node_id: entry.id.node_id.clone(),
            hit,
            admit: false,
            evict: Vec::new(),
            store_snapshot: false,
        });
        if hit {
            report.hits += 1;
            report.gross_tool_ms_saved += entry.runtime_ms.unwrap_or(0.0);
            report.gross_tool_cost_usd_saved = report
                .gross_tool_cost_usd_saved
                .zip(entry.tool_cost_usd)
                .map(|(a, b)| a + b);
            continue;
        }
        report.misses += 1;
        let context = |bytes| CacheContext {
            access,
            used: MemoryCharge {
                resident_bytes: bytes,
                external_snapshot_bytes: 0,
            },
            capacity: MemoryCharge {
                resident_bytes: capacity,
                external_snapshot_bytes: u64::MAX,
            },
        };
        // In snapshot mode the entry is charged with or without its snapshot.
        let mut store = false;
        let entry = if rule == SnapshotRule::Off {
            entry
        } else {
            let combined = snapshot::charge(&entry, true);
            if entry.snapshot.is_some()
                && combined <= capacity
                && combined <= snapshot::MAX_SNAPSHOT_CHARGE
            {
                store = match rule {
                    SnapshotRule::All => true,
                    SnapshotRule::Paper => estimator.paper(&entry),
                    SnapshotRule::Policy => {
                        let p = policy.as_mut().expect("checked by replay_snapshots");
                        timed(&mut report, || p.store_snapshot(&entry, &context(used)))
                    }
                    SnapshotRule::Off => unreachable!(),
                };
            }
            let mut charged = entry;
            charged.cache_entry_bytes = snapshot::charge(&charged, store);
            if !store {
                charged.snapshot = None;
            }
            charged
        };
        if entry.cache_entry_bytes > capacity {
            report.bypassed_oversized += 1;
            continue;
        }
        // Server inserts fail if an ancestor has been evicted; do not invent it.
        {
            let tcg = handle.lock().await;
            let mut node = &tcg.root;
            let mut missing = false;
            for key in &entry.path[..entry.path.len() - 1] {
                if let Some(child) = node.children.get(key) {
                    node = child;
                } else {
                    missing = true;
                    break;
                }
            }
            if missing {
                report.bypassed_missing_parent += 1;
                continue;
            }
        }
        if let Some(p) = policy.as_mut() {
            let charge = MemoryCharge {
                resident_bytes: entry.cache_entry_bytes,
                external_snapshot_bytes: 0,
            };
            let before = report.policy_ns;
            let admission = timed(&mut report, || p.admission(&entry, charge, &context(used)));
            if let Some(profile) = &mut report.profile {
                profile.admission_wall_ns += report.policy_ns - before;
            }
            if admission == AdmissionDecision::Bypass {
                report.bypassed_by_policy += 1;
                continue;
            }
        }
        {
            let mut tcg = handle.lock().await;
            if !tcg
                .insert(
                    entry.path.clone(),
                    Some(String::new()),
                    None,
                    0,
                    None,
                    false,
                )
                .0
            {
                return Err(invalid("unexpected insertion failure"));
            }
            let mut node = &mut tcg.root;
            for key in &entry.path {
                node = node.children.get_mut(key).unwrap();
            }
            let old = node.size_in_bytes as u64;
            node.size_in_bytes = entry.cache_entry_bytes as u32;
            tcg.size_in_bytes = tcg.size_in_bytes - old + entry.cache_entry_bytes;
        }
        used += entry.cache_entry_bytes;
        if let Some(p) = policy.as_mut() {
            timed(&mut report, || p.on_insert(&entry, &context(used)));
        }
        report.decisions.last_mut().unwrap().admit = true;
        if store {
            report.decisions.last_mut().unwrap().store_snapshot = true;
            report.snapshots_stored += 1;
            estimator.observe(entry.snapshot.as_ref().unwrap());
        }
        let ancestors = history.ancestors(&entry);
        register_resident(&mut residents, entry.clone(), ancestors.clone());
        if let Some(rows) = &mut compact {
            let started = Instant::now();
            for id in &ancestors {
                if let Some(root) = residents.get(id) {
                    rows.refresh(root, &history, access);
                    if let Some(profile) = &mut report.profile {
                        profile.metadata_rows_refreshed += 1;
                    }
                }
            }
            if let Some(profile) = &mut report.profile {
                profile.metadata_wall_ns += elapsed(started);
            }
        }
        report.peak_bytes_before_enforcement = report.peak_bytes_before_enforcement.max(used);
        if let Some(p) = policy.as_mut() {
            while used > capacity {
                let decision_started = report.profile.as_ref().map(|_| Instant::now());
                let selection_before = report.policy_ns;
                let (root, candidate_count, preparation_ns, gpu) = if let Some(rows) = &mut compact {
                    let (id, gpu) = timed(&mut report, || rows.choose(access.event_index))
                        .ok_or_else(|| invalid("compact scorer found no victim"))?;
                    (&residents[id], rows.len(), 0, gpu)
                } else {
                    let (id, count, preparation) = select_reference(
                        &residents, &history, &entry, &context(used), p.as_mut(),
                        &mut observer, &mut report,
                    )?;
                    (&residents[&id], count, preparation, None)
                };
                let selection_ns = report.policy_ns - selection_before;
                let candidates_scored = p.candidates_scored(candidate_count);
                report.candidates_scored += candidates_scored as u64;
                let apply_started = Instant::now();
                let meta = root.meta.clone();
                let affected = root.affected.clone();
                let bytes = root.subtree_bytes;
                let surviving_ancestors = compact.as_ref().map(|_| root.ancestors.clone());
                let root = meta;
                let tcg_handle = { cache.lock().await.peek_tcg(&root.id.task_id).unwrap() };
                let mut tcg = tcg_handle.lock().await;
                let mut parent = &mut tcg.root;
                for key in &root.path[..root.path.len() - 1] {
                    parent = parent.children.get_mut(key).unwrap();
                }
                parent
                    .children
                    .remove(root.path.last().unwrap())
                    .ok_or_else(|| invalid("victim disappeared"))?;
                tcg.number_of_nodes -= affected.len() as u32;
                tcg.size_in_bytes -= bytes;
                used -= bytes;
                report.apply_eviction_wall_ns += apply_started.elapsed().as_nanos() as u64;
                for id in &affected {
                    unregister_resident(&mut residents, id);
                    if let Some(rows) = &mut compact {
                        rows.remove(id);
                    }
                    timed(&mut report, || {
                        p.on_remove(id, RemovalReason::Capacity, &context(used))
                    });
                    let decision = report.decisions.last_mut().unwrap();
                    decision.evict.push(id.node_id.clone());
                }
                if let (Some(rows), Some(ancestors)) = (&mut compact, surviving_ancestors) {
                    for id in &ancestors {
                        if let Some(root) = residents.get(id) {
                            rows.refresh(root, &history, access);
                            if let Some(profile) = &mut report.profile {
                                profile.metadata_rows_refreshed += 1;
                            }
                        }
                    }
                }
                report.evicted_entries += affected.len() as u64;
                if let (Some(profile), Some(started)) = (&mut report.profile, decision_started) {
                    if backend.is_gpu() && gpu.is_none() {
                        profile.gpu_fallbacks += 1;
                    }
                    profile.evictions.push(EvictionTiming {
                        victim: root.id,
                        candidate_count,
                        candidates_scored,
                        preparation_ns,
                        selection_ns,
                        removal_ns: elapsed(apply_started),
                        total_ns: elapsed(started),
                        gpu,
                    });
                }
            }
        } else if used > capacity {
            // Replay entries do not expire, so a within-budget cache needs no enforcement.
            let enforce_started = Instant::now();
            let removed = ttl_and_watermark::enforce(Arc::clone(&cache), &config).await;
            report.original_enforcer_wall_ns += enforce_started.elapsed().as_nanos() as u64;
            used -= removed.size_removed_in_bytes;
            report.evicted_entries += removed.nodes_removed as u64;
            if removed.nodes_removed > 0 {
                let handles = { cache.lock().await.entries_snapshot() };
                let mut live = BTreeSet::new();
                for (task, handle) in handles {
                    let tcg = handle.lock().await;
                    let first = EntryId {
                        task_id: task.clone(),
                        node_id: String::new(),
                    };
                    for (id, resident) in residents
                        .range(first..)
                        .take_while(|(id, _)| id.task_id == task)
                    {
                        let mut node = &tcg.root;
                        let exists = resident.meta.path.iter().all(|key| {
                            if let Some(child) = node.children.get(key) {
                                node = child;
                                true
                            } else {
                                false
                            }
                        });
                        if exists {
                            live.insert(id.clone());
                        }
                    }
                }
                let decision = report.decisions.last_mut().unwrap();
                let removed_ids: Vec<_> = residents
                    .keys()
                    .filter(|id| !live.contains(*id))
                    .cloned()
                    .collect();
                for id in removed_ids {
                    decision.evict.push(id.node_id.clone());
                    unregister_resident(&mut residents, &id);
                }
            }
        }
        // Evicting the just-inserted entry in the same event is, net, a bypass.
        let decision = report.decisions.last_mut().unwrap();
        if let Some(i) = decision.evict.iter().position(|id| *id == decision.node_id) {
            decision.evict.remove(i);
            decision.admit = false;
            if decision.store_snapshot {
                decision.store_snapshot = false;
                report.snapshots_stored -= 1;
            }
        }
        if used > capacity {
            return Err(invalid("cache exceeds capacity after enforcement"));
        }
        report.peak_bytes_after_enforcement = report.peak_bytes_after_enforcement.max(used);
    }
    report.replay_wall_ns = started.elapsed().as_nanos() as u64;
    if let (Some(profile), Some(rows)) = (&mut report.profile, compact) {
        profile.gpu_error = rows.gpu_error;
        profile.gpu_budget_fallbacks = rows.gpu_budget_fallbacks;
        profile.gpu_budget_bytes = rows.gpu_budget_bytes;
        profile.gpu_peak_device_bytes = rows.gpu_peak_device_bytes;
    }
    report.final_bytes = used;
    report.hit_rate = if report.requests == 0 {
        0.0
    } else {
        report.hits as f64 / report.requests as f64
    };
    Ok(report)
}
