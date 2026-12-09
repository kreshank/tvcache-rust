//! Cost-aware TCG policy: GreedyDual-Size-Frequency eviction over tool-call
//! subtrees, plus snapshot selection by the replay work a snapshot would save.
//!
//! Value of a resident entry `e` (ms saved per future use):
//! - result: its own runtime (an exact hit skips the call);
//! - snapshot: the replay a restore would skip, i.e. the summed runtime of the
//!   stateful chain from `e` up to the nearest ancestor that keeps a snapshot,
//!   minus the estimated restore time.
//!
//! GDSF priority: `H(e) = L + uses(e) * value(e) / bytes(e)`, set when `e` is
//! inserted or hit; `L` is the priority of the last victim (aging, so stale
//! entries eventually go). A legal action removes a subtree, scored by
//! `max(L at last touch) + sum(uses * value) / subtree bytes`. The newcomer is
//! evicted only when nothing else is left.
//!
//! Snapshot selection (`store_snapshot`): keep the snapshot when the saved
//! chain replay exceeds `snapshot_factor * (estimated create + restore)`.
//! With factor 1 and only the node's own runtime this is the paper's rule; the
//! chain makes a run of medium-cost calls (install, build, data prep) count.
use super::{snapshot::SnapshotEstimator, *};
use std::collections::HashMap;

/// Eviction order of a candidate: (removes the incoming entry, GDSF priority, subtree node count,
/// root id). Candidates that would evict the newcomer sort last; ties break on the smaller subtree.
type VictimKey<'a> = (bool, f64, usize, &'a EntryId);

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct GdsfParams {
    /// Store a snapshot when saved replay > factor * (create + restore).
    pub snapshot_factor: f64,
    /// Count the chain since the nearest snapshot (true) or only this call (false).
    pub chain: bool,
    /// Weight on the snapshot part of an entry's value.
    pub snapshot_weight: f64,
    /// Minimum value (ms) of a result, so free calls still count as reuse.
    pub min_value_ms: f64,
}

impl Default for GdsfParams {
    fn default() -> Self {
        Self {
            snapshot_factor: 1.0,
            chain: true,
            snapshot_weight: 1.0,
            min_value_ms: 1.0,
        }
    }
}

#[derive(Debug)]
struct Node {
    parent: Option<EntryId>,
    runtime_ms: f64,
    mutates_state: bool,
    /// Resident state (None when not cached).
    resident: Option<Resident>,
}

#[derive(Debug, Clone, Copy)]
struct Resident {
    value_ms: f64,
    uses: f64,
    level: f64,
    snapshot: bool,
}

impl Resident {
    fn weight(&self) -> f64 {
        self.uses * self.value_ms
    }
}

pub struct GdsfPolicy {
    params: GdsfParams,
    nodes: HashMap<EntryId, Node>,
    level: f64,
    estimator: SnapshotEstimator,
    name: String,
}

impl GdsfPolicy {
    pub fn new(params: GdsfParams) -> Self {
        Self {
            params,
            nodes: HashMap::new(),
            level: 0.0,
            estimator: SnapshotEstimator::default(),
            name: "gdsf".into(),
        }
    }

    pub fn named(mut self, name: &str) -> Self {
        self.name = name.into();
        self
    }

    /// Replay skipped by restoring `id`'s snapshot: stateful runtime from `id`
    /// up to (excluding) the nearest ancestor that keeps a snapshot.
    fn chain_ms(&self, id: &EntryId) -> f64 {
        let mut total = 0.0;
        let mut current = Some(id);
        let mut first = true;
        while let Some(at) = current {
            let Some(node) = self.nodes.get(at) else {
                break;
            };
            if !first && node.resident.is_some_and(|r| r.snapshot) {
                break;
            }
            if node.mutates_state {
                total += node.runtime_ms;
            }
            if !self.params.chain {
                break;
            }
            first = false;
            current = node.parent.as_ref();
        }
        total
    }

    fn value_ms(&self, entry: &EntryMeta, snapshot: bool) -> f64 {
        let own = entry
            .runtime_ms
            .unwrap_or(0.0)
            .max(self.params.min_value_ms);
        if !snapshot {
            return own;
        }
        let saved = (self.chain_ms(&entry.id) - self.estimator.restore_ms()).max(0.0);
        own + self.params.snapshot_weight * saved
    }
}

impl CachePolicy for GdsfPolicy {
    fn name(&self) -> &str {
        &self.name
    }

    fn parameters(&self) -> Option<serde_json::Value> {
        serde_json::to_value(self.params).ok()
    }

    fn on_access(
        &mut self,
        entry: &EntryMeta,
        _: &AccessFeatures,
        _: AccessOutcome,
        _: &AccessContext,
    ) {
        let level = self.level;
        let node = self.nodes.entry(entry.id.clone()).or_insert_with(|| Node {
            parent: entry.parent.clone(),
            runtime_ms: entry.runtime_ms.unwrap_or(0.0),
            mutates_state: entry.mutates_state,
            resident: None,
        });
        if let Some(r) = &mut node.resident {
            r.uses += 1.0;
            r.level = level;
        }
    }

    fn admission(
        &mut self,
        _: &EntryMeta,
        charge: MemoryCharge,
        context: &CacheContext,
    ) -> AdmissionDecision {
        admit_if_fits(charge, context)
    }

    fn store_snapshot(&mut self, entry: &EntryMeta, _: &CacheContext) -> bool {
        let overhead = self.estimator.create_ms() + self.estimator.restore_ms();
        if self.chain_ms(&entry.id) <= self.params.snapshot_factor * overhead {
            return false;
        }
        true
    }

    fn choose_victim(
        &mut self,
        incoming: Option<&EntryMeta>,
        candidates: &[EvictionCandidate<'_>],
        _: &CacheContext,
    ) -> Option<usize> {
        // best candidate so far and its index; smaller keys are evicted first
        let mut best: Option<(VictimKey<'_>, usize)> = None;
        for (index, candidate) in candidates.iter().enumerate() {
            let mut level = f64::MIN;
            let mut weight = 0.0;
            for id in candidate.affected {
                if let Some(r) = self.nodes.get(id).and_then(|n| n.resident.as_ref()) {
                    level = level.max(r.level);
                    weight += r.weight();
                }
            }
            if level == f64::MIN {
                continue;
            }
            let bytes = candidate.reclaimable.resident_bytes.max(1) as f64;
            let removes_incoming = incoming.is_some_and(|entry| {
                candidate.root.id == entry.id || candidate.affected.contains(&entry.id)
            });
            let key = (
                removes_incoming,
                level + weight / bytes,
                candidate.affected.len(),
                &candidate.root.id,
            );
            let better = match &best {
                None => true,
                Some((b, _)) => {
                    (key.0, key.1).partial_cmp(&(b.0, b.1)) == Some(std::cmp::Ordering::Less)
                        || ((key.0, key.1) == (b.0, b.1) && (key.2, key.3) < (b.2, b.3))
                }
            };
            if better {
                best = Some((key, index));
            }
        }
        let ((removes_incoming, score, _, _), index) = best?;
        if !removes_incoming {
            self.level = self.level.max(score);
        }
        Some(index)
    }

    fn on_insert(&mut self, entry: &EntryMeta, _: &CacheContext) {
        let snapshot = entry.snapshot.is_some();
        if let Some(cost) = &entry.snapshot {
            self.estimator.observe(cost);
        }
        let value_ms = self.value_ms(entry, snapshot);
        let level = self.level;
        let node = self.nodes.entry(entry.id.clone()).or_insert_with(|| Node {
            parent: entry.parent.clone(),
            runtime_ms: entry.runtime_ms.unwrap_or(0.0),
            mutates_state: entry.mutates_state,
            resident: None,
        });
        node.resident = Some(Resident {
            value_ms,
            uses: 1.0,
            level,
            snapshot,
        });
    }

    fn on_snapshot_attached(&mut self, entry: &EntryMeta, _: &CacheContext) {
        if let Some(cost) = &entry.snapshot {
            self.estimator.observe(cost);
        }
        let value_ms = self.value_ms(entry, entry.snapshot.is_some());
        if let Some(r) = self
            .nodes
            .get_mut(&entry.id)
            .and_then(|n| n.resident.as_mut())
        {
            r.snapshot = entry.snapshot.is_some();
            r.value_ms = value_ms;
        }
    }

    fn on_remove(&mut self, id: &EntryId, _: RemovalReason, _: &CacheContext) {
        if let Some(node) = self.nodes.get_mut(id) {
            node.resident = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(
        id: &str,
        parent: Option<&str>,
        runtime: f64,
        bytes: u64,
        snap: Option<u64>,
    ) -> EntryMeta {
        EntryMeta {
            id: EntryId {
                task_id: "t".into(),
                node_id: id.into(),
            },
            parent: parent.map(|p| EntryId {
                task_id: "t".into(),
                node_id: p.into(),
            }),
            path: vec![id.into()],
            depth: 1,
            mutates_state: true,
            tool: "x".into(),
            cache_entry_bytes: bytes,
            value_bytes: 1,
            runtime_ms: Some(runtime),
            tool_cost_usd: None,
            snapshot: snap.map(|b| SnapshotCost {
                external_bytes: b,
                handle_bytes: 0,
                create_ms: 1.0,
                restore_ms: 1.0,
            }),
        }
    }

    fn ctx(used: u64, cap: u64) -> CacheContext {
        CacheContext {
            access: AccessContext {
                event_index: 0,
                time_ms: 0.0,
            },
            used: MemoryCharge {
                resident_bytes: used,
                external_snapshot_bytes: 0,
            },
            capacity: MemoryCharge {
                resident_bytes: cap,
                external_snapshot_bytes: u64::MAX,
            },
        }
    }

    #[test]
    fn chain_of_medium_calls_earns_a_snapshot() {
        let mut p = GdsfPolicy::new(GdsfParams::default());
        let at = AccessContext {
            event_index: 0,
            time_ms: 0.0,
        };
        let mut parent = None;
        let mut last = None;
        // Five 2 s calls: none passes the paper rule (6 s), the chain does.
        for i in 0..5 {
            let id = format!("n{i}");
            let e = entry(&id, parent.as_deref(), 2000.0, 10, Some(100));
            p.on_access(&e, &AccessFeatures::default(), AccessOutcome::Miss, &at);
            assert_eq!(p.store_snapshot(&e, &ctx(0, 1 << 20)), i >= 3, "call {i}");
            let mut stored = e.clone();
            stored.snapshot = None;
            p.on_insert(&stored, &ctx(0, 1 << 20));
            parent = Some(id);
            last = Some(e);
        }
        let mut snap = last.unwrap();
        snap.id.node_id = "n5".into();
        snap.parent = Some(EntryId {
            task_id: "t".into(),
            node_id: "n4".into(),
        });
        p.on_access(&snap, &AccessFeatures::default(), AccessOutcome::Miss, &at);
        p.on_insert(&snap, &ctx(0, 1 << 20));
        // After a snapshot at n5, the chain restarts below it.
        let child = entry("n6", Some("n5"), 2000.0, 10, Some(100));
        p.on_access(&child, &AccessFeatures::default(), AccessOutcome::Miss, &at);
        assert!(!p.store_snapshot(&child, &ctx(0, 1 << 20)));
    }

    #[test]
    fn evicts_low_value_per_byte_first() {
        let mut p = GdsfPolicy::new(GdsfParams::default());
        let at = AccessContext {
            event_index: 0,
            time_ms: 0.0,
        };
        let cheap = entry("cheap", None, 10.0, 100, None);
        let costly = entry("costly", None, 10_000.0, 100, None);
        for e in [&cheap, &costly] {
            p.on_access(e, &AccessFeatures::default(), AccessOutcome::Miss, &at);
            p.on_insert(e, &ctx(0, 1000));
        }
        let affected_cheap = [cheap.id.clone()];
        let affected_costly = [costly.id.clone()];
        let f = AccessFeatures::default();
        let cands = [
            EvictionCandidate {
                root: &costly,
                affected: &affected_costly,
                reclaimable: MemoryCharge {
                    resident_bytes: 100,
                    external_snapshot_bytes: 0,
                },
                features: &f,
            },
            EvictionCandidate {
                root: &cheap,
                affected: &affected_cheap,
                reclaimable: MemoryCharge {
                    resident_bytes: 100,
                    external_snapshot_bytes: 0,
                },
                features: &f,
            },
        ];
        assert_eq!(p.choose_victim(None, &cands, &ctx(200, 100)), Some(1));
    }
}
