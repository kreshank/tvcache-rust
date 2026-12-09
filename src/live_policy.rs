//! Live cache-policy engine for the server: the same `CachePolicy` contract the replay drives,
//! applied to real `Find`/`Insert` requests from a training run.
//!
//! The engine owns residency, history and accounting; the policy only ranks. Every node in a
//! TCG is resident (inserts go through admission, removals through `evict_until_fits`), so a
//! victim's subtree in the TCG is exactly its `affected` set. Resident bytes use the server's own
//! node size formula; snapshot bytes are what the client reports when it attaches a snapshot
//! (request 11). They are charged against a separate external capacity or, with `combined`,
//! together with results against one budget (as `replay --snapshot-rule` does).
//!
//! Snapshot decision: the reply to a value insert says whether to take a snapshot
//! (`want_snapshot`), per `snapshot_rule`, before the client spends time taking it. The
//! client then attaches it with a second insert carrying the sandbox id and measured cost.
//!
//! Lock order: engine, then the cache map (briefly), then one TCG at a time. Requests that do not
//! go through the engine never take the engine lock, so there is no cycle.
use crate::{
    policy::{
        history::ObservedHistory,
        snapshot::{SnapshotEstimator, SnapshotRule},
        *,
    },
    tcg::Node,
    types::CacheSharedObject,
};
use serde::Serialize;
use std::{collections::BTreeMap, time::Instant};

pub struct LiveConfig {
    pub capacity_bytes: u64,
    pub snapshot_capacity_bytes: u64,
    /// One budget for results and snapshots (`capacity_bytes`); `snapshot_capacity_bytes` unused.
    pub combined: bool,
    /// Which admitted stateful entries the client should snapshot. `Off` never asks.
    pub snapshot_rule: SnapshotRule,
}

/// Reply to an insert.
#[derive(Debug, Default, Serialize, Clone, Copy, PartialEq, Eq)]
pub struct InsertOutcome {
    pub value_inserted: bool,
    pub sandbox_inserted: bool,
    /// Take a snapshot of the sandbox after this call and attach it.
    pub want_snapshot: bool,
}

/// Optional measurements a client attaches to an insert (request 11).
#[derive(Clone, Debug, Default)]
pub struct InsertMeta {
    pub tool: String,
    pub mutates_state: bool,
    pub snapshot: Option<SnapshotCost>,
}

#[derive(Debug, Default, Serialize, Clone)]
pub struct LiveStats {
    pub policy: String,
    pub capacity_bytes: u64,
    pub snapshot_capacity_bytes: u64,
    pub combined: bool,
    pub snapshot_rule: String,
    pub snapshots_requested: u64,
    pub snapshots_attached: u64,
    pub requests: u64,
    pub result_hits: u64,
    pub snapshot_hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub admitted: u64,
    pub merged: u64,
    pub bypassed_by_policy: u64,
    pub bypassed_oversized: u64,
    pub bypassed_missing_parent: u64,
    pub evictions: u64,
    pub evicted_entries: u64,
    pub evicted_snapshots: u64,
    pub resident_entries: u64,
    pub used_bytes: u64,
    pub used_snapshot_bytes: u64,
    pub peak_bytes: u64,
    pub peak_snapshot_bytes: u64,
    pub policy_calls: u64,
    pub policy_ns: u64,
}

struct Resident {
    meta: EntryMeta,
    ancestors: Vec<EntryId>,
    affected: Vec<EntryId>,
    subtree: MemoryCharge,
}

pub struct LiveEngine {
    policy: Box<dyn CachePolicy>,
    history: ObservedHistory,
    residents: BTreeMap<EntryId, Resident>,
    used: MemoryCharge,
    capacity: MemoryCharge,
    events: u64,
    started: Instant,
    stats: LiveStats,
    combined: bool,
    rule: SnapshotRule,
    estimator: SnapshotEstimator,
}

/// Stable 64-bit FNV-1a over the path elements, so node ids survive restarts and logs.
pub fn node_id(path: &[String]) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for part in path {
        for byte in part.as_bytes().iter().chain(std::iter::once(&0xffu8)) {
            hash ^= *byte as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    format!("{hash:016x}-{}", path.len())
}

fn charge_of(meta: &EntryMeta, combined: bool) -> MemoryCharge {
    let external = meta.snapshot.as_ref().map_or(0, |s| s.external_bytes);
    if combined {
        MemoryCharge {
            resident_bytes: meta.cache_entry_bytes + external,
            external_snapshot_bytes: 0,
        }
    } else {
        MemoryCharge {
            resident_bytes: meta.cache_entry_bytes,
            external_snapshot_bytes: external,
        }
    }
}

fn add(a: MemoryCharge, b: MemoryCharge) -> MemoryCharge {
    MemoryCharge {
        resident_bytes: a.resident_bytes + b.resident_bytes,
        external_snapshot_bytes: a.external_snapshot_bytes + b.external_snapshot_bytes,
    }
}

fn sub(a: MemoryCharge, b: MemoryCharge) -> MemoryCharge {
    MemoryCharge {
        resident_bytes: a.resident_bytes - b.resident_bytes,
        external_snapshot_bytes: a.external_snapshot_bytes - b.external_snapshot_bytes,
    }
}

fn walk<'a>(root: &'a Node, path: &[String]) -> Option<&'a Node> {
    let mut node = root;
    for key in path {
        node = node.children.get(key)?;
    }
    Some(node)
}

fn walk_mut<'a>(root: &'a mut Node, path: &[String]) -> Option<&'a mut Node> {
    let mut node = root;
    for key in path {
        node = node.children.get_mut(key)?;
    }
    Some(node)
}

fn collect_sandboxes(node: &Node, out: &mut Vec<String>) {
    if let Some(id) = &node.sandbox_id {
        out.push(id.clone());
    }
    for child in node.children.values() {
        collect_sandboxes(child, out);
    }
}

impl LiveEngine {
    pub fn new(policy: Box<dyn CachePolicy>, config: LiveConfig) -> Self {
        let stats = LiveStats {
            policy: policy.name().to_string(),
            capacity_bytes: config.capacity_bytes,
            snapshot_capacity_bytes: config.snapshot_capacity_bytes,
            combined: config.combined,
            snapshot_rule: config.snapshot_rule.name().to_string(),
            ..Default::default()
        };
        Self {
            policy,
            history: ObservedHistory::default(),
            residents: BTreeMap::new(),
            used: MemoryCharge::default(),
            capacity: MemoryCharge {
                resident_bytes: config.capacity_bytes,
                external_snapshot_bytes: if config.combined {
                    u64::MAX
                } else {
                    config.snapshot_capacity_bytes
                },
            },
            events: 0,
            started: Instant::now(),
            stats,
            combined: config.combined,
            rule: config.snapshot_rule,
            estimator: SnapshotEstimator::default(),
        }
    }

    pub fn stats(&self) -> LiveStats {
        let mut stats = self.stats.clone();
        stats.resident_entries = self.residents.len() as u64;
        stats.used_bytes = self.used.resident_bytes;
        stats.used_snapshot_bytes = self.used.external_snapshot_bytes;
        stats
    }

    fn next_access(&mut self) -> AccessContext {
        let access = AccessContext {
            event_index: self.events,
            time_ms: self.started.elapsed().as_secs_f64() * 1000.0,
        };
        self.events += 1;
        access
    }

    fn context(&self, access: AccessContext) -> CacheContext {
        CacheContext {
            access,
            used: self.used,
            capacity: self.capacity,
        }
    }

    fn timed<T>(stats: &mut LiveStats, call: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let result = call();
        stats.policy_ns += start.elapsed().as_nanos() as u64;
        stats.policy_calls += 1;
        result
    }

    /// Metadata for an entry that is not (yet) resident: sizes unknown until it executes.
    fn provisional_meta(task_id: &str, path: &[String]) -> EntryMeta {
        EntryMeta {
            id: EntryId {
                task_id: task_id.to_string(),
                node_id: node_id(path),
            },
            parent: (path.len() > 1).then(|| EntryId {
                task_id: task_id.to_string(),
                node_id: node_id(&path[..path.len() - 1]),
            }),
            path: path.to_vec(),
            depth: path.len() as u64,
            mutates_state: true,
            tool: String::new(),
            cache_entry_bytes: 0,
            value_bytes: 0,
            runtime_ms: None,
            tool_cost_usd: None,
            snapshot: None,
        }
    }

    /// Wraps `ToolCallGraph::find`; returns the server's normal find result.
    pub async fn find(
        &mut self,
        cache: &CacheSharedObject,
        task_id: String,
        path: Vec<String>,
    ) -> (Option<String>, (Option<Vec<String>>, Option<String>)) {
        let tcg = { cache.lock().await.get_tcg(task_id.clone()) };
        let result = {
            let mut tcg = tcg.lock().await;
            let result = tcg.find(path.clone());
            if let Some(id) = &result.1 .1 {
                tcg.increment_sandbox_reference(id);
            }
            result
        };
        if path.is_empty() {
            return result;
        }
        let id = EntryId {
            task_id: task_id.clone(),
            node_id: node_id(&path),
        };
        let meta = match self.residents.get(&id) {
            Some(r) => r.meta.clone(),
            None => Self::provisional_meta(&task_id, &path),
        };
        let outcome = if result.0.is_some() {
            self.stats.result_hits += 1;
            AccessOutcome::ResultHit
        } else if result.1 .1.is_some() {
            self.stats.snapshot_hits += 1;
            AccessOutcome::SnapshotHit
        } else {
            self.stats.misses += 1;
            AccessOutcome::Miss
        };
        self.stats.requests += 1;
        let access = self.next_access();
        let features = self.history.features(&meta, access);
        let policy = &mut self.policy;
        Self::timed(&mut self.stats, || {
            policy.on_access(&meta, &features, outcome, &access)
        });
        self.history.observe(&meta, access);
        result
    }

    /// Wraps `ToolCallGraph::insert` with admission and capacity enforcement.
    /// Returns (value_inserted, sandbox_inserted) like the server's insert.
    #[allow(clippy::too_many_arguments)] // mirrors the server's Insert request fields
    pub async fn insert(
        &mut self,
        cache: &CacheSharedObject,
        task_id: String,
        path: Vec<String>,
        value: Option<String>,
        sandbox_id: Option<String>,
        runtime: u32,
        extra: InsertMeta,
    ) -> InsertOutcome {
        let (value_inserted, sandbox_inserted, want_snapshot) = self
            .insert_inner(cache, task_id, path, value, sandbox_id, runtime, extra)
            .await;
        InsertOutcome {
            value_inserted,
            sandbox_inserted,
            want_snapshot,
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn insert_inner(
        &mut self,
        cache: &CacheSharedObject,
        task_id: String,
        path: Vec<String>,
        value: Option<String>,
        sandbox_id: Option<String>,
        runtime: u32,
        extra: InsertMeta,
    ) -> (bool, bool, bool) {
        if path.is_empty() {
            return (false, false, false);
        }
        self.stats.inserts += 1;
        let tcg = { cache.lock().await.get_tcg(task_id.clone()) };
        let id = EntryId {
            task_id: task_id.clone(),
            node_id: node_id(&path),
        };
        let access = self.next_access();
        let mut guard = tcg.lock().await;
        let parent_ok = walk(&guard.root, &path[..path.len() - 1]).is_some();
        if !parent_ok {
            self.stats.bypassed_missing_parent += 1;
            return (false, false, false);
        }
        let existing = walk(&guard.root, &path).is_some();
        if existing {
            // Merge (e.g. a snapshot attached after the value): re-charge the resident entry.
            let result = guard.insert(path.clone(), value, sandbox_id, runtime, None, false);
            let node = walk(&guard.root, &path).unwrap();
            let new_bytes = node.size_in_bytes as u64;
            let value_bytes = node.value.as_ref().map_or(0, |v| v.len() as u64);
            drop(guard);
            self.stats.merged += 1;
            let combined = self.combined;
            if let Some(resident) = self.residents.get_mut(&id) {
                let before = charge_of(&resident.meta, combined);
                resident.meta.cache_entry_bytes = new_bytes;
                resident.meta.value_bytes = value_bytes;
                if result.1 {
                    resident.meta.snapshot =
                        extra.snapshot.clone().or(resident.meta.snapshot.take());
                }
                if !extra.tool.is_empty() {
                    resident.meta.tool = extra.tool.clone();
                }
                let after = charge_of(&resident.meta, combined);
                let attached = result.1 && resident.meta.snapshot.is_some();
                let meta = resident.meta.clone();
                let ancestors = resident.ancestors.clone(); // includes the entry itself
                for ancestor in ancestors {
                    if let Some(r) = self.residents.get_mut(&ancestor) {
                        r.subtree = add(sub(r.subtree, before), after);
                    }
                }
                self.used = add(sub(self.used, before), after);
                self.stats.peak_bytes = self.stats.peak_bytes.max(self.used.resident_bytes);
                self.stats.peak_snapshot_bytes = self
                    .stats
                    .peak_snapshot_bytes
                    .max(self.used.external_snapshot_bytes);
                if attached {
                    self.stats.snapshots_attached += 1;
                    self.estimator.observe(meta.snapshot.as_ref().unwrap());
                    let context = self.context(access);
                    let policy = &mut self.policy;
                    Self::timed(&mut self.stats, || {
                        policy.on_snapshot_attached(&meta, &context)
                    });
                }
                self.evict_until_fits(cache, access, Some(&id)).await;
            }
            return (result.0, result.1, false);
        }
        // Size of the would-be node, by the server's own formula.
        let mut probe = Node {
            value: value.clone(),
            sandbox_id: sandbox_id.clone(),
            runtime,
            ..Default::default()
        };
        probe.update_size_in_bytes(path.last().unwrap().len() as u32);
        let mut meta = Self::provisional_meta(&task_id, &path);
        meta.cache_entry_bytes = probe.size_in_bytes as u64;
        meta.value_bytes = value.as_ref().map_or(0, |v| v.len() as u64);
        meta.runtime_ms = Some(runtime as f64);
        meta.mutates_state = extra.mutates_state;
        meta.tool = extra.tool.clone();
        meta.snapshot = if sandbox_id.is_some() {
            extra.snapshot.clone()
        } else {
            None
        };
        let charge = charge_of(&meta, self.combined);
        if charge.resident_bytes > self.capacity.resident_bytes
            || charge.external_snapshot_bytes > self.capacity.external_snapshot_bytes
        {
            self.stats.bypassed_oversized += 1;
            return (false, false, false);
        }
        let context = self.context(access);
        let policy = &mut self.policy;
        let decision = Self::timed(&mut self.stats, || {
            policy.admission(&meta, charge, &context)
        });
        if decision == AdmissionDecision::Bypass {
            self.stats.bypassed_by_policy += 1;
            return (false, false, false);
        }
        let result = guard.insert(path.clone(), value, sandbox_id, runtime, None, false);
        drop(guard);
        if !result.0 && !result.1 {
            return (result.0, result.1, false);
        }
        self.stats.admitted += 1;
        // Ancestors from the server's structure (all resident), in root-to-leaf order.
        let ancestors: Vec<EntryId> = (1..=path.len())
            .map(|depth| EntryId {
                task_id: task_id.clone(),
                node_id: node_id(&path[..depth]),
            })
            .collect();
        self.register(meta.clone(), ancestors);
        let context = self.context(access);
        let policy = &mut self.policy;
        Self::timed(&mut self.stats, || policy.on_insert(&meta, &context));
        // Ask for a snapshot of a stateful call's sandbox before the client takes one.
        let want_snapshot = result.0
            && meta.mutates_state
            && meta.snapshot.is_none()
            && match self.rule {
                SnapshotRule::Off => false,
                SnapshotRule::All => true,
                SnapshotRule::Paper => self.estimator.paper(&meta),
                SnapshotRule::Policy => {
                    let policy = &mut self.policy;
                    Self::timed(&mut self.stats, || policy.store_snapshot(&meta, &context))
                }
            };
        self.stats.snapshots_requested += want_snapshot as u64;
        self.evict_until_fits(cache, access, Some(&id)).await;
        // The entry may have been evicted at once; then there is nothing to attach to.
        let want_snapshot = want_snapshot && self.residents.contains_key(&id);
        (result.0, result.1, want_snapshot)
    }

    fn register(&mut self, meta: EntryMeta, ancestors: Vec<EntryId>) {
        let id = meta.id.clone();
        let charge = charge_of(&meta, self.combined);
        self.used = add(self.used, charge);
        self.residents.insert(
            id.clone(),
            Resident {
                meta,
                ancestors: ancestors.clone(),
                affected: Vec::new(),
                subtree: MemoryCharge::default(),
            },
        );
        for ancestor in ancestors {
            if let Some(root) = self.residents.get_mut(&ancestor) {
                if let Err(at) = root.affected.binary_search(&id) {
                    root.affected.insert(at, id.clone());
                }
                root.subtree = add(root.subtree, charge);
            }
        }
        self.stats.peak_bytes = self.stats.peak_bytes.max(self.used.resident_bytes);
        self.stats.peak_snapshot_bytes = self
            .stats
            .peak_snapshot_bytes
            .max(self.used.external_snapshot_bytes);
    }

    fn unregister(&mut self, id: &EntryId) -> Option<Resident> {
        let removed = self.residents.remove(id)?;
        let charge = charge_of(&removed.meta, self.combined);
        self.used = sub(self.used, charge);
        for ancestor in &removed.ancestors {
            if let Some(root) = self.residents.get_mut(ancestor) {
                if let Ok(at) = root.affected.binary_search(id) {
                    root.affected.remove(at);
                }
                root.subtree = sub(root.subtree, charge);
            }
        }
        Some(removed)
    }

    fn over(&self) -> bool {
        self.used.resident_bytes > self.capacity.resident_bytes
            || self.used.external_snapshot_bytes > self.capacity.external_snapshot_bytes
    }

    async fn evict_until_fits(
        &mut self,
        cache: &CacheSharedObject,
        access: AccessContext,
        incoming: Option<&EntryId>,
    ) {
        while self.over() {
            let incoming_meta = incoming
                .and_then(|id| self.residents.get(id))
                .map(|r| r.meta.clone());
            // Offer only actions that free the resource that is over budget.
            let over_resident = self.used.resident_bytes > self.capacity.resident_bytes;
            let over_external =
                self.used.external_snapshot_bytes > self.capacity.external_snapshot_bytes;
            let roots: Vec<&Resident> = self
                .residents
                .values()
                .filter(|r| {
                    (over_resident && r.subtree.resident_bytes > 0)
                        || (over_external && r.subtree.external_snapshot_bytes > 0)
                })
                .collect();
            let features: Vec<AccessFeatures> = roots
                .iter()
                .map(|r| self.history.features(&r.meta, access))
                .collect();
            let candidates: Vec<EvictionCandidate<'_>> = roots
                .iter()
                .zip(&features)
                .map(|(root, features)| EvictionCandidate {
                    root: &root.meta,
                    affected: &root.affected,
                    reclaimable: root.subtree,
                    features,
                })
                .collect();
            let context = CacheContext {
                access,
                used: self.used,
                capacity: self.capacity,
            };
            let start = Instant::now();
            let choice = self
                .policy
                .choose_victim(incoming_meta.as_ref(), &candidates, &context);
            self.stats.policy_ns += start.elapsed().as_nanos() as u64;
            self.stats.policy_calls += 1;
            let Some(victim) = choice.and_then(|i| candidates.get(i)) else {
                // A policy that declines must not wedge the server: fall back to the oldest root.
                tracing::warn!(
                    "policy declined eviction while over capacity; evicting first resident"
                );
                drop(candidates);
                let Some(first) = self.residents.keys().next().cloned() else {
                    return;
                };
                self.remove_subtree(cache, &first, access).await;
                continue;
            };
            let root_id = victim.root.id.clone();
            drop(candidates);
            self.remove_subtree(cache, &root_id, access).await;
        }
    }

    async fn remove_subtree(
        &mut self,
        cache: &CacheSharedObject,
        root: &EntryId,
        access: AccessContext,
    ) {
        let Some(resident) = self.residents.get(root) else {
            return;
        };
        let path = resident.meta.path.clone();
        let mut affected = resident.affected.clone();
        if !affected.contains(root) {
            affected.push(root.clone());
        }
        let handle = { cache.lock().await.peek_tcg(&root.task_id) };
        if let Some(handle) = handle {
            let mut tcg = handle.lock().await;
            if let Some(parent) = walk_mut(&mut tcg.root, &path[..path.len() - 1]) {
                if let Some(removed) = parent.children.remove(path.last().unwrap()) {
                    let mut sandboxes = Vec::new();
                    collect_sandboxes(&removed, &mut sandboxes);
                    let bytes =
                        removed.walk_subtcg(0u64, &mut |acc, n| acc + n.size_in_bytes as u64);
                    let nodes = removed.walk_subtcg(0u32, &mut |acc, _| acc + 1);
                    tcg.number_of_nodes = tcg.number_of_nodes.saturating_sub(nodes);
                    tcg.number_of_sandboxes = tcg
                        .number_of_sandboxes
                        .saturating_sub(sandboxes.len() as u32);
                    tcg.size_in_bytes = tcg.size_in_bytes.saturating_sub(bytes);
                    // Deleted by the client's deletion loop once no rollout references them.
                    tcg.add_reclaimable_sandboxes(&sandboxes);
                    self.stats.evicted_snapshots += sandboxes.len() as u64;
                }
            }
        }
        self.stats.evictions += 1;
        for id in affected {
            if self.unregister(&id).is_some() {
                self.stats.evicted_entries += 1;
                let context = self.context(access);
                let policy = &mut self.policy;
                Self::timed(&mut self.stats, || {
                    policy.on_remove(&id, RemovalReason::Capacity, &context)
                });
            }
        }
    }
}
