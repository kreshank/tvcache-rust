//! A CachePolicy, optionally behind an admission gate, deciding for the live server.
//!
//! Follows replay's rules so live and offline numbers compare: a result hit is
//! recorded at `Find`; a miss is recorded when its `Insert` arrives, right before
//! the admission decision, so `Admitted` sees that entry's own access even when
//! other rollouts' requests land in between. Eviction runs on each insert until
//! usage is back under the byte budget.
use crate::{
    engine::{choose_reference, register_resident, resize_resident, unregister_resident, Resident},
    eviction::{ttl_and_watermark, EvictionResult},
    policy::{
        admission::{parse_gate, Admitted},
        from_spec,
        history::ObservedHistory,
        AccessContext, AccessOutcome, AdmissionDecision, CacheContext, CachePolicy, EntryId,
        EntryMeta, MemoryCharge, RemovalReason, SnapshotCost,
    },
    tcg::Node,
    types::CacheSharedObject,
};
use std::{collections::BTreeMap, sync::Arc, time::Instant};
use tokio::sync::Mutex;
use tracing::{error, info};

/// Lock order: this engine, then the cache map (released at once), then one TCG.
pub type LiveEngine = Arc<Mutex<LivePolicy>>;

#[derive(Clone, Debug, Default)]
pub struct LiveStats {
    pub hits: u64,
    pub misses: u64,
    pub bypassed_oversized: u64,
    pub bypassed_missing_parent: u64,
    pub bypassed_by_policy: u64,
    pub evicted_entries: u64,
    pub expired_entries: u64,
    pub policy_calls: u64,
    pub policy_ns: u64,
}

pub struct LivePolicy {
    policy: Box<dyn CachePolicy>,
    history: ObservedHistory,
    residents: BTreeMap<EntryId, Resident>,
    used: u64,
    capacity: u64,
    started: Instant,
    next_event: u64,
    last: AccessContext,
    stats: LiveStats,
}

/// `policy` is lru|lfu|fifo|linear|mlp; `admission` is second|learned:FILE.
pub fn build(
    policy: &str,
    file: Option<&str>,
    admission: Option<&str>,
    capacity: u64,
) -> Result<LivePolicy, String> {
    let mut policy = from_spec(policy, file)?;
    if let Some(spec) = admission {
        if spec.starts_with("record:") {
            return Err("--admission=record is for replay only".into());
        }
        let gate = parse_gate(spec, serde_json::Value::Null)?;
        policy = Box::new(Admitted::new(policy, gate));
    }
    Ok(LivePolicy {
        policy,
        history: ObservedHistory::default(),
        residents: BTreeMap::new(),
        used: 0,
        capacity,
        started: Instant::now(),
        next_event: 0,
        last: AccessContext {
            event_index: 0,
            time_ms: 0.0,
        },
        stats: LiveStats::default(),
    })
}

fn entry_id(task_id: &str, path: &[String]) -> EntryId {
    EntryId {
        task_id: task_id.into(),
        node_id: path.join("\u{1f}"),
    }
}

/// Tool name and statefulness from a client key (`{"tool": ..., "mutates_state": ...}` JSON).
fn tool_of(key: &str) -> (String, bool) {
    match serde_json::from_str::<serde_json::Value>(key) {
        Ok(serde_json::Value::Object(call)) => {
            let tool = call
                .get("tool")
                .or_else(|| call.get("TV_CACHE_TOOL_TYPE"))
                .and_then(|t| t.as_str())
                .unwrap_or(key);
            let mutates = call
                .get("mutates_state")
                .and_then(|m| m.as_bool())
                .unwrap_or(true);
            (tool.into(), mutates)
        }
        _ => (key.into(), true),
    }
}

fn node_at<'a>(mut node: &'a Node, path: &[String]) -> Option<&'a Node> {
    for key in path {
        node = node.children.get(key)?;
    }
    Some(node)
}

fn new_entry(
    task_id: &str,
    path: &[String],
    value: Option<&str>,
    sandbox_id: Option<&str>,
    runtime_ms: u32,
    fork_cost_ms: u32,
) -> EntryMeta {
    let key = path.last().expect("nonempty path");
    // Same charge the graph will record for this node.
    let mut node = Node {
        value: value.map(String::from),
        sandbox_id: sandbox_id.map(String::from),
        ..Node::default()
    };
    node.update_size_in_bytes(key.len() as u32);
    let (tool, mutates_state) = tool_of(key);
    EntryMeta {
        id: entry_id(task_id, path),
        parent: (path.len() > 1).then(|| entry_id(task_id, &path[..path.len() - 1])),
        path: path.to_vec(),
        depth: path.len() as u64,
        mutates_state,
        tool,
        cache_entry_bytes: node.size_in_bytes as u64,
        value_bytes: value.map_or(0, |v| v.len() as u64),
        runtime_ms: Some(runtime_ms as f64),
        tool_cost_usd: None,
        snapshot: sandbox_id.map(|id| SnapshotCost {
            external_bytes: 0,
            handle_bytes: id.len() as u64,
            create_ms: fork_cost_ms as f64,
            restore_ms: fork_cost_ms as f64,
        }),
    }
}

fn timed<T>(stats: &mut LiveStats, call: impl FnOnce() -> T) -> T {
    let started = Instant::now();
    let result = call();
    stats.policy_ns += started.elapsed().as_nanos() as u64;
    stats.policy_calls += 1;
    result
}

impl LivePolicy {
    pub fn used(&self) -> u64 {
        self.used
    }

    pub fn residents(&self) -> usize {
        self.residents.len()
    }

    pub fn stats(&self) -> &LiveStats {
        &self.stats
    }

    fn tick(&mut self) -> AccessContext {
        self.last = AccessContext {
            event_index: self.next_event,
            time_ms: self.started.elapsed().as_secs_f64() * 1000.0,
        };
        self.next_event += 1;
        self.last
    }

    fn context(&self) -> CacheContext {
        CacheContext {
            access: self.last,
            used: MemoryCharge {
                resident_bytes: self.used,
                external_snapshot_bytes: 0,
            },
            capacity: MemoryCharge {
                resident_bytes: self.capacity,
                external_snapshot_bytes: u64::MAX,
            },
        }
    }

    fn record_access(&mut self, entry: &EntryMeta, outcome: AccessOutcome) {
        let access = self.tick();
        let features = self.history.features(entry, access);
        timed(&mut self.stats, || {
            self.policy.on_access(entry, &features, outcome, &access)
        });
        self.history.observe(entry, access);
    }

    /// A `Find` returned this entry's value.
    pub fn hit(&mut self, task_id: &str, path: &[String]) {
        let Some(entry) = self
            .residents
            .get(&entry_id(task_id, path))
            .map(|r| r.meta.clone())
        else {
            return;
        };
        self.stats.hits += 1;
        self.record_access(&entry, AccessOutcome::ResultHit);
    }

    /// Handle an `Insert`; returns the reply `(value_inserted, sandbox_inserted)`.
    #[allow(clippy::too_many_arguments)]
    pub async fn insert(
        &mut self,
        cache: &CacheSharedObject,
        task_id: String,
        path: Vec<String>,
        value: Option<String>,
        sandbox_id: Option<String>,
        runtime: u32,
        ttl: Option<u32>,
        ttl_present: bool,
    ) -> (bool, bool) {
        if path.is_empty() {
            return (false, false);
        }
        let handle = cache.lock().await.get_tcg(task_id.clone());
        let mut tcg = handle.lock().await;
        let id = entry_id(&task_id, &path);
        if node_at(&tcg.root, &path).is_some() {
            // Sandbox attach, value update, or a racing rollout: no new access.
            let result = tcg.insert(path.clone(), value, sandbox_id, runtime, ttl, ttl_present);
            let bytes = node_at(&tcg.root, &path).map_or(0, |n| n.size_in_bytes as u64);
            drop(tcg);
            let Some(old) = self.residents.get(&id).map(|r| r.meta.cache_entry_bytes) else {
                error!(?id, "graph node unknown to the live policy");
                return result;
            };
            resize_resident(&mut self.residents, &id, bytes);
            self.used = self.used - old + bytes;
            let entry = self.residents[&id].meta.clone();
            self.evict_to_fit(cache, &entry).await;
            return result;
        }
        let entry = new_entry(
            &task_id,
            &path,
            value.as_deref(),
            sandbox_id.as_deref(),
            runtime,
            tcg.fork_cost_ema_ms,
        );
        self.stats.misses += 1;
        self.record_access(&entry, AccessOutcome::Miss);
        if entry.cache_entry_bytes > self.capacity {
            self.stats.bypassed_oversized += 1;
            return (false, false);
        }
        if node_at(&tcg.root, &path[..path.len() - 1]).is_none() {
            self.stats.bypassed_missing_parent += 1;
            return (false, false);
        }
        let charge = MemoryCharge {
            resident_bytes: entry.cache_entry_bytes,
            external_snapshot_bytes: 0,
        };
        let context = self.context();
        let decision = timed(&mut self.stats, || {
            self.policy.admission(&entry, charge, &context)
        });
        if decision == AdmissionDecision::Bypass {
            self.stats.bypassed_by_policy += 1;
            return (false, false);
        }
        let result = tcg.insert(path, value, sandbox_id, runtime, ttl, ttl_present);
        drop(tcg);
        self.used += entry.cache_entry_bytes;
        let context = self.context();
        timed(&mut self.stats, || self.policy.on_insert(&entry, &context));
        let ancestors = self.history.ancestors(&entry);
        register_resident(&mut self.residents, entry.clone(), ancestors);
        self.evict_to_fit(cache, &entry).await;
        result
    }

    async fn evict_to_fit(&mut self, cache: &CacheSharedObject, incoming: &EntryMeta) {
        while self.used > self.capacity {
            let context = self.context();
            let chosen = match choose_reference(
                &self.residents,
                &self.history,
                incoming,
                &context,
                self.policy.as_mut(),
                &mut None,
            ) {
                Ok(chosen) => chosen,
                Err(error) => {
                    error!(%error, used = self.used, capacity = self.capacity, "live policy stopped evicting");
                    return;
                }
            };
            self.stats.policy_calls += 1;
            self.stats.policy_ns += chosen.choose_ns;
            let victim = &self.residents[&chosen.id];
            let (path, expected) = (victim.meta.path.clone(), victim.affected.len());
            let handle = cache.lock().await.peek_tcg(&chosen.id.task_id);
            let removed = match handle {
                Some(handle) => ttl_and_watermark::remove_subtree(&mut *handle.lock().await, &path),
                None => None,
            };
            if removed.as_ref().map(|r| r.nodes_removed as usize) != Some(expected) {
                error!(id = ?chosen.id, expected, "graph and live policy disagree on the evicted subtree");
            }
            self.stats.evicted_entries += self.forget(&chosen.id, RemovalReason::Capacity) as u64;
        }
    }

    /// Drop a removed subtree root and its resident descendants; returns how many.
    fn forget(&mut self, root: &EntryId, reason: RemovalReason) -> usize {
        let Some(victim) = self.residents.get(root) else {
            return 0;
        };
        let (affected, bytes) = (victim.affected.clone(), victim.subtree_bytes);
        self.used -= bytes;
        let context = self.context();
        for id in &affected {
            unregister_resident(&mut self.residents, id);
            timed(&mut self.stats, || {
                self.policy.on_remove(id, reason, &context)
            });
        }
        affected.len()
    }

    /// Match the engine to a node whose size changed outside `insert` (a sandbox marked evicted).
    pub async fn sync_size(&mut self, cache: &CacheSharedObject, task_id: &str, path: &[String]) {
        let Some(handle) = cache.lock().await.peek_tcg(task_id) else {
            return;
        };
        let bytes = node_at(&handle.lock().await.root, path).map(|n| n.size_in_bytes as u64);
        let id = entry_id(task_id, path);
        if let (Some(bytes), Some(old)) = (
            bytes,
            self.residents.get(&id).map(|r| r.meta.cache_entry_bytes),
        ) {
            resize_resident(&mut self.residents, &id, bytes);
            self.used = self.used - old + bytes;
        }
    }

    /// TTL pass: remove expired subtrees from every graph and forget them.
    pub async fn expire(&mut self, cache: &CacheSharedObject) -> EvictionResult {
        let entries = cache.lock().await.entries_snapshot();
        let mut total = EvictionResult::default();
        for (task_id, tcg) in entries {
            let (result, roots) = ttl_and_watermark::prune_expired(&mut *tcg.lock().await);
            total.update(result);
            for path in roots {
                self.stats.expired_entries +=
                    self.forget(&entry_id(&task_id, &path), RemovalReason::Expired) as u64;
            }
        }
        total
    }

    pub fn log_summary(&self) {
        let s = &self.stats;
        info!(
            policy = self.policy.name(),
            used_bytes = self.used,
            capacity_bytes = self.capacity,
            residents = self.residents.len(),
            hits = s.hits,
            misses = s.misses,
            bypassed_by_policy = s.bypassed_by_policy,
            bypassed_missing_parent = s.bypassed_missing_parent,
            bypassed_oversized = s.bypassed_oversized,
            evicted_entries = s.evicted_entries,
            expired_entries = s.expired_entries,
            policy_us_per_call = s.policy_ns as f64 / s.policy_calls.max(1) as f64 / 1000.0,
            "live policy"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::tool_of;

    #[test]
    fn tool_comes_from_client_key_json() {
        let key = r#"{"arguments":{"keystrokes":"ls\n"},"mutates_state":true,"tool":"terminal"}"#;
        assert_eq!(tool_of(key), ("terminal".into(), true));
        let sql = r#"{"arguments":{"sql":"SELECT 1"},"mutates_state":false,"tool":"sql"}"#;
        assert_eq!(tool_of(sql), ("sql".into(), false));
        assert_eq!(
            tool_of(r#"{"TV_CACHE_TOOL_TYPE":"TESTING TOOL"}"#).0,
            "TESTING TOOL"
        );
        assert_eq!(tool_of("git status"), ("git status".into(), true));
    }
}
