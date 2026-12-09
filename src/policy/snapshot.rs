//! Which admitted entries also keep their sandbox snapshot.
//!
//! A snapshot is charged against the same budget as results (combined budget).
//! The decision is made when the entry is first executed, which is the only time
//! its sandbox state exists for free. Costs are estimated from snapshots created
//! so far, never from the entry's own measured cost, so the same rule can run on
//! a live server before the snapshot is taken.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotRule {
    /// Result-only replay: snapshot candidates are never stored or charged.
    Off,
    /// Keep the snapshot of every admitted stateful entry that fits.
    All,
    /// The paper's rule (Section 3.3): keep it when the call's runtime exceeds
    /// the snapshot overhead (create + restore).
    Paper,
    /// Ask the policy (`CachePolicy::store_snapshot`).
    Policy,
}

impl SnapshotRule {
    pub fn parse(text: &str) -> Result<Self, String> {
        match text {
            "off" => Ok(Self::Off),
            "all" => Ok(Self::All),
            "paper" => Ok(Self::Paper),
            "policy" => Ok(Self::Policy),
            _ => Err(format!(
                "unknown snapshot rule {text:?}: off|all|paper|policy"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::All => "all",
            Self::Paper => "paper",
            Self::Policy => "policy",
        }
    }
}

/// Running mean of the create and restore cost of snapshots taken so far.
/// Starts from a prior worth `PRIOR_WEIGHT` observations.
#[derive(Clone, Debug)]
pub struct SnapshotEstimator {
    create_sum: f64,
    restore_sum: f64,
    count: f64,
}

pub const PRIOR_CREATE_MS: f64 = 2000.0;
pub const PRIOR_RESTORE_MS: f64 = 4000.0;
const PRIOR_WEIGHT: f64 = 4.0;

impl Default for SnapshotEstimator {
    fn default() -> Self {
        Self {
            create_sum: PRIOR_CREATE_MS * PRIOR_WEIGHT,
            restore_sum: PRIOR_RESTORE_MS * PRIOR_WEIGHT,
            count: PRIOR_WEIGHT,
        }
    }
}

impl SnapshotEstimator {
    pub fn create_ms(&self) -> f64 {
        self.create_sum / self.count
    }

    pub fn restore_ms(&self) -> f64 {
        self.restore_sum / self.count
    }

    /// Record a snapshot that was actually taken.
    pub fn observe(&mut self, cost: &SnapshotCost) {
        self.create_sum += cost.create_ms;
        self.restore_sum += cost.restore_ms;
        self.count += 1.0;
    }

    /// Paper rule: runtime > estimated create + restore.
    pub fn paper(&self, entry: &EntryMeta) -> bool {
        entry.runtime_ms.unwrap_or(0.0) > self.create_ms() + self.restore_ms()
    }
}

/// Snapshots above this size are never stored (the server's node size is u32).
pub const MAX_SNAPSHOT_CHARGE: u64 = u32::MAX as u64;

/// Resident charge of an entry: with its snapshot, or the result alone (the
/// snapshot handle is dropped). Matches `tvcache_eval.evaluator.entry_sizes`.
pub fn charge(entry: &EntryMeta, store: bool) -> u64 {
    match &entry.snapshot {
        Some(s) if store => entry.cache_entry_bytes + s.external_bytes,
        Some(s) => entry.cache_entry_bytes - s.handle_bytes,
        None => entry.cache_entry_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(runtime: f64, snapshot: Option<SnapshotCost>) -> EntryMeta {
        EntryMeta {
            id: EntryId {
                task_id: "t".into(),
                node_id: "n".into(),
            },
            parent: None,
            path: vec!["k".into()],
            depth: 1,
            mutates_state: true,
            tool: "t".into(),
            cache_entry_bytes: 100,
            value_bytes: 10,
            runtime_ms: Some(runtime),
            tool_cost_usd: None,
            snapshot,
        }
    }

    #[test]
    fn charges_match_the_evaluator() {
        let s = SnapshotCost {
            external_bytes: 1000,
            handle_bytes: 64,
            create_ms: 1.0,
            restore_ms: 2.0,
        };
        let e = entry(1.0, Some(s));
        assert_eq!(charge(&e, true), 1100);
        assert_eq!(charge(&e, false), 36);
        assert_eq!(charge(&entry(1.0, None), false), 100);
    }

    #[test]
    fn paper_rule_uses_running_estimates() {
        let mut est = SnapshotEstimator::default();
        assert!(!est.paper(&entry(5999.0, None)));
        assert!(est.paper(&entry(6001.0, None)));
        for _ in 0..100 {
            est.observe(&SnapshotCost {
                external_bytes: 0,
                handle_bytes: 0,
                create_ms: 100.0,
                restore_ms: 100.0,
            });
        }
        assert!(est.create_ms() < 200.0);
        assert!(est.paper(&entry(1000.0, None)));
    }
}
