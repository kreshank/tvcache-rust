//! Residency tracking and reference victim choice, shared by replay and the live server.
use crate::policy::{
    history::ObservedHistory, CacheContext, CachePolicy, EntryId, EntryMeta, EvictionCandidate,
    MemoryCharge,
};
use std::{collections::BTreeMap, io, time::Instant};

pub struct Resident {
    pub meta: EntryMeta,
    pub ancestors: Vec<EntryId>,
    pub affected: Vec<EntryId>,
    pub subtree_bytes: u64,
}

/// Maintain exactly the sorted subtree membership previously rebuilt per victim.
pub fn register_resident(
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

pub fn unregister_resident(residents: &mut BTreeMap<EntryId, Resident>, id: &EntryId) {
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

/// Change a resident's size in place (a sandbox attached or dropped, a value replaced).
pub fn resize_resident(residents: &mut BTreeMap<EntryId, Resident>, id: &EntryId, bytes: u64) {
    let resident = residents
        .get_mut(id)
        .expect("resized entry must be resident");
    let old = resident.meta.cache_entry_bytes;
    resident.meta.cache_entry_bytes = bytes;
    resident.subtree_bytes = resident.subtree_bytes - old + bytes;
    for ancestor in resident.ancestors.clone() {
        if ancestor != *id {
            if let Some(root) = residents.get_mut(&ancestor) {
                root.subtree_bytes = root.subtree_bytes - old + bytes;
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

pub struct Chosen {
    pub id: EntryId,
    pub candidates: usize,
    pub build_ns: u64,
    pub choose_ns: u64,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Every resident subtree is a candidate; the policy picks one.
pub(crate) fn choose_reference(
    residents: &BTreeMap<EntryId, Resident>,
    history: &ObservedHistory,
    incoming: &EntryMeta,
    context: &CacheContext,
    policy: &mut dyn CachePolicy,
    observer: &mut Option<&mut dyn EvictionObserver>,
) -> io::Result<Chosen> {
    let started = Instant::now();
    let roots: Vec<_> = residents.values().collect();
    let features: Vec<_> = roots
        .iter()
        .map(|r| history.features(&r.meta, context.access))
        .collect();
    let candidates: Vec<_> = roots
        .iter()
        .zip(&features)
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
    let build_ns = started.elapsed().as_nanos() as u64;
    let choose_started = Instant::now();
    let index = policy.choose_victim(Some(incoming), &candidates, context);
    let choose_ns = choose_started.elapsed().as_nanos() as u64;
    let index = index.ok_or_else(|| invalid("policy declined eviction while over capacity"))?;
    let candidate = candidates
        .get(index)
        .ok_or_else(|| invalid("invalid victim index"))?;
    if let Some(observer) = observer {
        observer.observe(context, incoming, &candidates, index)?;
    }
    Ok(Chosen {
        id: candidate.root.id.clone(),
        candidates: candidates.len(),
        build_ns,
        choose_ns,
    })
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
