//! Incrementally maintained inputs for the benchmark's basic MLP scorer.
use super::*;
use crate::policy::{
    features::{self, FeatureSet},
    history::ObservedHistory,
    mlp::{MlpModel, Output},
};
use std::collections::HashMap;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct CandidateRow {
    pub features: [f64; 9],
    pub last_access: u64,
    pub last_subtree_access: u64,
    pub rank: u64,
}

impl CandidateRow {
    fn score(self, model: &MlpModel, event: u64) -> f64 {
        let mut features = self.features;
        features[1] = features::recency(Some(event - self.last_access));
        features[8] = features::recency(Some(event - self.last_subtree_access));
        model.forward(&features)
    }
}

pub(super) struct CompactCandidates {
    model: MlpModel,
    ids: Vec<EntryId>,
    ranks: HashMap<EntryId, u64>,
    slots: HashMap<u64, usize>,
    rows: Vec<CandidateRow>,
}

impl CompactCandidates {
    pub fn new(catalog: &TraceCatalog, model: MlpModel) -> io::Result<Self> {
        if model.features != FeatureSet::Basic
            || model.output != Output::Score
            || model.protect_incoming
            || model.max_candidates.is_some()
        {
            return Err(invalid("compact replay requires a basic, uncapped score MLP without incoming-entry protection"));
        }
        let ids = catalog.sorted_ids();
        let ranks = ids.iter().enumerate().map(|(i, id)| (id.clone(), i as u64)).collect();
        Ok(Self { model, ids, ranks, slots: HashMap::new(), rows: Vec::new() })
    }

    pub fn refresh(
        &mut self,
        root: &Resident,
        history: &ObservedHistory,
        access: AccessContext,
    ) {
        let observed = history.features(&root.meta, access);
        let mut features = features::basic(&EvictionCandidate {
            root: &root.meta,
            affected: &root.affected,
            reclaimable: MemoryCharge {
                resident_bytes: root.subtree_bytes,
                external_snapshot_bytes: 0,
            },
            features: &observed,
        });
        // Ages are computed at selection time, so unrelated rows stay current.
        features[1] = 0.0;
        features[8] = 0.0;
        let rank = self.ranks[&root.meta.id];
        let row = CandidateRow {
            features,
            last_access: observed.last_access_index.expect("resident was observed"),
            last_subtree_access: access.event_index
                - observed.events_since_subtree_access.expect("resident subtree was observed"),
            rank,
        };
        let slot = *self.slots.entry(rank).or_insert(self.rows.len());
        if slot == self.rows.len() {
            self.rows.push(row);
        } else {
            self.rows[slot] = row;
        }
    }

    pub fn remove(&mut self, id: &EntryId) {
        let slot = self.slots.remove(&self.ranks[id]).expect("resident has a row");
        self.rows.swap_remove(slot);
        if let Some(moved) = self.rows.get(slot) {
            self.slots.insert(moved.rank, slot);
        }
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn choose(&self, event: u64) -> Option<&EntryId> {
        self.rows.iter()
            .map(|row| (row.score(&self.model, event), row.rank))
            .min_by(|(a, rank_a), (b, rank_b)| a.total_cmp(b).then_with(|| rank_a.cmp(rank_b)))
            .map(|(_, rank)| &self.ids[rank as usize])
    }
}
