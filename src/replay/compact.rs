//! Incrementally maintained inputs for the benchmark's basic MLP scorer.
use super::*;
use crate::policy::{
    features::{self, FeatureSet},
    history::ObservedHistory,
    mlp::{MlpModel, Output},
};
use std::collections::HashMap;
#[cfg(feature = "cuda-replay")]
use super::cuda::{Gpu, Update};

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
    #[cfg(feature = "cuda-replay")]
    gpu: Option<Gpu>,
    #[cfg(feature = "cuda-replay")]
    dirty: Option<BTreeSet<usize>>,
    #[cfg(feature = "cuda-replay")]
    updates: Vec<Update>,
    pub gpu_error: Option<String>,
    pub gpu_budget_bytes: Option<u64>,
    pub gpu_budget_fallbacks: u64,
    pub gpu_peak_device_bytes: u64,
}

impl CompactCandidates {
    pub fn new(catalog: &TraceCatalog, model: MlpModel, backend: ReplayBackend,
               gpu_budget_bytes: Option<u64>) -> io::Result<Self> {
        if model.features != FeatureSet::Basic
            || model.output != Output::Score
            || model.protect_incoming
            || model.max_candidates.is_some()
        {
            return Err(invalid("compact replay requires a basic, uncapped score MLP without incoming-entry protection"));
        }
        #[cfg(not(feature = "cuda-replay"))]
        if backend.is_gpu() {
            return Err(invalid("build replay with --features cuda-replay to select a GPU backend"));
        }
        #[cfg(feature = "cuda-replay")]
        let gpu = if backend.is_gpu() { Gpu::new(&model, gpu_budget_bytes)? } else { None };
        #[cfg(feature = "cuda-replay")]
        let gpu_peak_device_bytes = gpu.as_ref().map_or(0, Gpu::peak_device_bytes);
        let ids = catalog.sorted_ids();
        let ranks = ids.iter().enumerate().map(|(i, id)| (id.clone(), i as u64)).collect();
        Ok(Self {
            model, ids, ranks, slots: HashMap::new(), rows: Vec::new(),
            #[cfg(feature = "cuda-replay")]
            gpu,
            #[cfg(feature = "cuda-replay")]
            dirty: (backend == ReplayBackend::GpuResident && gpu_peak_device_bytes != 0).then(BTreeSet::new),
            #[cfg(feature = "cuda-replay")]
            updates: Vec::new(),
            gpu_error: None,
            gpu_budget_bytes,
            gpu_budget_fallbacks: 0,
            #[cfg(feature = "cuda-replay")]
            gpu_peak_device_bytes,
            #[cfg(not(feature = "cuda-replay"))]
            gpu_peak_device_bytes: 0,
        })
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
        #[cfg(feature = "cuda-replay")]
        if let Some(dirty) = &mut self.dirty {
            dirty.insert(slot);
        }
    }

    pub fn remove(&mut self, id: &EntryId) {
        let slot = self.slots.remove(&self.ranks[id]).expect("resident has a row");
        self.rows.swap_remove(slot);
        if let Some(moved) = self.rows.get(slot) {
            self.slots.insert(moved.rank, slot);
            #[cfg(feature = "cuda-replay")]
            if let Some(dirty) = &mut self.dirty {
                dirty.insert(slot);
            }
        }
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn choose(&mut self, event: u64) -> Option<(&EntryId, Option<GpuTiming>)> {
        #[cfg(feature = "cuda-replay")]
        if let Some(gpu) = &mut self.gpu {
            let updates = self.dirty.as_ref().map(|dirty| {
                self.updates.clear();
                self.updates.extend(dirty.iter().filter_map(|&slot| {
                    self.rows.get(slot).map(|&row| Update { slot: slot as u64, row })
                }));
                self.updates.as_slice()
            });
            let selected = gpu.choose(&self.rows, updates, event);
            self.gpu_peak_device_bytes = self.gpu_peak_device_bytes.max(gpu.peak_device_bytes());
            match selected {
                Ok(Some((rank, timing))) if self.slots.contains_key(&rank) => {
                    if let Some(dirty) = &mut self.dirty {
                        dirty.clear();
                    }
                    return Some((&self.ids[rank as usize], Some(timing)));
                }
                Ok(None) => self.gpu_budget_fallbacks += 1,
                Ok(Some(_)) => self.gpu_error = Some("CUDA selected a nonresident rank".into()),
                Err(error) => self.gpu_error = Some(error.to_string()),
            }
            if self.gpu_error.is_some() {
                self.gpu = None;
                self.dirty = None;
            }
        } else if self.gpu_budget_bytes.is_some() && self.gpu_error.is_none() {
            self.gpu_budget_fallbacks += 1;
        }
        self.rows.iter()
            .map(|row| (row.score(&self.model, event), row.rank))
            .min_by(|(a, rank_a), (b, rank_b)| a.total_cmp(b).then_with(|| rank_a.cmp(rank_b)))
            .map(|(_, rank)| (&self.ids[rank as usize], None))
    }
}
