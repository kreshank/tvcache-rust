# Admission policies: second-request baseline and learned reuse filter

Status: approved 2026-12-04. Owner: James (Part 3).

## Context

Every policy today (lru, lfu, fifo, linear, mlp) admits any entry that fits (`policy::admit_if_fits`). Nobody has built an admission policy, and it is half of the project's topic.

The first real trace, SkyRL-SQL `skysql_temp1` (Bodong, shared Drive), makes admission the main opportunity:
- 115,744 SQL calls, 66,332 unique entries, 653 tasks, 32 MiB of entries. All depth 1, read-only, no snapshots.
- 71.5% of entries are requested once and never again, yet every policy caches them.
- Infinite-cache hit rate 0.427. At 1 MiB, lfu-persistent gets 0.107.
- "Cache on second request" caps the hit rate at 0.264, because most reused entries are requested exactly twice. A useful filter must predict reuse, not only count it.

Existing learned eviction models (`results/learned-1g-val/models/*.json`) all have `protect_incoming = false`, so they already evict some newcomers immediately: a hidden form of admission.

Goal: two admission policies that work in front of any eviction policy, a learned one trained and tested on separate tasks of the SQL trace, and a comparison against always-admit.

Decisions:
- Build the learned reuse filter and the second-request baseline. Not TinyLFU compare-with-victim.
- Split the SQL trace by task (seeded), test on unseen tasks.

## Design

### 1. Admission wrapper (`src/policy/admission.rs`, new)

`Admitted { inner: Box<dyn CachePolicy>, gate: Gate, name: String }` implements `CachePolicy`:
- Every callback goes to `inner` unchanged. `admission` returns `Bypass` if `inner.admission` does, else the gate's decision.
- `on_access` stores the current entry's id and `AccessFeatures`, so `admission` (same event) can use them.
- `name` is `"<inner>+<gate>"`, for example `lru+second`. `parameters` records the inner policy's parameters plus the gate's.

Gates (Strategy pattern, one enum):
- `Second`: admit if `access_count_before >= 1`. History persists across evictions, so a re-request after eviction is admitted.
- `Learned(AdmissionModel)`: admit if `sigmoid(model.forward(x)) >= threshold`.
- `Record(writer)`: always admit, write one training row per admission call.

Features: the existing `features::rich` (40), computed on a one-entry candidate built from the incoming entry (`root` = entry, `affected` = its id, `reclaimable` = its bytes, `features` = its access features). No new feature code. Task-level activity features are added only if the first results show the filter lacks signal.

Model file:
```json
{"format": "tvcache-admission-v1", "threshold": 0.5, "horizon": 1000, "model": { "format": "tvcache-mlp-v1", ... }}
```
Reuses `MlpModel` (validation, forward pass) from `src/policy/mlp.rs`. The model's `features` must be `rich` and `output` must be `score` (a logit). One file per budget, since the threshold is tuned per budget.

Dump row (`Record`), JSONL with a header line in the same style as `candidates.rs`:
```json
{"event_index": 42, "node_id": "...", "task_id": "...", "entry_bytes": 445, "capacity_bytes": 1048576, "x": [ ...40 floats ]}
```
Header: `{"format": "tvcache-admissions-v1", "feature_names": RICH_NAMES, "trace_dir", "capacity_bytes", "behavior_policy"}`.

Replay CLI (`src/bin/replay.rs`): new `--admission=second|learned:FILE|record:FILE`, which wraps every policy the run builds. Without the flag, output is byte-identical to today. With `original` mode the flag is an error (no policy to wrap).

### 2. Task split (`tvcache_learn/split_trace.py`, new)

`python -m tvcache_learn.split_trace SRC OUT --fractions 0.6 0.1 0.3 --seed 0`
- Shuffle task ids with the seed and assign them to train, val and test in those proportions.
- For each split, keep that split's events in original order, renumber `event_index` from 0, keep `time_ms`, and drop each event's stored history `features` (they depend on numbering; the Rust replay recomputes them, and `tvcache_eval` only checks fields that are present). `AccessRecord.features` gets `#[serde(default)]` so events without it load. Rewrite each node's `first_seen_event`. (`tracegen.History` was considered and rejected: it rounds timings to 6 decimals, which fails the evaluator's exact check.)
- Write `nodes.jsonl`, `events.jsonl`, `manifest.json` (source run, seed, fractions, task lists) and `summary.json` (the stats `tvcache_eval.trace` computes, including `unique_cache_entry_bytes` and `repeat_tool_time_ms`).
- Validate each output with `tvcache_eval.trace.load_trace`, and fail on error.

Outputs go under `runs/sql-split/{train,val,test}` (not committed; the source trace is 135 MB). `configs/learn/sql-task-split.json` lists them with `budget_fractions: [0.02, 0.05, 0.10, 0.25]`.

Budgets in KiB: the replay CLI takes whole MiB, and the sub-traces are small (test is about 9.6 MiB), so 2-10% would all round to 1 MiB. The replay CLI's capacity argument also accepts `NKiB`; the library gets `replay_bytes(.., capacity_bytes, ..)`, with `replay_observed(.., capacity_mib, ..)` kept as a wrapper. The original enforcer still requires whole MiB and errors otherwise. Admission tooling converts fractions to KiB (`max(1, ceil(f * unique_bytes / 1024))`).

### 3. Training (`tvcache_learn/admission.py`, new)

Subcommands, all reusing existing helpers:
- `collect SPLIT OUT`: replay each train and val sub-trace with `lru --admission=record:FILE` at each budget (`common.run_replay`, `common.load_split`).
- `train DATA --horizon H --out MODEL.json`: label each row with "requested again within H events" using `dataset.trace_index` and `bisect` (same rule as `dataset.read_dump`, censored rows count as not reused). Model from `train.make_model` (preset `small`, rich features), standardization from train rows, BCE loss, epochs chosen by val loss, export with `train.export` wrapped in the admission format.
- `tune SPLIT MODELS --out DIR`: for each budget, replay the val sub-trace with each (H, threshold) pair, H in {250, 1000, 4000, 16000}, threshold in {0.1, 0.2, ..., 0.9}, eviction policy lru. Keep the pair with the most gross tool time saved. Write `DIR/f<fraction>.json` per budget fraction (keyed by fraction because the same fraction is a different size on val and test). The same file is used in front of every eviction policy at that fraction.

### 4. Evaluation

`python -m tvcache_learn.admission evaluate SPLIT --tuned DIR --out CSV`, a fourth subcommand. Bodong's `tvcache_learn.evaluate` stays unchanged: it works in whole MiB and scores net metrics, which equal gross on SQL (no snapshots). Metrics come from the replay report.

Matrix on the test sub-trace at the four budgets:
- Eviction: lru, lfu, lfu-persistent (`linear:configs/lfu-persistent.json`), small-belady.
- Admission: always, second, learned (the tuned file for that budget).
- Also small-belady with `protect_incoming = true` (a copy of the model file with only that field changed, no retraining), to measure its hidden admission effect.

Metrics: hit rate, tool time saved as a fraction of `repeat_tool_time_ms`, bypass count, policy ns per request. Output `results/admission-sql/summary.csv` and `results/admission-sql/README.md`.

### 5. Out of scope

TinyLFU, task-level features (unless needed), Terminal-Bench (rerun the same pipeline once its traces arrive), server wiring (separate spec; the wrapper is a `CachePolicy`, so it carries over).

## Prerequisites

- Python env with torch and numpy: `python3.12 -m venv .venv && .venv/bin/pip install torch numpy` (as in `docs/learned-policies.md`).
- Replay speed at tight budgets: a full-trace 1 MiB run of all five policies takes over 10 minutes, because each eviction rebuilds every candidate. Sub-traces are smaller and admission cuts inserts. If tuning is still too slow, run budgets in parallel and report times; do not change engine behavior.

## Verification

Rust (`cargo test`):
- `Admitted` forwards `on_access`, `on_insert`, `choose_victim`, `on_remove` (a recording inner policy sees every call).
- `Second` bypasses an entry's first request and admits its second, including after an eviction.
- `Learned` with a hand-built one-layer model admits exactly when the probability meets the threshold; a model file with wrong format, features or output is rejected.
- Gated replays on the synthetic traces pass `check_decisions`; `bypassed_by_policy` matches the gate's bypasses.
- Replay without `--admission` is byte-identical to before (decision logs on the four synthetic traces).

Python:
- `split_trace` on `data/synthetic/balanced`: every output validates with `tvcache_eval`, tasks are disjoint and cover the source, event counts add up.
- Admission labels on a hand-made five-event trace match hand-computed values, including censored rows.

End to end: the pipeline runs on the SQL split, and the test table is written with every cell filled.
