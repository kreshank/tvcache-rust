# Admission policies on the Terminal-Bench traces

Short answer: on Terminal-Bench, admission helps a lot. Plain LRU fills the
cache with commands that never run again and saves only 31-58% of the
achievable tool time at 2-5% budgets. The learned filter in front of LRU
raises that to 77-89% (and up to 97% at 25%). At 5-25% budgets, the best policy on both traces is
one with the learned filter. This is the opposite of SQL (`../admission-sql/`).

## Setup

- Traces (Bodong, shared Drive): `terminalbench_easy_temp1/replay` and
  `terminalbench_medium_temp1/replay`. Qwen3-4B, temperature 1.0, 10 epochs of
  8 samples per task, shell commands in a per-task container.

  | | SQL | TB easy | TB medium |
  |---|---|---|---|
  | Commands (events) | 115,744 | 21,189 | 42,617 |
  | Unique entries | 66,332 | 16,587 | 35,662 |
  | Tasks | 653 | 57 | 111 |
  | Tree depth | 1 | up to 32 | up to 57 |
  | Entries requested once | 71.5% | 94.3% | 95.1% |
  | Hit-rate ceiling (infinite cache) | 0.427 | 0.217 | 0.163 |
  | Repeats within 100 / 1000 events | 31% / 84% | 50% / 53% | 41% / 41% |

  Reuse comes in two groups: right away (the 8 samples of a step run the same
  first commands), or thousands of events later, when the task comes back next
  epoch.
- Split by task with `tvcache_learn.split_trace`, seed 0, fractions 0.6/0.1/0.3.
  Easy: train 34 tasks (12,023 events), val 6 (2,996), test 17 (6,170).
  Medium: train 67 (24,912), val 11 (4,877), test 33 (12,828).
- Same pipeline and settings as SQL: budgets are 2/5/10/25% of each split's
  unique entry bytes; the learned filter is a 40-16-1 MLP on `features::rich`
  of the incoming entry, label "requested again within H events", trained on
  `lru --admission=record` rows; H and threshold tuned on val with LRU.
- `saved` is tool time saved divided by the test split's `repeat_tool_time_ms`
  (easy 3,600 s, medium 6,232 s).

## Results on test (unseen tasks)

Saved fraction. "Best without a gate" is the best of lru, lfu, lfu-persistent
and small-belady with always-admit. Full data: `easy.csv`, `medium.csv`.

| Trace | Budget | LRU | Best without a gate | LRU + second | LRU + learned |
|---|---|---|---|---|---|
| easy | 2% (92 KiB) | 0.510 | **0.889** small-belady | 0.829 | 0.797 |
| easy | 5% (228 KiB) | 0.583 | 0.901 small-belady | 0.833 | 0.885 |
| easy | 10% (456 KiB) | 0.712 | 0.921 small-belady | 0.833 | 0.938 |
| easy | 25% (1140 KiB) | 0.893 | 0.945 small-belady | 0.833 | 0.969 |
| medium | 2% (201 KiB) | 0.309 | 0.732 lfu-persistent | 0.713 | **0.772** |
| medium | 5% (502 KiB) | 0.328 | 0.760 small-belady | 0.716 | **0.860** |
| medium | 10% (1004 KiB) | 0.491 | 0.869 small-belady | 0.716 | **0.875** |
| medium | 25% (2509 KiB) | 0.806 | 0.945 small-belady | 0.716 | **0.959** |

The learned filter in front of small-belady scores slightly higher on easy:
0.920, 0.946 and 0.974 at 5/10/25%. On easy at 2% it does not help (0.797).

## What the numbers show (facts)

- LRU with no gate is the weakest policy on both traces. On medium at 2% it
  saves 1,926 s; LRU with the learned filter saves 4,811 s.
- The second-request gate roughly doubles LRU at small budgets, then flattens
  (easy 0.83, medium 0.72): it can never cache the first reuse of an entry.
- At 5-25%, the best policy with the learned filter beats the best ungated
  policy by 0.019-0.029 on easy (small-belady + learned) and 0.006-0.100 on
  medium (LRU + learned); on medium at 2% by 0.040. On easy at 2% it loses
  (0.797 vs 0.889). Tuning picked H = 1000,
  threshold 0.5 there; on test that filter used only 51 of 92 KiB and evicted
  nothing, so it rejected too much. Every other budget tuned to threshold 0.1.
- The classifier has real signal, unlike on SQL. Val BCE against a constant
  base-rate predictor: easy H = 4000, 0.294 vs 0.421; medium H = 1000,
  0.125 vs 0.241; medium H = 16000, 0.180 vs 0.293.
- Rejecting an entry also keeps its whole subtree out: replay never caches a
  node whose parent is not resident (`bypassed_missing_parent`). LRU on medium
  at 10%:

  | Gate | Rejected by gate | Skipped, parent missing | Evictions | Peak KiB | Policy us/request |
  |---|---|---|---|---|---|
  | always | 0 | 0 | 10,649 | 1004 | 726 |
  | second | 2,209 | 8,694 | 0 | 232 | 0.3 |
  | learned | 2,105 | 7,553 | 0 | 756 | 0.6 |

- Gating also makes eviction cheap: far fewer entries are inserted, so far
  fewer evictions run. LRU on medium at 2% and 10%: 105 and 726 us per request
  with no gate, 0.3-3.1 us with either gate. On easy at 10% the learned filter
  still evicts 703 entries and costs 44.5 us, against 294.5 us with no gate.
- small-belady with `protect_incoming = true` scores the same as the shipped
  `false` within 0.001 at every budget.

## Interpretation (not proven)

- The filter wins mostly by keeping whole branches of one-off exploration out
  of the cache. Rejecting one shallow node frees room for its whole subtree.
  The shared first commands of a task, which every sample and epoch reruns,
  are what is worth keeping.
- small-belady is strong without a gate because, like every shipped MLP
  model, it may evict the newcomer at once, which already acts as admission.
- SQL and Terminal-Bench differ because SQL has flat, small, quickly reused
  entries (recency is enough), while Terminal-Bench has deep trees where 95%
  of entries are never requested again.

## Not tested

- Snapshots. Replay is result-only; these traces have 197 GiB (easy) and
  2.0 TiB (medium) of snapshot candidates. Snapshot admission is likely the
  bigger question and is not modeled.
- Split seeds other than 0. Val has only 6 (easy) and 11 (medium) tasks, so
  the tuned H and threshold may be noisy; the easy 2% miss suggests so.
- Whether the live server also refuses to cache a child whose parent is not
  cached. If it does not, gate results would differ there.
- Training on one trace and testing on the other: now done on the full
  traces, see `../admission-full/`.

## Reproduce

```bash
python3.12 -m venv .venv && .venv/bin/pip install torch numpy
cargo build --release --bin replay
P=.venv/bin/python
$P -m tvcache_learn.split_trace TBENCH_EASY/replay runs/tbench-easy-split
$P -m tvcache_learn.split_trace TBENCH_MEDIUM/replay runs/tbench-medium-split
for t in easy medium; do
  $P -m tvcache_learn.admission collect configs/learn/tbench-$t-task-split.json runs/adm-tbench-$t/dumps
  for h in 250 1000 4000 16000; do
    $P -m tvcache_learn.admission train runs/adm-tbench-$t/dumps --horizon $h --out runs/adm-tbench-$t/models/h$h.json
  done
  $P -m tvcache_learn.admission tune configs/learn/tbench-$t-task-split.json runs/adm-tbench-$t/models --out runs/adm-tbench-$t/tuned
  $P -m tvcache_learn.admission evaluate configs/learn/tbench-$t-task-split.json --tuned runs/adm-tbench-$t/tuned --out results/admission-tbench/$t.csv
done
```

`TBENCH_EASY` and `TBENCH_MEDIUM` are the unpacked trace folders. Run times on an 8-core Mac: easy 54 s end to end,
medium 4 min 27 s (collect 2 min 54 s, evaluate 1 min 11 s).
