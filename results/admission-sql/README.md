# Admission policies on the SkyRL-SQL trace

Short answer: on SQL, admission does not help. LRU with no gate already saves
87-95% of the tool time that any cache could save, even at 2% of the bytes.
The second-request gate cuts savings roughly in half. The learned filter,
after tuning, admits almost everything and ties with always-admit.

## Setup

- Trace: SkyRL-SQL `skysql_temp1/replay` (Bodong, shared Drive). 115,744 SQL
  calls, 66,332 unique entries, 653 tasks, 32 MiB of entries.
- Split by task with `tvcache_learn.split_trace`, seed 0, fractions 0.6/0.1/0.3:
  train 392 tasks (68,901 events, 18.67 MiB), val 65 tasks (11,908 events,
  3.44 MiB), test 196 tasks (34,935 events, 10.05 MiB). Events keep their
  original order inside each split.
- Budgets are fractions of each split's unique entry bytes. On test:
  2% = 206 KiB, 5% = 515 KiB, 10% = 1029 KiB, 25% = 2573 KiB.
- Learned filter: a 40-16-1 MLP on `features::rich` for the incoming entry,
  label "requested again within H events", trained on rows from
  `lru --admission=record` over train at all four budgets. H and threshold
  were tuned on val with LRU (H in 250/1000/4000/16000, threshold 0.1-0.9,
  objective: tool time saved).
- `saved` below is tool time saved divided by the test split's
  `repeat_tool_time_ms` (57.9 s), which is what an infinite cache saves.

## Results on test (unseen tasks)

Saved fraction (hit rate in brackets). Full data: `summary.csv`.

| Budget | Eviction | always | second | learned |
|---|---|---|---|---|
| 2% | lru | **0.874** (0.364) | 0.466 (0.234) | 0.873 (0.363) |
| 2% | lfu | 0.153 (0.088) | 0.165 (0.090) | 0.142 (0.080) |
| 2% | lfu-persistent | 0.187 (0.099) | 0.177 (0.093) | 0.187 (0.099) |
| 2% | small-belady | 0.362 (0.187) | 0.336 (0.172) | 0.362 (0.187) |
| 5% | lru | **0.880** (0.367) | 0.496 (0.251) | 0.880 (0.366) |
| 5% | lfu | 0.243 (0.133) | 0.246 (0.130) | 0.237 (0.127) |
| 5% | lfu-persistent | 0.287 (0.149) | 0.266 (0.137) | 0.287 (0.149) |
| 5% | small-belady | 0.528 (0.273) | 0.435 (0.222) | 0.528 (0.273) |
| 10% | lru | **0.898** (0.376) | 0.520 (0.264) | 0.898 (0.375) |
| 10% | lfu | 0.378 (0.200) | 0.376 (0.195) | 0.376 (0.199) |
| 10% | lfu-persistent | 0.445 (0.227) | 0.396 (0.200) | 0.445 (0.227) |
| 10% | small-belady | 0.891 (0.375) | 0.519 (0.264) | 0.892 (0.374) |
| 25% | lru | 0.950 (0.405) | 0.534 (0.272) | 0.948 (0.403) |
| 25% | lfu | 0.908 (0.385) | 0.534 (0.272) | 0.907 (0.383) |
| 25% | lfu-persistent | 0.659 (0.340) | 0.530 (0.270) | 0.659 (0.340) |
| 25% | small-belady | **0.951** (0.405) | 0.534 (0.272) | 0.950 (0.404) |

small-belady with `protect_incoming = true` (same weights, always admit):
0.373, 0.533, 0.892, 0.951 at 2/5/10/25%, against 0.362, 0.528, 0.891, 0.951
with the shipped `false`.

## What the numbers show (facts)

- LRU is the best policy at every budget up to 10%, and ties small-belady at 25%.
- The second-request gate bypasses all 19,780 first requests. With LRU it
  lowers savings from 0.874 to 0.466 at 2% and from 0.950 to 0.534 at 25%.
  With LFU at 2-5% it is slightly better than always-admit (0.165 vs 0.153).
- Tuning chose H = 4000, threshold 0.1 at every budget. That filter bypasses
  422-872 of 34,935 requests on test. Every learned cell is within 0.011 of
  always-admit.
- On val, LRU with no gate saved 124.0 s at 71 KiB and 125.4 s at 881 KiB:
  a 12x larger budget gains 1%.
- The full unsplit trace agrees: at 1 MiB, LRU and FIFO save 334.3 s of the
  370 s maximum, LFU 73.7 s, lfu-persistent 71.9 s.
- Reuse comes soon. On test, 77% of repeat requests come within 100 events of
  the previous request for the same entry, 84% within 1000 (full trace: 31%
  and 84%).
- The classifier has little signal. Val BCE (binary cross-entropy loss) is
  0.528-0.597 across H. A model that always predicts the base rate scores
  about 0.55-0.62 at those rates.
- Protecting the incoming entry raises small-belady by 0.011 at 2%, 0.005 at
  5%, and almost nothing at 10-25%.

## Interpretation (not proven)

- SQL reuse happens within a task's burst of calls, so a few hundred recent
  entries cover most of it. Recency (LRU, FIFO) fits that well. Frequency
  (LFU, lfu-persistent) keeps old tasks' entries after their burst ends.
- The plan assumed admission was the main opportunity because lfu-persistent
  scored only 0.107 hit rate at 1 MiB. That gap came from the eviction policy,
  not from one-time entries. LRU leaves only 5-13% of savings on the table, so
  no admission filter can gain much here.
- The second-request gate hurts because it throws away the first reuse of
  every entry, and most reuse comes soon after the first request.

## Not tested

- Terminal-Bench traces (deeper trees, snapshots, larger entries). Admission
  may matter more there. Rerun the same commands once they land.
- Other split seeds, and budgets below 2%.
- Task-level features for the classifier.
- Tuning against eviction policies other than LRU. The same tuned file was
  used in front of all four.

## Reproduce

```bash
python3.12 -m venv .venv && .venv/bin/pip install torch numpy
cargo build --release --bin replay
P=.venv/bin/python
$P -m tvcache_learn.split_trace SKYSQL/replay runs/sql-split
$P -m tvcache_learn.admission collect configs/learn/sql-task-split.json runs/adm/dumps
for h in 250 1000 4000 16000; do $P -m tvcache_learn.admission train runs/adm/dumps --horizon $h --out runs/adm/models/h$h.json; done
$P -m tvcache_learn.admission tune configs/learn/sql-task-split.json runs/adm/models --out runs/adm/tuned
$P -m tvcache_learn.admission evaluate configs/learn/sql-task-split.json --tuned runs/adm/tuned --out results/admission-sql/summary.csv
```

Run times on an 8-core Mac, with three unrelated replays also running:
split 9 s, collect 7 min 32 s, train 6-10 s per horizon, tune 34 s,
evaluate 7 min 5 s.
