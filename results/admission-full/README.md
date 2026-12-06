# Admission policies on the full traces

Short answer: the split results hold on the full traces at the team's budgets.
On Terminal-Bench, a learned filter trained on the *other* Terminal-Bench trace
is the best policy at 5 of 6 budgets, and lifts LRU from 0.57-0.96 to
0.91-0.98 of the achievable tool time. On SQL, no gate beats plain LRU or
small-belady; the second-request gate loses about a third of the savings.

## Setup

- Traces: `skysql_temp1/replay` (115,744 events), `terminalbench_easy_temp1/replay`
  (21,189) and `terminalbench_medium_temp1/replay` (42,617), whole, not split.
- Budgets from `configs/rollout-budgets.json`, without 0 (caches nothing) and
  33 MiB (every trace fits, so a gate can only lose): SQL 4/8/16 MiB,
  easy 2/4/8, medium 4/8/16. That is 12-53% of each trace's unique entry bytes.
- Eviction: lru, lfu, lfu-persistent, small-belady (same as the split runs).
  Gates: `always` (no gate), `second`, and on Terminal-Bench a learned gate.
- Learned gate is cross-trace: easy uses the models trained and tuned on
  medium's split (`from-medium`), medium uses easy's (`from-easy`). The traces
  share no tasks (0 of 57 easy and 111 medium task names). For each budget,
  `full` picks the tuned file whose budget fraction is nearest. Every pick
  had threshold 0.1, with H = 4000 at 12-13% and H = 16000 at 25-53%.
- `saved` is tool time saved divided by the trace's `repeat_tool_time_ms`
  (SQL 370 s, easy 15,238 s, medium 30,460 s).

## Results

Saved fraction. "Best without a gate" is the best of the four eviction
policies with always-admit. Full data: `sql.csv`, `tbench-easy.csv`,
`tbench-medium.csv`.

**Terminal-Bench**

| Trace | Budget | LRU | Best without a gate | LRU + second | LRU + learned | Best with learned |
|---|---|---|---|---|---|---|
| easy | 2 MiB (13%) | 0.725 | 0.863 small-belady | 0.782 | **0.906** | 0.906 (all four) |
| easy | 4 MiB (26%) | 0.852 | 0.899 lfu-persistent | 0.782 | **0.967** | 0.967 (all four) |
| easy | 8 MiB (53%) | 0.956 | **0.981** small-belady | 0.782 | 0.975 | 0.975 (all four) |
| medium | 4 MiB (12%) | 0.572 | 0.828 lfu-persistent | 0.729 | 0.906 | **0.912** lfu-persistent |
| medium | 8 MiB (25%) | 0.783 | 0.888 lfu-persistent | 0.729 | 0.966 | **0.968** lfu-persistent |
| medium | 16 MiB (49%) | 0.917 | 0.963 lfu-persistent | 0.729 | **0.983** | 0.983 (all four) |

**SkyRL-SQL**

| Budget | LRU | LFU | lfu-persistent | small-belady | Any eviction + second |
|---|---|---|---|---|---|
| 4 MiB (12%) | 0.923 | 0.484 | 0.531 | **0.945** | 0.479-0.617 |
| 8 MiB (25%) | 0.955 | 0.894 | 0.738 | **0.958** | 0.620-0.622 |
| 16 MiB (50%) | **0.983** | **0.984** | 0.949 | 0.977 | 0.623 |

## What the numbers show (facts)

- On medium the learned gate beats the best ungated policy at every budget,
  by 0.084, 0.080 and 0.020. On easy it wins at 2 and 4 MiB (by 0.043 and
  0.068) and loses at 8 MiB (0.975 vs 0.981 for small-belady).
- The learned gate fixes LRU's weakness: on medium at 4 MiB LRU goes from
  0.572 to 0.906.
- When the gated cache never fills, the eviction policy does not matter: on
  easy at all budgets and medium at 16 MiB, the learned gate evicts nothing and
  all four eviction policies give the same result. At medium 4 and 8 MiB it
  still evicts 2,129-5,005 entries.
- The second-request gate never evicts on Terminal-Bench and stays flat (easy
  0.782, medium 0.729). On SQL it saves 0.30-0.36 less than LRU.
- Same direction as the split runs at nearby fractions: medium split at 10%
  had LRU 0.491 and LRU + learned 0.875; full medium at 12% has 0.572 and 0.906.
- Policy time: with no gate, LRU and LFU cost 3.2-14.1 ms per request on these
  traces; gates that evict nothing cost 0.3-5 us. These were measured with 8
  replays running at once, so absolute times are inflated. This is why the
  SQL run took 1 h 56 min (easy 6 min, medium 36 min).

## Interpretation (not proven)

- The filter transfers between easy and medium. Both come from the same model
  (Qwen3-4B) on the same harness, and the features it uses (depth, branching,
  recency, cost) describe tree shape rather than specific tasks. It may not
  transfer to a different agent or tool set.
- At these budgets an always-admit cache already holds 12-53% of all bytes,
  so the gap is smaller than in the 2-5% split runs. The full traces do not
  cover the small-budget case where the split runs showed the largest gain
  and the one miss (easy at 2%).

## Not tested

- A learned gate on full SQL. There is only one SQL trace, so no cross-trace
  model, and on the SQL split the classifier had weak signal.
- A learned gate trained on the same full trace it is tested on (it would see
  its own test tasks).
- Snapshots, other split seeds, and whether the live server also refuses to
  cache a child whose parent is not cached (see `../admission-tbench/`).

## Reproduce

After the Terminal-Bench pipeline in `../admission-tbench/README.md` has
produced `runs/adm-tbench-{easy,medium}/tuned`:

```bash
P=.venv/bin/python
$P -m tvcache_learn.admission full TBENCH_EASY/replay --budgets-mib 2 4 8 \
  --learned from-medium=runs/adm-tbench-medium/tuned --out results/admission-full/tbench-easy.csv
$P -m tvcache_learn.admission full TBENCH_MEDIUM/replay --budgets-mib 4 8 16 \
  --learned from-easy=runs/adm-tbench-easy/tuned --out results/admission-full/tbench-medium.csv
$P -m tvcache_learn.admission full SKYSQL/replay --budgets-mib 4 8 16 --out results/admission-full/sql.csv
```
