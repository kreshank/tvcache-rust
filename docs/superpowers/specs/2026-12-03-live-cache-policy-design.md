# Run `CachePolicy` in the live TVCache server

Status: approved 2026-12-03; built 2026-12-06 with the changes listed under "As built". Owner: James (Part 3, simulator infrastructure).

## As built (2026-12-06)

Where this differs from the design below, this section wins.

- **Shared pieces, not one engine.** Replay's loop gained compact and GPU backends after this spec, so it keeps its own call order. `src/engine.rs` holds what both use: `Resident`, `register_resident`, `unregister_resident`, `resize_resident`, `EvictionObserver`, and `choose_reference` (victim choice over all resident subtrees). `policy::from_spec` builds policies by name. About 60 lines of call ordering exist in both `replay_impl` and `src/live_policy.rs`.
- **Misses are recorded at `Insert`, not `Find`.** `Admitted` reads the features of the most recent access only if the ids match, and other rollouts' requests land between a miss and its insert. So a miss is recorded when its `Insert` arrives, right before the gate. There is no `pending_miss` set. A `Find` miss whose tool fails is never recorded.
- **Result-only, like replay.** A `Find` records only result hits; no `SnapshotHit`.
- **Admission is in scope.** `--admission=second|learned:FILE` wraps the policy in `Admitted`. `record:` is refused.
- **Flags.** An unknown `--eviction-policy` now stops startup (it used to fall back to `ttl_and_watermark`). `--policy-file` or `--admission` without a policy is an error.
- **Verification.** Decision logs are byte-identical before and after for fifo, lru, lfu, linear, lfu-persistent, small and big belady, and LRU with `second`, on the 4 synthetic traces at 2 budgets each, plus a candidate dump. `tests/server_policy.rs` covers the cases listed under Verification plus both gates. Driving Terminal-Bench easy through the server at 2 MiB matches replay: LRU with `second` 3,654 hits in both, learned gate 4,161 vs 4,166, plain LRU 3,297 vs 3,237 (the server charges its own node sizes).

## Context

Part 3 of the final sprint (improve admission/eviction) and Part 2 (live validation) both need our policies (lru, lfu, fifo, linear, mlp) to run in the real server. Today they only run in the offline replay (`src/replay.rs`). The server (`src/main.rs` -> `cache_policy_enforcer::run_eviction_loop`) only has the original `ttl_and_watermark` enforcer: a 5 s background loop that expires TTLs and, above the high watermark, prunes subtrees with the fewest hits.

Goal: a flag selects any `CachePolicy` for the live server under a byte budget. Live decisions follow the same rules as the replay, so live and offline numbers are comparable. The default behavior (`ttl_and_watermark`) is unchanged.

Decisions:
- Evict synchronously on each insert, before replying (matches replay; never over budget). TTL expiry stays in the background loop.
- One shared engine used by both replay and server. Prove the refactor is behavior-neutral with byte-identical decision logs.

## Design

### 1. Shared engine (`src/engine.rs`, new, exported from `lib.rs`)

Two layers, because the replay's original-enforcer mode needs residency tracking without a policy:

- `Residency`: moves `Resident`, `register_resident`, `unregister_resident` (and their existing test) out of `replay.rs`, plus `history::ObservedHistory` and `used` bytes. Adds `resize(id, new_bytes)`, which adjusts the entry and every resident ancestor's `subtree_bytes`.
- `PolicyEngine { residency, policy: Box<dyn CachePolicy>, capacity, policy_calls, policy_ns, candidate_build_ns, candidates_scored }`. Methods wrap policy calls in the same timer the replay uses today:
  - `access(entry, ctx, outcome)`: pre-access features, `on_access`, then `history.observe`.
  - `admit(entry, ctx) -> bool`: oversized check, then `policy.admission`.
  - `inserted(entry, ctx)`: `used += bytes`, `on_insert`, `register_resident(entry, history.ancestors(entry))`.
  - `choose_victim(incoming, ctx, observer) -> Victim { root, affected, bytes }`: builds candidates exactly as `replay_observed` does now, validates the index, calls the observer.
  - `removed(victim, reason, ctx)`: unregister each affected id, `on_remove` per id, `used -= bytes`.
- Call order and timing scope match the current `replay_observed`. That is what makes the byte-identical check pass.
- `EvictionObserver` moves to `engine.rs`; `replay.rs` re-exports it.

Graph mutation stays with the caller. Shared helper in `src/eviction/ttl_and_watermark.rs`:
- `remove_subtree(tcg, path) -> Option<EvictionResult>`: removes the subtree at `path` using `get_stats_of_removed_node`, updates node, sandbox and byte counts, and queues sandboxes with `add_reclaimable_sandboxes`. `prune_cache_to_fit` uses it too.
- `prune_expired_recursive` also collects removed root paths so policy mode can tell the engine. Original mode ignores them.

Shared policy builder in `src/policy/mod.rs`:
- `from_spec(name, file) -> Result<Box<dyn CachePolicy>, String>` for `lru | lfu | fifo | linear | mlp`. The replay CLI's dump branch uses it. CLI arguments don't change.

`replay_observed` becomes: resolve event, find in graph, `engine.access`, missing-parent check, `engine.admit`, graph insert, `engine.inserted`, then `while used > capacity { choose_victim; remove_subtree; removed; log }`. Its wall timers, decision log and `ReplayReport` field names stay (scripts read `policy_calls`, `policy_ns` by name).

### 2. Server wiring

Library move: `request_handler`, `cache_policy_enforcer`, `protocol_primitives` become `pub mod` in `lib.rs`; `main.rs` uses `tvcache::...` instead of compiling its own copies.

Flags: `--eviction-policy=lru|lfu|fifo|linear|mlp`, `--policy-file=PATH` (linear weights or MLP model), budget = `--high-watermark-mb`. Startup fails with an error if the policy can't be built. No flag still means `ttl_and_watermark`.

Shared state: `LiveEngine = Arc<Mutex<LivePolicy>>`, passed to `RequestHandler` and the eviction loop as `Option<LiveEngine>`. `LivePolicy` (new `src/live_policy.rs`) holds the `PolicyEngine`, a start instant for `time_ms`, an event counter, a `pending_miss` set, and log counters. All live glue lives there.

Lock order: engine lock, then cache map lock (released right away), then one TCG lock at a time.

`EntryMeta` from the server:
- `id`: task id plus `path.join("\u{1f}")` (exact, no hashing). `parent`: prefix id.
- `cache_entry_bytes`: the node's `size_in_bytes`. `value_bytes`: value length.
- `runtime_ms`: from the insert, `None` for unseen nodes. `tool_cost_usd`: `None`. `mutates_state`: true (client default).
- `tool`: `TV_CACHE_TOOL_TYPE` if the last path element is a JSON object with it, else the element.
- `snapshot`: present when the node has a sandbox; `restore_ms` = the task's fork-cost average.
- A resident entry uses the engine's stored meta so features stay consistent.

Requests in policy mode:
- `Find`: normal find, then `engine.access` with `ResultHit`, `SnapshotHit` (sandbox prefix only) or `Miss`. A miss goes into `pending_miss`.
- `Insert` of a new node:
  1. Not in `pending_miss` -> count a missed access first (the client inserts intermediate depths without a `Find`). Remove from the set either way.
  2. Missing parent: graph insert fails, engine untouched.
  3. Oversized or bypassed -> reply `(false, false)`; the client deletes its own fork.
  4. Insert into graph, `engine.inserted`.
  5. Evict until under budget. If the policy declines while over budget, log an error and stop.
  6. Reply with the original insert result. An evicted newcomer's sandbox is already queued for deletion.
- `Insert` onto an existing node (sandbox attach, value update): `engine.resize`, then the same eviction loop. Policy history is kept.
- `MarkSandboxesEvicted`: `engine.resize` after the node shrinks.

Background loop in policy mode: every 5 s, TTL prune only, tell the engine (`on_remove(Expired)`), and log used bytes, capacity, residents, evictions and policy time.

Known cost: `Find` and `Insert` are serialized by the engine lock in policy mode. Not measured yet.

### 3. Out of scope

Live decision-log file, policy speedups, net-savings accounting. (Learned admission was moved in scope when built.)

## Verification

- Refactor proof: before the change, release `replay` with `--decisions` on all 4 synthetic traces at their tightest and middle sweep budgets (balanced 1 and 5, expensive_reuse 1 and 4, popularity_shift 1 and 5, memory_pressure 133 and 661 MiB) for fifo, linear, lru, lfu, `linear configs/lfu-persistent.json`, and the small and big belady MLPs, plus one `--dump-candidates` run. After the change, the same outputs must be byte-identical. `original` is excluded because it is nondeterministic (HashMap order). `cargo test` passes.
- `tests/server_policy.rs`, calling the request handler directly:
  - LRU evicts the least-recently-used entry; a `Find` hit refreshes it.
  - A seeded random mix of operations keeps engine bytes equal to graph bytes, engine entries equal to graph nodes, and usage within budget.
  - An evicted sandbox comes back from `DrainReclaimableSandboxes`.
  - An oversized insert returns `(false, false)` and changes nothing.
  - TTL expiry frees engine bytes and calls `on_remove(Expired)`.
  - Intermediate inserts count one access each; an insert after its own `Find` miss is not counted twice.
- Smoke: the real server with `--eviction-policy=lru --high-watermark-mb=1`, driven by `tvclient`, stays under 1 MiB in `DumpAll` while hot paths still hit. Once more with the small MLP.
