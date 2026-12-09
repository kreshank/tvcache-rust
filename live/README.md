# Live GRPO with a cache policy in the loop

Real GRPO post-training (LoRA, on-policy, one update per step) where every tool call goes through
the Rust TVCache server running a cache policy. Used to validate cache policies end to end.

## Pieces

- `src/live_policy.rs`: the server runs any `CachePolicy` (the replay contract) live.
  `--cache-policy=lru|lfu|fifo|linear[:W.json]|mlp:M.json`, budgets `--cache-capacity-bytes`
  (results) and `--snapshot-capacity-bytes` (snapshots; default unlimited). Every Find calls
  `on_access`, every new entry goes through `admission`, and going over budget calls
  `choose_victim`. The victim's subtree is removed from the TCG, and its snapshots are queued for
  deletion once no rollout holds them. Request 11 inserts with tool name, read-only flag and
  snapshot cost; request 12 returns the policy's statistics. Without `--cache-policy` the server
  behaves as before.
- `tvcache_client.py`: async Python client for the server protocol.
- `grpo.py`: vLLM sampling with the current LoRA adapter, plus the GRPO update with HF/PEFT on the
  same GPU. Sequences stay as token ids, so training sees exactly what was sampled.
- `sql_env.py`: SkyRL-SQL loop and reward. Queries are stateless cache lookups.
- `tb_env.py`: Terminal-Bench Terminus-1 loop on Apptainer. Command batches are stateful cache
  calls. A cache miss resumes from the deepest cached snapshot and re-runs the remaining batches.
  Every executed batch is snapshotted (copy-on-write clone) and offered to the policy. The test
  run that gives the reward is itself a cached stateless call.
- `train.py`: starts the server, runs the steps, and writes `metrics.jsonl` and `rollouts/`.
- `smoke.sbatch`: a few steps on one GPU with small budgets so the policy evicts.

## Run

```bash
cargo build --release
sbatch --export=ALL,WORKLOAD=sql live/smoke.sbatch   # or WORKLOAD=tb, POLICY=lfu
python3 live/test_live_server.py                                         # server + policy, CPU only
python live/test_envs_mock.py sql                                        # env cache paths, scripted model
python live/test_envs_mock.py tb IMAGES_DIR WORK_DIR                     # needs Apptainer + task image
```

Python: torch, vLLM (LoRA support), transformers, peft, pyarrow, pandas, terminal-bench.

## Known approximations

- LoRA (rank 32), not full fine-tuning; one optimizer step per GRPO step, no KL term.
- Resuming from a snapshot restores files and the working directory, not shell variables or
  background processes (the same as `docker commit`).
- The paper's batch sizes are the defaults; the smoke tests use small subsets.
