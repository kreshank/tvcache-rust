"""Live GRPO post-training with a TVCache server running a cache policy on every tool call.

  python live/train.py sql --model M --dataset train.parquet --databases data/ --output OUT \
      --server-bin target/release/tvcache --cache-policy lru --cache-capacity-bytes 65536
  python live/train.py tb --model M --tasks-dir original-tasks --images-dir IMGS --work-root /scratch/... \
      --task hello-world --task fix-permissions ... --output OUT --server-bin ... --cache-policy lru

Step structure follows the paper's GRPO setup (and the captures): tasks are drawn per epoch from a
seeded permutation, batch x group rollouts run concurrently, the step ends when the slowest ends,
then one policy update. Writes OUT/metrics.jsonl (one line per step) and OUT/rollouts/step-N.jsonl.
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grpo import Trainer
from tvcache_client import NullCache, TVCacheClient


def epoch_orders(count, epochs, seed):
    import torch
    g = torch.Generator()
    g.manual_seed(seed)
    return [torch.randperm(count, generator=g).tolist() for _ in range(epochs)]


def start_server(args, out):
    port = args.port or (20000 + os.getpid() % 20000)
    cmd = [str(args.server_bin), f"--cache-policy={args.cache_policy}"]
    if args.cache_capacity_bytes:
        cmd.append(f"--cache-capacity-bytes={args.cache_capacity_bytes}")
    if args.snapshot_capacity_bytes:
        cmd.append(f"--snapshot-capacity-bytes={args.snapshot_capacity_bytes}")
    if args.combined_budget:
        cmd.append("--combined-budget")
    cmd.append(f"--snapshot-rule={args.snapshot_rule}")
    log = open(out / "server.log", "w")
    env = dict(os.environ, TVCACHE_BIND=f"127.0.0.1:{port}", RUST_LOG=os.environ.get("RUST_LOG", "warn"))
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(f"tvcache server: {' '.join(cmd)} on port {port}", flush=True)
    return proc, port


async def main_async(args):
    out = args.output
    (out / "rollouts").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2) + "\n")
    if args.cache_policy == "none":   # no-cache baseline: every call executes
        server, cache = None, await NullCache().connect()
    else:
        server, port = start_server(args, out)
        cache = await TVCacheClient(port=port, connections=32).connect()
    pool = ThreadPoolExecutor(max_workers=max(16, args.batch_size * args.group * 2))
    if args.workload == "sql":
        from sql_env import SqlEnv
        task_ids = None
        if args.task_list:
            task_ids = [int(t.rsplit("-", 1)[1]) for t in json.loads(args.task_list.read_text())]
        env = SqlEnv(args.dataset, args.databases, cache, pool, temperature=args.temperature,
                     max_tasks=args.max_tasks, task_ids=task_ids, latency_ms=args.sql_latency_ms)
        max_model_len = 8192
    else:
        from tb_env import TbEnv
        env = TbEnv(args.tasks_dir, args.images_dir, args.work_root, cache, pool, args.task,
                    temperature=args.temperature, background_hits=args.background_hits, prefork=args.prefork)
        env.start_reaper()
        max_model_len = 16384
    trainer = Trainer(args.model, out, lora_rank=args.lora_rank, lora_alpha=2 * args.lora_rank, lr=args.lr,
                      max_model_len=max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
                      max_num_seqs=args.batch_size * args.group, train_device=args.train_device)
    await trainer.start()
    orders = epoch_orders(len(env), args.epochs, args.seed)
    steps_per_epoch = len(env) // args.batch_size
    schedule = [(e, s) for e in range(args.epochs) for s in range(steps_per_epoch)][:args.max_steps or None]
    print(f"{env.name}: {len(env)} tasks, batch {args.batch_size} x group {args.group}, "
          f"{steps_per_epoch} steps/epoch, {len(schedule)} steps, policy {args.cache_policy}", flush=True)
    previous = await cache.stats()
    for global_step, (epoch, step) in enumerate(schedule):
        chosen = orders[epoch][step * args.batch_size:(step + 1) * args.batch_size]
        t0 = time.monotonic()
        rollouts = await asyncio.gather(*(env.rollout(trainer, i, k, global_step)
                                          for i in chosen for k in range(args.group)))
        rollout_s = time.monotonic() - t0
        train = await asyncio.get_running_loop().run_in_executor(None, trainer.train_step, rollouts)
        server_stats = await cache.stats()
        delta = {k: server_stats[k] - previous.get(k, 0) for k in
                 ("requests", "result_hits", "snapshot_hits", "misses", "admitted", "bypassed_by_policy",
                  "evicted_entries", "evicted_snapshots") if k in server_stats}
        previous = server_stats
        rewards = [r.reward for r in rollouts]
        stops = {}
        for r in rollouts:
            stops[r.info.get("stop")] = stops.get(r.info.get("stop"), 0) + 1
        client = {k: sum(r.info.get(k, 0) for r in rollouts) for k in (
            "hits", "misses", "admitted", "snapshots", "snapshots_admitted", "forks", "replayed_batches",
            "snapshot_wait_s", "exec_s", "background_batches", "background_wait_s", "rebuilds_instead_of_wait",
            "warm_forks")}
        row = dict(step=global_step, epoch=epoch, reward_mean=sum(rewards) / len(rewards),
                   solved=sum(x > 0 for x in rewards) / len(rewards), stops=stops, rollout_s=rollout_s,
                   client_cache=client, server_cache_step=delta,
                   server_cache_total={k: server_stats[k] for k in ("policy", "used_bytes", "capacity_bytes",
                                       "used_snapshot_bytes", "resident_entries", "evicted_entries",
                                       "evicted_snapshots", "policy_calls") if k in server_stats},
                   **train)
        if hasattr(env, "deleted_snapshots"):
            row["snapshots_deleted_total"] = env.deleted_snapshots
        with open(out / "metrics.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        with open(out / "rollouts" / f"step-{global_step:03d}.jsonl", "w") as f:
            for r in rollouts:
                f.write(json.dumps(dict(reward=r.reward, response_tokens=r.response_tokens, **r.info)) + "\n")
        print(f"step {global_step} (e{epoch}): reward {row['reward_mean']:+.3f} solved {row['solved']:.2f} "
              f"stops {stops} | cache hits {delta.get('result_hits')} snap-hits {delta.get('snapshot_hits')} "
              f"misses {delta.get('misses')} admitted {delta.get('admitted')} bypassed {delta.get('bypassed_by_policy')} "
              f"evicted {delta.get('evicted_entries')} | loss {train['loss']:+.4f} gnorm {train['grad_norm']:.3f} "
              f"| rollout {rollout_s:.0f}s train {train['train_s']:.0f}s", flush=True)
    if hasattr(env, "close"):
        await env.close()
    await cache.close()
    if server is not None:
        server.terminate()
        server.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("workload", choices=["sql", "tb"])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--server-bin", type=Path, required=True)
    p.add_argument("--cache-policy", default="lru",
                   help="none (no-cache baseline)|lru|lfu|fifo|gdsf[:P.json]|linear[:W.json]|mlp:M.json")
    p.add_argument("--combined-budget", action="store_true",
                   help="results and snapshots share --cache-capacity-bytes (as in replay)")
    p.add_argument("--snapshot-rule", default="all", choices=["all", "paper", "policy"],
                   help="which stateful calls to snapshot: all, the paper's rule, or the policy's choice")
    p.add_argument("--cache-capacity-bytes", type=int, default=0)
    p.add_argument("--snapshot-capacity-bytes", type=int, default=0)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=0, help="default: 64 (sql) / 4 (tb), as in the paper")
    p.add_argument("--group", type=int, default=0, help="samples per task; default 5 (sql) / 8 (tb)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.35)
    # sql
    p.add_argument("--dataset", type=Path)
    p.add_argument("--databases", type=Path)
    p.add_argument("--max-tasks", type=int, default=0, help="sql: use only the first N tasks (smoke tests)")
    p.add_argument("--task-list", type=Path, help="sql: JSON list of task ids (skyrl-sql-<row>) to train on")
    p.add_argument("--sql-latency-ms", type=float, default=0.0,
                   help="sql: network round trip added to each executed query (cache hits skip it)")
    p.add_argument("--train-device", type=int, default=0,
                   help="GPU index for training (vLLM samples on 0); 1 for 2-GPU runs")
    # tb
    p.add_argument("--tasks-dir", type=Path)
    p.add_argument("--images-dir", type=Path)
    p.add_argument("--work-root", type=Path)
    p.add_argument("--task", action="append", default=[])
    p.add_argument("--task-file", type=Path, help="tb: JSON list of task ids (adds to --task)")
    p.add_argument("--background-hits", action="store_true",
                   help="tb: return hits at once and run the batch in the rollout's sandbox in the background")
    p.add_argument("--prefork", action="store_true", help="tb: keep one warm fork per admitted snapshot")
    args = p.parse_args()
    args.batch_size = args.batch_size or (64 if args.workload == "sql" else 4)
    args.group = args.group or (5 if args.workload == "sql" else 8)
    if args.task_file:
        args.task += json.loads(args.task_file.read_text())
    if args.workload == "tb" and not args.task:
        p.error("tb: pass --task (one or more task IDs)")
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
