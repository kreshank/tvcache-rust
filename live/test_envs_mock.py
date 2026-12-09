"""CPU test of the environments' cache paths with a scripted model (no GPU, no vLLM engine).

  python live/test_envs_mock.py sql|tb [IMAGES WORK] [--background]
  (needs target/release/tvcache; tb needs Apptainer + task images; --background tests background hits + prefork)
"""
import asyncio
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tvcache_client import TVCacheClient

ROOT = Path(__file__).resolve().parents[1]
W = Path(os.environ.get("TVCACHE_WORKLOAD_DIR", Path.home() / "scratch/tvcache-workloads"))
HF = Path.home() / ".cache/huggingface/hub"


class ScriptedTrainer:
    """Stands in for grpo.Trainer.generate: returns the scripted texts in order, per rollout."""

    def __init__(self, tokenizer, script):
        self.tokenizer, self.script = tokenizer, script

    async def generate(self, ids, params, request_id):
        sample = int(request_id.split("-")[-2])
        turn = int(request_id.rsplit("-", 1)[1])
        text = self.script(sample, turn)
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        return SimpleNamespace(text=text, token_ids=tokens + [end], finish_reason="stop")


async def run_sql(cache, pool):
    from transformers import AutoTokenizer
    from sql_env import SqlEnv

    tok = AutoTokenizer.from_pretrained(next((HF / "models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots").iterdir()))
    env = SqlEnv(W / "sql-data/train.parquet", W / "sql-data/data", cache, pool, max_tasks=2)
    gold = env.rows[0]["reward_spec"]["ground_truth"]

    def script(sample, turn):
        if turn == 0:
            return "<think>look</think>\n<sql>SELECT 1</sql>"
        return f"<think>done</think>\n<solution>{gold if sample == 0 else 'SELECT 2'}</solution>"

    trainer = ScriptedTrainer(tok, script)
    a = await env.rollout(trainer, 0, 0, 0)
    b = await env.rollout(trainer, 0, 1, 0)
    print("sql rollout 0:", a.reward, a.info)
    print("sql rollout 1:", b.reward, b.info)
    assert a.reward == 1.0 and b.reward == 0.0, (a.reward, b.reward)
    assert a.info["misses"] == 1 and b.info["hits"] == 1, (a.info, b.info)
    assert sum(a.mask) > 0 and len(a.mask) == len(a.ids)


async def run_tb(cache, pool, images, work, background=False):
    from transformers import AutoTokenizer
    from tb_env import TbEnv

    tok = AutoTokenizer.from_pretrained(next((HF / "models--Qwen--Qwen3-4B-Instruct-2507/snapshots").iterdir()))
    env = TbEnv(W / "downloads/terminal-bench/original-tasks", images, work, cache, pool, ["hello-world"],
                background_hits=background, prefork=background)
    env.start_reaper()

    def batch(cmds, done=False):
        return json.dumps(dict(state_analysis="s", explanation="e", is_task_complete=done,
                               commands=[dict(keystrokes=c, is_blocking=True, timeout_sec=10) for c in cmds]))

    good = [batch(["mkdir -p /app", "cd /app"]), batch(["echo 'Hello, world!' > hello.txt"]), batch([], True)]
    bad = [batch(["mkdir -p /app", "cd /app"]), batch(["echo nope > hello.txt"]), batch([], True)]
    trainer = ScriptedTrainer(tok, lambda s, t: (good if s == 0 else bad)[min(t, 2)])
    r0 = await env.rollout(trainer, 0, 0, 0)   # all misses: executes, snapshots, runs tests
    print("tb rollout 0:", r0.reward, r0.info)
    r1 = await env.rollout(trainer, 0, 1, 0)   # hits batch 1, diverges at batch 2: forks the snapshot
    print("tb rollout 1:", r1.reward, r1.info)
    r2 = await env.rollout(trainer, 0, 0, 1)   # same as rollout 0: everything cached, no sandbox at all
    print("tb rollout 2:", r2.reward, r2.info)
    assert r0.reward == 1.0 and r1.reward == 0.0 and r2.reward == 1.0, (r0.reward, r1.reward, r2.reward)
    if background:
        # r1's hit on batch 1 runs in its own sandbox in the background; the miss on batch 2 then
        # either waits for it or rebuilds from the warm fork of batch 1's snapshot
        assert r1.info["hits"] >= 2 and r1.info["background_batches"] + r1.info["forks"] >= 1, r1.info
        assert r2.info["misses"] == 0 and r2.info["test_cached"], r2.info
        await env.close()
        assert not env.warm and not env.cleanups, (env.warm, env.cleanups)
    else:
        assert r1.info["forks"] == 1 and r1.info["hits"] >= 2, r1.info
        assert r2.info["misses"] == 0 and r2.info["test_cached"], r2.info
    print("server:", await cache.stats())


def main():
    which = sys.argv[1]
    port = 18787
    env = dict(os.environ, TVCACHE_BIND=f"127.0.0.1:{port}", RUST_LOG="warn")
    server = subprocess.Popen([str(ROOT / "target/release/tvcache"), "--cache-policy=lru",
                               "--cache-capacity-bytes=1000000"], env=env)

    async def go():
        cache = await TVCacheClient(port=port, connections=4).connect()
        pool = ThreadPoolExecutor(8)
        if which == "sql":
            await run_sql(cache, pool)
        else:
            await run_tb(cache, pool, Path(sys.argv[2]), Path(sys.argv[3]), background="--background" in sys.argv)
        await cache.close()

    try:
        asyncio.run(go())
        print("ok")
    finally:
        server.terminate()
        server.wait()


if __name__ == "__main__":
    main()
