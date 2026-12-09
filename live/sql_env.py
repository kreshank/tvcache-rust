"""SkyRL-SQL environment for live GRPO with every SQL call served through TVCache.

Agent loop, observation text, turn/length limits and stop strings are those of the capture
(scripts/sql_rollouts.py, itself a port of SkyRL's text2sql env). The databases are read-only, so a
query's result depends only on the query: each call is a stateless lookup at path [query] in the
task's TCG. A hit returns the cached result without executing; a miss executes and inserts.
Reward is SkyRL's calculate_reward_single: -1 bad format, 0 wrong, 1 execution match.
"""
import asyncio
import hashlib
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import sql_rollouts as cap

from grpo import Rollout


# ------------------------------------------------------------------ SkyRL reward (skyrl_gym/envs/sql/utils.py)
def verify_format_and_extract(output):
    if output.count("<solution>") != 1:
        return False, None
    pre, tail = output.split("<solution>", 1)
    if tail.count("</solution>") != 1:
        return False, None
    solution, _ = tail.split("</solution>", 1)
    if re.search(r"</?(think|sql|observation)\b", solution, re.I):
        return False, None
    if not re.findall(r"<think>(.*?)</think>", output, re.S):
        return False, None
    for m in re.finditer(r"</observation>", pre, re.I):
        if not pre[m.end():].lstrip().lower().startswith("<think>"):
            return False, None
    return True, solution.strip()


def _rows(db_file, sql, timeout=30):
    conn = sqlite3.connect(f"file:{db_file}?mode=ro&immutable=1", uri=True, check_same_thread=False)
    deadline = time.monotonic() + timeout
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
    try:
        return frozenset(conn.execute(sql).fetchall())
    except Exception:
        return None
    finally:
        conn.close()


def sql_reward(completion, gold_sql, db_file):
    ok, pred = verify_format_and_extract(completion)
    if not ok:
        return -1.0
    a, b = _rows(db_file, pred), _rows(db_file, gold_sql)
    return 1.0 if a is not None and b is not None and a == b else 0.0


# ------------------------------------------------------------------ environment
class SqlEnv:
    def __init__(self, dataset, databases, cache, pool, temperature=1.0, max_tasks=0, task_ids=None,
                 latency_ms=0.0):
        """task_ids: dataset row indices to use (task id skyrl-sql-<row>, as in the traces);
        default: the first max_tasks rows (all when 0). latency_ms: added to every executed
        query, as a remote database would (round trip); cache hits are local and skip it."""
        import pyarrow.parquet as pq

        rows = pq.read_table(dataset).to_pylist()
        self.indices = list(task_ids) if task_ids else list(range(max_tasks or len(rows)))
        self.rows = [rows[i] for i in self.indices]
        self.db_files = [Path(databases) / cap.DB_SUBDIRS[r["data"]] / r["db_id"] / f"{r['db_id']}.sqlite"
                         for r in self.rows]
        self.db_files_by_task = {f"skyrl-sql-{i}": f for i, f in zip(self.indices, self.db_files)}
        self.cache, self.pool, self.temperature = cache, pool, temperature
        self.latency_s = latency_ms / 1000.0
        self.name = "skysql"

    def __len__(self):
        return len(self.rows)

    async def tool(self, task_id, sql, stats):
        """One SQL call through the cache. Returns the raw tool result and whether it is an error string."""
        key = json.dumps({"sql": sql}, sort_keys=True)
        found = await self.cache.find(task_id, [key])
        if found["sandbox_id"]:  # never for SQL; keep references balanced anyway
            await self.cache.unref(task_id, found["sandbox_id"])
        if found["value"] is not None:
            stats["hits"] += 1
            cached = json.loads(found["value"])
            return cached["obs"], cached["raw"]
        stats["misses"] += 1
        loop = asyncio.get_running_loop()
        obs, info = await loop.run_in_executor(self.pool, cap.run_sql, self.db_files_by_task[task_id], sql)
        if self.latency_s:
            await asyncio.sleep(self.latency_s)
            info["exec_wall_s"] += self.latency_s
        raw = obs is None
        obs = info["format_error"] if raw else obs
        stats["exec_s"] += info["exec_wall_s"]
        res = await self.cache.insert(task_id, [key], value=json.dumps({"obs": obs, "raw": raw}),
                                      runtime_ms=info["exec_wall_s"] * 1000, tool="sql", mutates_state=False)
        stats["admitted"] += res["value_inserted"]
        return obs, raw

    async def rollout(self, trainer, index, sample, step):
        from vllm import SamplingParams

        row, task_id = self.rows[index], f"skyrl-sql-{self.indices[index]}"
        tok = trainer.tokenizer
        ids = tok.apply_chat_template(list(row["prompt"]), add_generation_prompt=True, tokenize=True,
                                      return_dict=False)
        ro = Rollout(prompt_ids=list(ids), group=index)
        stats = dict(hits=0, misses=0, admitted=0, exec_s=0.0, turns=0)
        completion, stop = "", None
        for turn in range(cap.MAX_TURNS):
            budget = cap.MAX_ROLLOUT - ro.response_tokens
            if budget <= 0:
                stop = "length"
                break
            seed = int.from_bytes(hashlib.sha256(f"{step}/{index}/{sample}/{turn}".encode()).digest()[:4], "little")
            params = SamplingParams(temperature=self.temperature, top_p=0.95, max_tokens=budget, min_tokens=1,
                                    stop=cap.STOP, include_stop_str_in_output=True, skip_special_tokens=True,
                                    seed=seed)
            out = await trainer.generate(ro.ids, params, f"s{step}-{index}-{sample}-{turn}")
            ro.add(list(out.token_ids), generated=True)
            completion += out.text
            stats["turns"] += 1
            if out.finish_reason == "length":
                stop = "length"
                break
            if "<solution>" in out.text and "</solution>" in out.text:
                stop = "solution"
                break
            if turn + 1 >= cap.MAX_TURNS:
                stop = "max_turns"
                break
            match = re.search(r"<sql>(.*?)</sql>", out.text, re.DOTALL)
            if match is None:  # not a tool call: SkyRL's invalid-action message
                obs, raw = cap.INVALID, False
            else:
                obs, raw = await self.tool(task_id, match.group(1), stats)
            left = cap.MAX_TURNS - (turn + 1)
            wrapped = obs if raw else (f"\n\n<observation>{obs}\n<reminder>You have {left} turns left to "
                                       f"complete the task.</reminder></observation>\n\n")
            completion += wrapped
            ro.add(tok.encode(wrapped, add_special_tokens=False), generated=False)
        # SkyRL scores only finished episodes (solution or max turns); a truncated one gets 0.
        loop = asyncio.get_running_loop()
        if stop in ("solution", "max_turns"):
            ro.reward = await loop.run_in_executor(self.pool, sql_reward, completion,
                                                   row["reward_spec"]["ground_truth"], self.db_files[index])
        else:
            ro.reward = 0.0
        ro.info = dict(task=task_id, sample=sample, stop=stop, **stats)
        return ro
