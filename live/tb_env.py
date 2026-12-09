"""Terminal-Bench environment for live GRPO with TVCache: cached results AND sandbox snapshots.

Agent loop = the capture's Terminus-1 loop (scripts/tb_rollouts.py): Appendix G prompt, JSON command
batches, auto newline, 2048 response tokens, Apptainer sandboxes. A turn's command batch is one
state-mutating tool call; the TCG path of a rollout is the sequence of its batches.

Per turn (TVCache semantics):
  * find(path + [batch]). A value is an exact-history hit: the cached terminal screen is returned and
    nothing executes. The rollout's real sandbox (if any) now lags its logical state.
  * On a miss the sandbox must be at `path` first. The server's longest-prefix match returns the
    deepest cached snapshot on the path; the rollout forks it (or keeps its own sandbox if that is
    deeper) and re-executes the batches after it, then executes the new batch, inserts the screen,
    takes a snapshot (copy-on-write clone of the sandbox) and attaches it to the node. The live
    policy admits/evicts both; evicted snapshots are deleted once no rollout references them.
  * The test run that gives the reward is a stateless tool call at path + [tests]: cached too.
Reward (paper): -1 for a response that is not valid JSON, else 1 if all tests pass, else 0.

Known approximation: a fork restores the filesystem and the shell's working directory, not shell
variables or background processes (same as docker commit).
"""
import asyncio
import hashlib
import json
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tb_apptainer as tba
import tb_rollouts as tbr

from grpo import Rollout

PANE_KEY = "__initial_pane__"
TESTS_KEY = "__run_tests__"
CWD_FILE = ".tvcache-cwd"
PROMPT_PS1 = "root@sandbox:\\w# "  # fixed, so cached screens are identical across sandboxes


class Sandbox(tba.ApptainerTerminal):
    """ApptainerTerminal forked from an image OR a snapshot, with a fixed prompt."""

    def __init__(self, source_dir, work_root, base_bytes=0):
        super().__init__(source_dir, work_root)
        self.base_bytes = base_bytes  # snapshot bytes already accumulated in source_dir

    def start(self):
        super().start()
        env = {**self.meta["env"], "PS1": PROMPT_PS1, "PROMPT_COMMAND": f"PS1='{PROMPT_PS1}'"}
        self.container = tba.ApptainerContainer(self.instance, self.meta["workdir"], env)

    def cwd(self, session):
        res = self.container.exec_run(["tmux", "display", "-p", "-t", session._session_name,
                                       "#{pane_current_path}"])
        return res.output.decode(errors="replace").strip() if res.exit_code == 0 else None

    def keep_snapshot(self, store, session):
        """Clone the sandbox into store/<id>; returns (id, cost). The clone shares blocks (reflink)."""
        started = time.monotonic()
        res = tba._run(["find", str(self.rootfs), "-xdev", "-type", "f", "-cnewer", str(self.marker),
                        "-printf", "%s\n"])
        changed = sum(int(x) for x in res.stdout.split())
        scanned = time.monotonic()
        sid = f"snap-{uuid.uuid4().hex[:16]}"
        target = Path(store) / sid
        clone = tba._run(["cp", "-a", "--reflink=auto", str(self.rootfs), str(target)])
        if clone.returncode:
            tba.rmtree(target)
            raise RuntimeError(f"snapshot clone failed: {clone.stderr[-300:]}")
        for sock in (target / "tmp").glob("tmux-*"):  # the fork starts its own tmux server
            tba.rmtree(sock)
        cwd = self.cwd(session)
        if cwd:
            (target / CWD_FILE).write_text(cwd)
        done = time.monotonic()
        return sid, dict(external_bytes=self.base_bytes + changed, create_ms=1000 * (done - started),
                         restore_ms=1000 * (done - scanned))


def run_tests(task_dir, terminal, timeout_s):
    """Run the task's run-tests.sh in the sandbox as the harness does; parse with its pytest parser."""
    from terminal_bench.parsers.pytest_parser import PytestParser
    from terminal_bench.parsers.base_parser import UnitTestStatus

    tests = terminal.rootfs / "tests"
    tests.mkdir(exist_ok=True)
    shutil.copy2(task_dir / "run-tests.sh", tests / "run-tests.sh")
    if (task_dir / "tests").is_dir():
        shutil.copytree(task_dir / "tests", tests, dirs_exist_ok=True)
    started = time.monotonic()
    res = terminal.container.exec_run(["bash", "-c", f"cd {terminal.meta['workdir']} && TEST_DIR=/tests "
                                       f"timeout {int(timeout_s)} bash /tests/run-tests.sh 2>&1"])
    output = res.output.decode(errors="replace")
    try:
        results = PytestParser().parse(output)
        passed = bool(results) and all(v == UnitTestStatus.PASSED for v in results.values())
        summary = {k: v.name for k, v in results.items()}
    except Exception as exc:
        passed, summary = False, {"parse_error": repr(exc)[:200]}
    return dict(passed=passed, tests=summary, exit_code=res.exit_code, test_s=time.monotonic() - started,
                tail=output[-1500:])


class TbEnv:
    def __init__(self, tasks_dir, images_dir, work_root, cache, pool, task_ids, temperature=1.0, top_p=1.0,
                 max_rollout_tokens=2048, max_turns=50, background_hits=False, prefork=False, max_warm=16):
        """background_hits: a cached result goes to the model at once and the batch also runs in
        the rollout's own sandbox in the background, so a later miss finds the sandbox current
        (or, if sooner, rebuilds from the deepest snapshot). prefork: keep one warm forked sandbox
        per admitted snapshot (up to max_warm), so a restore can start without waiting."""
        import yaml

        self.tasks = [Path(tasks_dir) / t for t in task_ids]
        self.yaml = {t.name: yaml.safe_load((t / "task.yaml").read_text()) for t in self.tasks}
        self.images_dir, self.work_root = Path(images_dir), Path(work_root)
        self.store = self.work_root / "snapshots"
        self.store.mkdir(parents=True, exist_ok=True)
        self.cache, self.pool = cache, pool
        self.temperature, self.top_p = temperature, top_p
        self.max_rollout_tokens, self.max_turns = max_rollout_tokens, max_turns
        from terminal_bench.agents.terminus_1 import CommandBatchResponse
        self.schema = json.dumps(CommandBatchResponse.model_json_schema(), indent=2)
        self.timeout_template = (Path(__import__("terminal_bench").__file__).parent
                                 / "agents/prompt-templates/timeout.txt").read_text()
        self.name = "terminalbench"
        self.deleted_snapshots = 0
        self._reaper = None
        self.background_hits, self.prefork, self.max_warm = background_hits, prefork, max_warm
        self.warm = {}            # snapshot id -> task resolving to a ready (Sandbox, session)
        self.runtime_s = {}       # (task, path prefix) -> measured batch runtime, for wait estimates
        self.fork_s = [4.0]       # measured cold restore times (prior 4 s)
        self.start_s = [3.0]      # measured fresh-sandbox start times (prior 3 s)
        self.warm_used = 0
        self.cleanups = set()     # background sandbox shutdowns still running

    # ---------------------------------------------------------------- warm forks (prefork)
    async def _fork(self, source, base_bytes):
        loop = asyncio.get_running_loop()
        sb = Sandbox(source, self.work_root, base_bytes)
        await loop.run_in_executor(self.pool, sb.start)
        session = await loop.run_in_executor(self.pool, lambda: sb.create_session("agent", as_configured_user=True))
        cwd_file = Path(source) / CWD_FILE
        if cwd_file.exists():
            cwd = cwd_file.read_text().strip()
            await loop.run_in_executor(self.pool, lambda: session.send_keys(f"cd {cwd} && clear\n", block=True,
                                                                           max_timeout_sec=10))
        return sb, session

    def prewarm(self, sid):
        if not self.prefork or sid in self.warm or len(self.warm) >= self.max_warm:
            return
        snap_dir = self.store / sid
        meta = snap_dir / ".tvcache-snap.json"
        if not meta.exists():
            return
        self.warm[sid] = asyncio.create_task(self._fork(snap_dir, json.loads(meta.read_text())["external_bytes"]))

    async def _discard(self, task):
        try:
            sb, _ = await task
            await asyncio.get_running_loop().run_in_executor(self.pool, sb.stop)
        except Exception:
            pass

    async def close(self):
        """Stop warm forks and wait for background sandbox shutdowns (call once, at the end)."""
        for sid in list(self.warm):
            await self._discard(self.warm.pop(sid))
        if self.cleanups:
            await asyncio.gather(*self.cleanups, return_exceptions=True)

    def __len__(self):
        return len(self.tasks)

    # ---------------------------------------------------------------- snapshot deletion loop
    def start_reaper(self):
        async def reap():
            while True:
                await asyncio.sleep(5)
                try:
                    for _task, sid in await self.cache.drain():
                        warm = self.warm.pop(sid, None)
                        if warm is not None:
                            asyncio.create_task(self._discard(warm))
                        threading.Thread(target=tba.rmtree, args=(self.store / sid,), daemon=True).start()
                        self.deleted_snapshots += 1
                except Exception as exc:  # keep reaping
                    print(f"reaper: {exc!r}", flush=True)
        self._reaper = asyncio.create_task(reap())

    # ---------------------------------------------------------------- rollout
    async def rollout(self, trainer, index, sample, step):
        from vllm import SamplingParams

        loop = asyncio.get_running_loop()
        run = lambda f, *a: loop.run_in_executor(self.pool, f, *a)
        task_dir = self.tasks[index]
        task = task_dir.name
        tok = trainer.tokenizer
        im_end = tok.convert_tokens_to_ids("<|im_end|>")
        stats = dict(hits=0, misses=0, admitted=0, snapshots=0, snapshots_admitted=0, forks=0,
                     replayed_batches=0, exec_s=0.0, turns=0, test_cached=False, snapshot_wait_s=0.0,
                     background_batches=0, background_wait_s=0.0, rebuilds_instead_of_wait=0, warm_forks=0)
        # The rollout's real sandbox, the depth on `path` it is (or, with background work queued,
        # will be) at, the depth actually finished, a snapshot still being taken from it, the
        # background catch-up task, and a generation number that changes when the sandbox is replaced.
        st = dict(real=None, session=None, depth=0, done=0, pending=None, bg=None, gen=0)
        path, batches = [], []

        def est_batches(lo, hi):
            return sum(self.runtime_s.get((task, tuple(path[:i + 1])), 2.0) for i in range(lo, hi))

        def mean(xs):
            return sum(xs) / len(xs)

        async def catch_up(prev, target, gen):
            """Background: bring this rollout's sandbox to depth `target` (after `prev`)."""
            if prev is not None:
                try:
                    await prev
                except Exception:
                    pass
            if st["gen"] != gen:
                return
            await settle()
            if st["real"] is None:
                started = time.monotonic()
                await start_from(self.images_dir / task, 0)
                self.start_s.append(time.monotonic() - started)
                st["done"] = 0
            sb, session = st["real"], st["session"]
            while st["gen"] == gen and st["done"] < target:
                i = st["done"]
                started = time.monotonic()
                await run(tbr.run_commands, session, batches[i], self.timeout_template)
                self.runtime_s.setdefault((task, tuple(path[:i + 1])), time.monotonic() - started)
                if st["gen"] != gen or st["real"] is not sb:
                    return
                st["done"] = i + 1
                stats["background_batches"] += 1

        async def abandon():
            """Drop the current sandbox; its background work finishes, then it is stopped."""
            old_bg, old_real, old_pending = st["bg"], st["real"], st["pending"]
            st.update(real=None, session=None, depth=0, done=0, bg=None, pending=None, gen=st["gen"] + 1)

            async def cleanup():
                for t in (old_bg, old_pending):
                    if t is not None:
                        try:
                            await t
                        except Exception:
                            pass
                if old_real is not None:
                    try:
                        await run(old_real.stop)
                    except Exception:
                        pass
            task_ = asyncio.create_task(cleanup())
            self.cleanups.add(task_)
            task_.add_done_callback(self.cleanups.discard)

        async def settle():
            """Wait for a background snapshot before the sandbox is used or changed again."""
            if st["pending"] is not None:
                waited = time.monotonic()
                await st["pending"]
                st["pending"] = None
                stats["snapshot_wait_s"] += time.monotonic() - waited

        async def stop_real():
            if st["bg"] is not None:
                try:
                    await st["bg"]
                except Exception:
                    pass
                st["bg"] = None
            await settle()
            if st["real"] is not None:
                await run(st["real"].stop)
                st.update(real=None, session=None, depth=0)

        async def start_from(source, base_bytes, sid=None):
            warm = self.warm.pop(sid, None) if sid is not None else None
            if warm is not None:
                sb, session = await warm          # pre-forked: usually ready already
                stats["warm_forks"] += 1
                self.warm_used += 1
                self.prewarm(sid)                 # refill in the background
            else:
                sb, session = await self._fork(source, base_bytes)
            st.update(real=sb, session=session)

        async def materialize(found):
            """Bring a real sandbox to the logical state `path`, from the best available start."""
            n = len(path)
            snap_depth = len(found["sandbox_path"]) if found["sandbox_id"] and found["sandbox_path"] else 0
            snap_depth = min(snap_depth, n)
            if st["bg"] is not None and not st["bg"].done():
                # Background catch-up still running: wait for it, or rebuild from the deepest
                # snapshot (or the image) if that is estimated to be sooner.
                waiting = est_batches(st["done"], st["depth"])
                sid = found["sandbox_id"] if snap_depth else None
                ready = sid is not None and sid in self.warm and self.warm[sid].done()
                rebuild = (0.0 if ready else mean(self.fork_s) if sid else mean(self.start_s))
                rebuild += est_batches(snap_depth, n)
                if rebuild < waiting:
                    stats["rebuilds_instead_of_wait"] += 1
                    await abandon()
                else:
                    waited = time.monotonic()
                    try:
                        await st["bg"]
                    except Exception:
                        pass
                    stats["background_wait_s"] += time.monotonic() - waited
            if st["real"] is not None and st["bg"] is not None and st["bg"].done():
                st["depth"] = st["done"]
            await settle()
            if st["real"] is not None and st["depth"] == n:
                return
            if st["real"] is not None and st["depth"] >= snap_depth:
                start = st["depth"]
            else:
                await stop_real()
                if snap_depth:
                    snap_dir = self.store / found["sandbox_id"]
                    meta_bytes = json.loads((snap_dir / ".tvcache-snap.json").read_text())["external_bytes"]
                    warm_before = stats["warm_forks"]
                    started = time.monotonic()
                    await start_from(snap_dir, meta_bytes, sid=found["sandbox_id"])
                    if stats["warm_forks"] == warm_before:   # only cold forks inform the estimate
                        self.fork_s.append(time.monotonic() - started)
                    stats["forks"] += 1
                else:
                    started = time.monotonic()
                    await start_from(self.images_dir / task, 0)
                    self.start_s.append(time.monotonic() - started)
                start = snap_depth
            for commands in batches[start:n]:
                await run(tbr.run_commands, st["session"], commands, self.timeout_template)
                stats["replayed_batches"] += 1
            st["depth"] = st["done"] = n

        async def lookup(key):
            found = await self.cache.find(task, path + [key])
            return found

        async def release(found):
            if found["sandbox_id"]:
                await self.cache.unref(task, found["sandbox_id"])

        def snapshot_after(node_path):
            """Snapshot in the background: the model keeps generating meanwhile, and the
            sandbox's next command waits only if the copy is not done (`settle`)."""
            st["pending"] = asyncio.create_task(take_snapshot(st["real"], st["session"], node_path))

        async def take_snapshot(real, session, node_path):
            try:
                sid, cost = await run(real.keep_snapshot, self.store, session)
            except Exception as exc:
                print(f"snapshot failed: {exc!r}", flush=True)
                return
            (self.store / sid / ".tvcache-snap.json").write_text(json.dumps(cost))
            stats["snapshots"] += 1
            res = await self.cache.insert(task, node_path, sandbox_id=sid, tool="terminal", snapshot=cost)
            if res["sandbox_inserted"]:
                stats["snapshots_admitted"] += 1
                self.prewarm(sid)
            else:  # bypassed by the policy (or node evicted meanwhile): delete now
                threading.Thread(target=tba.rmtree, args=(self.store / sid,), daemon=True).start()

        stop, response_error = None, False
        try:
            # initial screen: a stateless call at the root
            found = await lookup(PANE_KEY)
            await release(found)
            if found["value"] is not None:
                pane = found["value"]
                stats["hits"] += 1
            else:
                await materialize(found)
                pane = await run(st["session"].capture_pane)
                await self.cache.insert(task, [PANE_KEY], value=pane, tool="pane", mutates_state=False)
                stats["misses"] += 1
            instruction = self.yaml[task]["instruction"]
            messages = [{"role": "user", "content": tbr.PROMPT.format(
                instruction=instruction, response_schema=self.schema, terminal_state=pane)}]
            ids = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False)
            ro = Rollout(prompt_ids=list(ids), group=index)
            for turn in range(self.max_turns):
                budget = self.max_rollout_tokens - ro.response_tokens
                if budget <= 0:
                    stop = "length"
                    break
                seed = int.from_bytes(hashlib.sha256(f"{step}/{task}/{sample}/{turn}".encode()).digest()[:4], "little")
                params = SamplingParams(temperature=self.temperature, top_p=self.top_p, max_tokens=budget,
                                        seed=seed, skip_special_tokens=True)
                out = await trainer.generate(ro.ids, params, f"s{step}-{task}-{sample}-{turn}")
                ro.add(list(out.token_ids), generated=True)
                stats["turns"] += 1
                if out.finish_reason == "length":
                    stop = "length"
                    break
                if not out.token_ids or out.token_ids[-1] != im_end:
                    ro.add([im_end], generated=False)
                response, error = tbr.parse_response(out.text)
                if response is None:
                    stop, response_error = "parse_error", True
                    break
                commands = [c.model_copy(update={"keystrokes": c.keystrokes + "\n"})
                            if tbr.needs_newline(c.keystrokes) else c for c in response.commands]
                if commands:
                    key = json.dumps([[c.keystrokes, c.is_blocking, c.timeout_sec] for c in commands])
                    found = await lookup(key)
                    if found["value"] is not None:
                        await release(found)
                        observation = found["value"]
                        stats["hits"] += 1
                        if self.background_hits:
                            # result now; the same batch runs in this rollout's sandbox in the background
                            path.append(key)
                            batches.append(commands)
                            st["depth"] = len(path)
                            st["bg"] = asyncio.create_task(catch_up(st["bg"], len(path), st["gen"]))
                    else:
                        await materialize(found)
                        await release(found)
                        started = time.monotonic()
                        _, observation = await run(tbr.run_commands, st["session"], commands, self.timeout_template)
                        runtime = time.monotonic() - started
                        self.runtime_s[(task, tuple(path + [key]))] = runtime
                        stats["exec_s"] += runtime
                        stats["misses"] += 1
                        st["depth"] += 1
                        st["done"] = st["depth"]
                        res = await self.cache.insert(task, path + [key], value=observation,
                                                      runtime_ms=runtime * 1000, tool="terminal")
                        stats["admitted"] += res["value_inserted"]
                        # The server's snapshot rule decides; servers without one want them all.
                        if res.get("want_snapshot", res["value_inserted"]):
                            snapshot_after(path + [key])
                    if not (found["value"] is not None and self.background_hits):
                        path.append(key)
                        batches.append(commands)
                else:
                    if st["bg"] is not None:
                        try:
                            await st["bg"]
                        except Exception:
                            pass
                    await settle()
                    observation = await run(st["session"].capture_pane) if st["real"] else ""
                if response.is_task_complete:
                    stop = "task_complete"
                    break
                user = f"\n<|im_start|>user\n{observation}<|im_end|>\n<|im_start|>assistant\n"
                ro.add(tok.encode(user, add_special_tokens=False), generated=False)
            else:
                stop = "max_turns"
            # reward: tests are a stateless call on the final state, cached like any other
            if response_error:
                ro.reward, result = -1.0, None
            else:
                found = await lookup(TESTS_KEY)
                if found["value"] is not None:
                    await release(found)
                    result = json.loads(found["value"])
                    stats["test_cached"] = True
                else:
                    await materialize(found)
                    await release(found)
                    timeout = self.yaml[task].get("max_test_timeout_sec", 180)
                    result = await run(run_tests, task_dir, st["real"], timeout)
                    await self.cache.insert(task, path + [TESTS_KEY], value=json.dumps(result),
                                            runtime_ms=result["test_s"] * 1000, tool="tests",
                                            mutates_state=False)
                ro.reward = 1.0 if result["passed"] else 0.0
            ro.info = dict(task=task, sample=sample, stop=stop, tests=result and result["tests"], **stats)
        except Exception as exc:
            import traceback
            ro = locals().get("ro") or Rollout(prompt_ids=[0], group=index)
            ro.reward = 0.0
            ro.mask = [0] * len(ro.ids)  # do not train on a broken rollout
            ro.info = dict(task=task, sample=sample, stop="error",
                           error="".join(traceback.format_exception_only(exc)).strip()[:500], **stats)
        finally:
            if st["bg"] is not None and not st["bg"].done():
                await abandon()   # unfinished background work must not delay the step's end
            else:
                await stop_real()
        return ro
