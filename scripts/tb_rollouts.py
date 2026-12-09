"""Capture Terminal-Bench rollouts with the TVCache paper's GRPO step structure, without training.

Fidelity targets (TVCache Table 1/3, Appendix E/G):
  * terminal-bench original-tasks at a pinned commit; easy (64) or medium (120) by task.yaml label.
  * Qwen3-4B-Instruct-2507, 8 rollouts per task, batch 4 tasks, 10 epochs (14B: 4 rollouts, batch 16).
  * One fresh docker-compose sandbox per rollout from the terminal-bench harness; tmux session.
  * Agent loop = Terminus-1 (batches of keystroke commands, JSON CommandBatchResponse) with the
    Appendix G prompt text. Max rollout length 2048 response tokens (generated + observations).
  * All batch*samples rollouts of a step run concurrently; the step ends with the slowest one.

Every keystroke command is a state-mutating tool call. Per command we record keystrokes, blocking
flag, requested timeout, measured wall time, timeout flag, and the terminal output after the batch.
Container start/stop time is recorded per rollout. Steps are written atomically to
<output>/steps/e{epoch}-s{step}.jsonl so reruns resume.
"""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import time
import traceback

PROMPT = """You are an AI assistant tasked with solving command-line tasks in a Linux environment. You will be given a task instruction and the output from previously executed commands. Your goal is to solve the task by providing batches of shell commands.

For each response:
1. Analyze the current state based on any terminal output provided
2. Determine the next set of commands needed to make progress
3. Decide if you need to see the output of these commands before proceeding

Instruction:
{instruction}

Note: You operate directly on the terminal from inside a tmux session. Use tmux keystrokes like `C-x` or `Escape` to interactively navigate the terminal. One thing to be very careful about is handling interactive sessions like less, vim, or git diff. In these cases, you should not wait for the output of the command. Instead, you should send the keystrokes to the terminal as if you were typing them.

You have access to do anything on this machine, assume you can read, write update and delete files, I am giving you complete access to do this. Respond only with json in the given schema, this is the most important thing to do, respond only with the json in the given schema.

Your response must be a JSON object that matches this schema:

{response_schema}

Don't include markdown formatting.

The current terminal state is:
{terminal_state}"""


def epoch_orders(count, epochs, seed):
    """torch RandomSampler with one seeded generator, one permutation per epoch (veRL/SkyRL style)."""
    import torch

    generator = torch.Generator()
    generator.manual_seed(seed)
    return [torch.randperm(count, generator=generator).tolist() for _ in range(epochs)]


def select_tasks(tasks_dir, difficulty):
    import yaml

    chosen = []
    for task_yaml in sorted(tasks_dir.glob("*/task.yaml")):
        if yaml.safe_load(task_yaml.read_text()).get("difficulty") == difficulty:
            chosen.append(task_yaml.parent)
    return chosen


def parse_response(text):
    """Terminus-1 CommandBatchResponse; tolerate a fenced block. Returns (response, error)."""
    from terminal_bench.agents.terminus_1 import CommandBatchResponse

    body = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", body, re.DOTALL)
    if fenced:
        body = fenced.group(1)
    try:
        return CommandBatchResponse.model_validate_json(body), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {str(exc)[:500]}"


SPECIAL_KEY = re.compile(r"(?:[CMS]-\S+|Escape|Tab|BTab|Enter|KPEnter|BSpace|DC|Home|End|PPage|NPage|"
                         r"Up|Down|Left|Right|F\d{1,2}|\^[A-Z\[\]])")


def needs_newline(keys):
    """The paper's prompt drops Terminus's 'append a newline' instruction, so plain commands arrive
    without one and would be typed but never run. Append it unless the keys are a tmux special key."""
    return not re.search(r"[\r\n]$", keys) and not SPECIAL_KEY.fullmatch(keys.strip())


def run_commands(session, commands, timeout_template):
    """Mirror Terminus._execute_commands, timing each command. Returns (records, observation)."""
    records = []
    for command in commands:
        auto_newline = needs_newline(command.keystrokes)
        if auto_newline:
            command = command.model_copy(update={"keystrokes": command.keystrokes + "\n"})
        block = command.is_blocking and not (command.keystrokes.strip().endswith("EOF")
                                             or command.keystrokes.strip().endswith("&"))
        started = time.monotonic_ns()
        timed_out = False
        try:
            session.send_keys(command.keystrokes, block=block, max_timeout_sec=command.timeout_sec)
        except TimeoutError:
            timed_out = True
        ended = time.monotonic_ns()
        records.append(dict(keystrokes=command.keystrokes, auto_newline=auto_newline,
                            is_blocking=command.is_blocking, blocked=block,
                            timeout_sec=command.timeout_sec, start_ns=started, end_ns=ended,
                            wall_s=(ended - started) / 1e9, timed_out=timed_out))
        if timed_out:
            return records, timeout_template.format(timeout_sec=command.timeout_sec, command=command,
                                                    terminal_state=session.capture_pane())
    return records, session.capture_pane()


async def rollout(engine, tokenizer, pool, task_dir, epoch, step, sample, t0, args, out):
    from vllm import SamplingParams
    from terminal_bench.agents.terminus_1 import CommandBatchResponse
    from terminal_bench.handlers.trial_handler import TrialHandler
    from terminal_bench.terminal.terminal import Terminal

    loop = asyncio.get_running_loop()
    trial = f"tcg-{task_dir.name}-e{epoch}-s{sample}-{os.getpid()}"
    handler = TrialHandler(trial_name=trial, input_path=task_dir)
    rec = dict(epoch=epoch, step=step, task_id=task_dir.name, sample=sample, turns=[], status="ok",
               stop_reason=None, backend=args.backend)
    if args.backend == "apptainer":
        from tb_apptainer import ApptainerTerminal

        terminal = ApptainerTerminal(args.images_dir / task_dir.name, args.work_root)
    else:
        handler = TrialHandler(trial_name=trial, input_path=task_dir, output_path=out / "trials")
        terminal = Terminal(
            client_container_name=handler.client_container_name, client_image_name=handler.client_image_name,
            docker_image_name_prefix=handler.docker_image_name_prefix,
            docker_compose_path=handler.task_paths.docker_compose_path,
            sessions_logs_path=handler.trial_paths.sessions_path,
            agent_logs_path=handler.trial_paths.agent_logging_dir,
            no_rebuild=True, cleanup=False, disable_recording=True,
        )
    timeout_template = (Path(__import__("terminal_bench").__file__).parent
                        / "agents/prompt-templates/timeout.txt").read_text()
    schema = json.dumps(CommandBatchResponse.model_json_schema(), indent=2)
    started = time.monotonic_ns()
    pending = None  # (turn, future): snapshot of the state after a command batch

    async def settle():
        # The snapshot runs while the next turn is generated; it only blocks if it outlasts it.
        nonlocal pending
        if pending is None:
            return
        turn, future = pending
        pending = None
        waited = time.monotonic_ns()
        try:
            turn["snapshot"] = await future
        except Exception as exc:
            turn["snapshot"] = dict(error=repr(exc))
        turn["snapshot"]["blocked_s"] = (time.monotonic_ns() - waited) / 1e9

    try:
        boot = time.monotonic_ns()
        await loop.run_in_executor(pool, terminal.start)
        session = await loop.run_in_executor(
            pool, lambda: terminal.create_session("agent", as_configured_user=True))
        rec["sandbox_start_s"] = (time.monotonic_ns() - boot) / 1e9
        rec["sandbox_fork_s"] = getattr(terminal, "fork_s", None)
        pane = await loop.run_in_executor(pool, session.capture_pane)
        messages = [{"role": "user", "content": PROMPT.format(
            instruction=handler.instruction, response_schema=schema, terminal_state=pane)}]
        ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False)
        prompt_tokens = rec["prompt_tokens"] = len(ids)
        for turn_index in range(args.max_turns):
            budget = args.max_rollout_tokens - (len(ids) - prompt_tokens)
            if budget <= 0:
                rec["stop_reason"] = "length"
                break
            seed = int.from_bytes(hashlib.sha256(f"{task_dir.name}/{epoch}/{sample}/{turn_index}".encode()).digest()[:4], "little")
            params = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=budget,
                                    seed=seed, skip_special_tokens=True)
            gen_start = time.monotonic_ns()
            final = None
            async for final in engine.generate({"prompt_token_ids": ids}, params, f"{trial}-{turn_index}"):
                pass
            gen_end = time.monotonic_ns()
            out_ = final.outputs[0]
            turn = dict(turn=turn_index, gen_start_s=(gen_start - t0) / 1e9, gen_end_s=(gen_end - t0) / 1e9,
                        input_tokens=len(ids), output_tokens=len(out_.token_ids),
                        finish_reason=out_.finish_reason, text=out_.text)
            rec["turns"].append(turn)
            messages.append({"role": "assistant", "content": out_.text})
            if out_.finish_reason == "length":
                rec["stop_reason"] = "length"
                break
            response, error = parse_response(out_.text)
            if response is None:  # paper: -1 reward for format errors; the rollout ends
                turn["parse_error"] = error
                rec["stop_reason"] = "parse_error"
                break
            await settle()
            calls, observation = await loop.run_in_executor(
                pool, run_commands, session, response.commands, timeout_template)
            if calls and hasattr(terminal, "snapshot"):
                pending = (turn, loop.run_in_executor(pool, terminal.snapshot))
            for call in calls:
                call["start_s"] = (call.pop("start_ns") - t0) / 1e9
                call["end_s"] = (call.pop("end_ns") - t0) / 1e9
            turn["commands"] = calls
            turn["observation"] = observation
            turn["is_task_complete"] = response.is_task_complete
            if response.is_task_complete:
                rec["stop_reason"] = "task_complete"
                break
            messages.append({"role": "user", "content": observation})
            ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False)
            turn["observation_tokens"] = len(ids) - turn["input_tokens"] - turn["output_tokens"]
        else:
            rec["stop_reason"] = "max_turns"
        await settle()
        rec["response_tokens"] = len(ids) - prompt_tokens
        if hasattr(terminal, "changed_bytes"):
            rec["sandbox_changed_bytes"] = await loop.run_in_executor(pool, terminal.changed_bytes)
    except Exception as exc:  # keep partial rollouts: their command prefixes are valid accesses
        rec["status"] = "error"
        rec["error"] = "".join(traceback.format_exception_only(exc)).strip()
    finally:
        try:
            await settle()  # never delete the sandbox under a running snapshot
        except Exception:
            pass
        stop_start = time.monotonic_ns()
        try:
            await loop.run_in_executor(pool, terminal.stop)
        except Exception as exc:
            rec["stop_error"] = repr(exc)
        rec["sandbox_stop_s"] = (time.monotonic_ns() - stop_start) / 1e9
    rec["start_s"] = (started - t0) / 1e9
    rec["end_s"] = (time.monotonic_ns() - t0) / 1e9
    return rec


async def main_async(args):
    import torch
    from vllm import AsyncEngineArgs
    from vllm import AsyncLLMEngine as Engine
    from terminal_bench.handlers.trial_handler import TrialHandler
    from terminal_bench.terminal.docker_compose_manager import DockerComposeManager

    tasks = select_tasks(args.tasks_dir, args.difficulty)
    if args.task:
        tasks = [t for t in tasks if t.name in set(args.task)]
    if args.backend == "apptainer":  # only tasks whose image was built; the rest wait for Docker
        tasks = [t for t in tasks if (args.images_dir / t.name / ".tcg-image.json").exists()]
        args.work_root.mkdir(parents=True, exist_ok=True)
    images = {}
    if args.backend == "apptainer":
        for t in tasks:
            meta = json.loads((args.images_dir / t.name / ".tcg-image.json").read_text())
            key = f"{meta.get('built_with')}; dpkg force-not-root={meta.get('dpkg_force_not_root', False)}; owner access={meta.get('owner_access')}"
            images[key] = images.get(key, 0) + 1
    orders = epoch_orders(len(tasks), args.epochs, args.shuffle_seed)
    steps_per_epoch = len(tasks) // args.batch_size
    out = args.output
    (out / "steps").mkdir(parents=True, exist_ok=True)
    config = dict(model=str(args.model.resolve()), tasks_dir=str(args.tasks_dir.resolve()),
                  difficulty=args.difficulty, tasks=[t.name for t in tasks], epochs=args.epochs,
                  batch_size=args.batch_size, samples=args.samples, steps_per_epoch=steps_per_epoch,
                  max_rollout_tokens=args.max_rollout_tokens, max_turns=args.max_turns,
                  temperature=args.temperature, top_p=args.top_p, shuffle_seed=args.shuffle_seed,
                  agent="terminus-1 loop + TVCache Appendix G prompt + auto newline", backend=args.backend, images=images)
    config_path = out / "capture-config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise SystemExit("Capture settings differ from existing output; use a new --output")
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    last_step = min(steps_per_epoch, args.max_steps or steps_per_epoch)
    # --epoch-start/--epoch-end let several GPU jobs share one output: every job draws all
    # --epochs task orders from the same seed above and writes disjoint e<epoch>-s<step> files.
    epoch_end = args.epochs if args.epoch_end is None else min(args.epoch_end, args.epochs)
    todo = [(e, s) for e in range(args.epoch_start, epoch_end) for s in range(last_step)
            if not (out / "steps" / f"e{e:02d}-s{s:02d}.jsonl").exists()]
    print(f"{len(tasks)} {args.difficulty} tasks, epochs [{args.epoch_start}, {epoch_end}), "
          f"{len(todo)} steps to capture", flush=True)
    if not todo:
        return
    # Build each task image once; rollouts then start containers with no_rebuild.
    builds = {}
    for task_dir in (tasks if args.backend == "docker" else []):
        handler = TrialHandler(trial_name=f"tcg-build-{task_dir.name}", input_path=task_dir)
        started = time.monotonic()
        try:
            DockerComposeManager(client_container_name=handler.client_container_name,
                                 client_image_name=handler.client_image_name,
                                 docker_image_name_prefix=handler.docker_image_name_prefix,
                                 docker_compose_path=handler.task_paths.docker_compose_path).build()
            builds[task_dir.name] = dict(ok=True, seconds=time.monotonic() - started)
        except Exception as exc:
            builds[task_dir.name] = dict(ok=False, seconds=time.monotonic() - started, error=repr(exc)[:500])
        print(f"build {task_dir.name}: {builds[task_dir.name]}", flush=True)
    (out / "builds.json").write_text(json.dumps(builds, indent=2) + "\n")
    engine = Engine.from_engine_args(AsyncEngineArgs(
        model=str(args.model.resolve()), dtype="bfloat16", max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization, max_num_seqs=args.batch_size * args.samples,
        enable_prefix_caching=True, seed=0, disable_log_stats=False,
    ))

    async def log_stats():  # "GPU KV cache usage" lines for the memory check
        while True:
            await asyncio.sleep(10)
            try:
                await engine.do_log_stats()
            except Exception:
                return

    stats_task = asyncio.create_task(log_stats())
    tokenizer = engine.get_tokenizer()
    if asyncio.iscoroutine(tokenizer):
        tokenizer = await tokenizer
    pool = ThreadPoolExecutor(max_workers=args.batch_size * args.samples * 2, thread_name_prefix="sandbox")
    meta = dict(host=os.uname().nodename, gpu=torch.cuda.get_device_name(0),
                slurm_job_id=os.environ.get("SLURM_JOB_ID"), cpus=os.cpu_count())
    for epoch, step in todo:
        chosen = [tasks[i] for i in orders[epoch][step * args.batch_size:(step + 1) * args.batch_size]]
        t0 = time.monotonic_ns()
        records = await asyncio.gather(*(rollout(engine, tokenizer, pool, task_dir, epoch, step, k, t0, args, out)
                                         for task_dir in chosen for k in range(args.samples)))
        step_wall = (time.monotonic_ns() - t0) / 1e9
        failed = [r for r in records if r["status"] != "ok"]
        if len(failed) > len(records) // 2:  # keep going: partial data beats a dead job
            print(f"WARNING e{epoch:02d}-s{step:02d}: {len(failed)} rollouts failed, e.g. {failed[0]['error']}", flush=True)
        for rec in records:
            rec["step_wall_s"] = step_wall
            rec["meta"] = meta
        path = out / "steps" / f"e{epoch:02d}-s{step:02d}.jsonl"
        partial = path.with_suffix(".partial")
        partial.write_text("".join(json.dumps(r) + "\n" for r in records))
        partial.replace(path)
        cmds = sum(len(t.get("commands", [])) for r in records for t in r["turns"])
        stops = {}
        for r in records:
            stops[r["stop_reason"]] = stops.get(r["stop_reason"], 0) + 1
        print(f"e{epoch:02d}-s{step:02d}: {len(records)} rollouts, {cmds} commands, {len(failed)} errors, "
              f"stops {stops}, {step_wall:.1f}s", flush=True)
    stats_task.cancel()
    pool.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tasks-dir", type=Path, required=True, help="terminal-bench original-tasks")
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"], required=True)
    parser.add_argument("--task", action="append", help="restrict to these task IDs (smoke tests)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=["docker", "apptainer"], default="docker")
    parser.add_argument("--images-dir", type=Path, help="apptainer: prebuilt task sandboxes")
    parser.add_argument("--work-root", type=Path, help="apptainer: node-local dir for rollout forks")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--epoch-start", type=int, default=0, help="first epoch this job captures")
    parser.add_argument("--epoch-end", type=int, default=None, help="one past the last epoch (default --epochs)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--max-rollout-tokens", type=int, default=2048)
    parser.add_argument("--max-turns", type=int, default=50, help="Terminus-1 max_episodes")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--shuffle-seed", type=int, default=1, help="veRL data.seed default")
    parser.add_argument("--max-steps", type=int, default=0, help="capture only the first N steps of each epoch")
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
