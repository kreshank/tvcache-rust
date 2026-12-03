"""Capture cache-disabled Terminal-Bench file tasks or EgoSchema VideoAgent rollouts."""
import argparse
import asyncio
from contextlib import asynccontextmanager
from functools import partial
from inspect import isawaitable
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory
import time
from urllib.request import Request, urlopen
from uuid import uuid4

from export_sql_trace import export


FILE_TASKS = {
    "hello-world": {},
    "heterogeneous-dates": {
        f"task-deps/daily_temp_sf_{kind}.csv": f"daily_temp_sf_{kind}.csv"
        for kind in ("high", "low")
    },
}
VIDEO_TOOLS = {
    "load_video_into_sandbox", "preprocess", "object_memory_querying",
    "segment_localization", "caption_retrieval", "visual_question_answering",
}
VIDEO_WRITES = {"load_video_into_sandbox", "preprocess"}


def file_tool(workspace, name, args):
    if name == "list_files":
        return sorted(p.name for p in workspace.iterdir())
    if name not in {"read_file", "write_file"}:
        raise ValueError("Unknown file tool")
    path = PurePosixPath(args["path"])
    if path.is_absolute():
        path = path.relative_to("/app")
    if len(path.parts) != 1 or path.name in {"", ".."}:
        raise ValueError("Use a filename directly under /app")
    target = workspace / path.name
    if name == "write_file":
        text = args["text"]
        if not isinstance(text, str) or len(text) > 100_000:
            raise ValueError("Expected text with at most 100,000 characters")
        target.write_text(text)
        return "File written"
    offset, limit = args.get("offset", 0), args.get("limit", 8000)
    if type(offset) is not int or type(limit) is not int or not 0 <= offset <= 100_000 or not 1 <= limit <= 8000:
        raise ValueError("Invalid read offset or limit")
    with target.open() as stream:
        stream.seek(0)
        stream.read(offset)
        return stream.read(limit)


@asynccontextmanager
async def terminal_session(task_dir):
    with TemporaryDirectory(prefix="tcg-terminal-") as folder:
        workspace = Path(folder)
        for source, name in FILE_TASKS[task_dir.name].items():
            shutil.copyfile(task_dir / source, workspace / name)

        async def invoke(name, arguments):
            return file_tool(workspace, name, arguments), name == "write_file"

        yield invoke


def video_post(base_url, timeout, method, payload):
    request = Request(f"{base_url.rstrip('/')}/{method}", json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        data = json.load(response)
    if data.get("error") or data.get("success") is False:
        raise RuntimeError(f"VideoAgent {method} failed: {data.get('error', 'unknown error')}")
    return data


@asynccontextmanager
async def video_session(base_url, timeout, video):
    sandbox = {"sandbox_id": f"tcg-{uuid4().hex}"}
    await asyncio.to_thread(video_post, base_url, timeout, "start", sandbox)
    try:
        async def invoke(name, arguments):
            if name not in VIDEO_TOOLS:
                raise ValueError("Unknown VideoAgent tool")
            argument = arguments.get("input", "")
            if not isinstance(argument, str):
                raise ValueError("Expected a string input")
            if name == "load_video_into_sandbox" and argument != video:
                raise ValueError("Use the assigned video filename")
            data = await asyncio.to_thread(
                video_post, base_url, timeout, "execute",
                dict(sandbox, command=name, argument=argument),
            )
            return data["result"], name in VIDEO_WRITES

        yield invoke
    finally:
        await asyncio.to_thread(video_post, base_url, timeout, "stop", sandbox)


def tasks_for(args):
    if args.workload == "terminal-bench":
        import yaml

        for task_id in args.task or FILE_TASKS:
            if task_id not in FILE_TASKS:
                raise ValueError(f"Unsupported file-operation task: {task_id}")
            task_dir = args.dataset / task_id
            question = yaml.safe_load((task_dir / "task.yaml").read_text())["instruction"]
            tools = ('Tools: list_files({}), read_file({"path":"...", "offset":0, "limit":8000}), '
                     'write_file({"path":"...", "text":"..."}). Work inside /app.')
            yield task_id, f"{question}\n{tools}", partial(terminal_session, task_dir)
        return

    rows = {row["video_id"]: row for row in json.loads(args.dataset.read_text())}
    tools = ("Call load_video_into_sandbox with the exact video filename, then preprocess. "
             "Analysis tools: object_memory_querying and segment_localization take a question "
             "or description. caption_retrieval takes '(start, end)' with at most 15 segments. "
             "visual_question_answering takes \"('question', segment)\". The tools use 2-second segments. "
             'Put each tool argument in {"input":"..."}. Use an empty string for preprocess.')
    for task_id in args.task or rows:
        row = rows[task_id]
        video = row["video_file"]
        options = "\n".join(f"{key}. {text}" for key, text in sorted(row["options"].items()))
        prompt = f"Video: {video}\n{row['question']}\n{options}\n{tools}\nUse the option number as the final answer."
        yield task_id, prompt, partial(video_session, args.video_url, args.tool_timeout, video)


async def collect(prompt, invoke, generate, task_id, epoch, repeat, max_turns):
    events = []
    conversation = [
        {"role": "system", "content": 'Return one JSON object per turn: {"tool":"name","arguments":{}} '
                                      'or {"answer":"final answer"}. Wait for the result before further calls.'},
        {"role": "user", "content": prompt},
    ]
    for turn in range(max_turns):
        text = await generate(conversation, f"{task_id}-{epoch}-{repeat}-{turn}")
        conversation.append({"role": "assistant", "content": text})
        match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text.strip(), re.DOTALL)
        try:
            action = json.loads(match[1] if match else text)
            if not isinstance(action, dict):
                raise ValueError("Expected a JSON object")
            if "answer" in action and "tool" not in action:
                return events
            name, arguments = action["tool"], action["arguments"]
            if not isinstance(name, str) or not isinstance(arguments, dict):
                raise ValueError("Expected a tool name and an arguments object")
            started = time.perf_counter()
            result, mutates = await invoke(name, arguments)
            duration = time.perf_counter() - started
            observation = json.dumps(result, ensure_ascii=False, sort_keys=True)
            events.append(dict(
                event="tool", phase="sample", task_id=task_id, rollout=repeat, epoch=epoch,
                hit=False, tool_call=dict(tool=name, arguments=arguments, mutates_state=mutates),
                result=observation, tool_wall_s=duration, total_s=duration, unix_ns=time.time_ns(),
            ))
        except (ValueError, KeyError, FileNotFoundError) as exc:
            observation = json.dumps({"error": str(exc)})
        conversation.append({"role": "user", "content": observation})
    return events


async def run(args):
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    from vllm.inputs import TokensPrompt

    checkpoint_dir = args.output / "completed"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "capture-config.json"
    config = {key: str(value.resolve()) if isinstance(value, Path) else value
              for key, value in vars(args).items() if key != "output"}
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Use a new output directory when capture settings change")
    elif any(checkpoint_dir.iterdir()):
        raise ValueError("Existing checkpoints have no capture configuration")
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    replay = args.output / "replay"
    if (replay / "manifest.json").is_file():
        print(f"Replay trace already exported to {replay}", flush=True)
        return
    if replay.exists():
        raise ValueError(f"Existing incomplete replay output: {replay}")

    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=str(args.model.resolve()), dtype="bfloat16", max_model_len=args.context_length,
        max_num_seqs=1, enable_prefix_caching=True, tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
    ))
    tokenizer = engine.get_tokenizer()
    if isawaitable(tokenizer):
        tokenizer = await tokenizer
    params = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=args.turn_tokens)

    async def generate(messages, request_id):
        tokens = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
        final = None
        async for final in engine.generate(TokensPrompt(prompt_token_ids=tokens), params, request_id):
            pass
        if final is None:
            raise RuntimeError("Inference did not return a response")
        return final.outputs[0].text

    for epoch in range(args.epochs):
        for task_id, prompt, session in tasks_for(args):
            if not re.fullmatch(r"[A-Za-z0-9_-]+", task_id):
                raise ValueError("Unexpected task ID")
            for repeat in range(args.rollouts):
                checkpoint = checkpoint_dir / f"{epoch:02d}-{task_id}-{repeat:02d}.jsonl"
                if checkpoint.exists():
                    continue
                async with session() as invoke:
                    events = await collect(prompt, invoke, generate, task_id, epoch, repeat, args.turns)
                partial = checkpoint.with_suffix(".partial")
                partial.write_text("".join(json.dumps(event) + "\n" for event in events))
                partial.replace(checkpoint)
                print(f"{checkpoint.stem}: {len(events)} tool calls", flush=True)
    with TemporaryDirectory(prefix="export-", dir=args.output) as folder:
        staged = Path(folder) / "replay"
        export(checkpoint_dir, staged, checkpoints=True,
               model_revision=args.model.resolve().name, workload=args.workload)
        staged.rename(replay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", choices=["terminal-bench", "egoschema"])
    parser.add_argument("--model", type=Path, required=True, help="local vLLM model weights directory")
    parser.add_argument("--dataset", type=Path, required=True, help="Terminal-Bench tasks directory or EgoSchema processed_videos.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", action="append", help="task ID or video ID, repeat to select multiple")
    parser.add_argument("--video-url", help="running VideoAgent sandbox server URL")
    parser.add_argument("--tool-timeout", type=float, default=300)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--rollouts", type=int, default=1)
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--turn-tokens", type=int, default=1024)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    args = parser.parse_args()
    if not args.model.is_dir() or min(args.epochs, args.rollouts, args.turns, args.context_length,
                                      args.turn_tokens, args.tensor_parallel_size) < 1:
        parser.error("provide a local model directory and positive run limits")
    if args.workload == "egoschema" and not args.video_url:
        parser.error("--video-url is required for EgoSchema")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
