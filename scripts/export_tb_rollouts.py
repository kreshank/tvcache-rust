"""Export tb_rollouts.py step files to the Rust replay schema.

Each keystroke command is one state-mutating tool call, so a rollout is a chain in the task's TCG.
The cache key is the full command object (keystrokes, is_blocking, timeout_sec): identical
keystrokes with a different timeout can observe different terminal state. Terminus captures the
pane once per batch, so the batch observation is charged to the batch's last command and earlier
commands carry an empty result. Steps are laid end to end in (epoch, step) order using measured
step wall time; within a step, accesses keep their measured command start times.

Snapshots: when the capture measured one after a batch (turn["snapshot"]), the batch's last node
gets snapshot_candidate: external_bytes = bytes written since the fork, create_ms = diff scan +
copy-on-write clone, restore_ms = clone + instance boot. A node keeps its first measurement.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from export_sql_trace import export

SNAPSHOT_HANDLE_BYTES = 64  # resident pointer to the external snapshot (same as the synthetic traces)


def flatten(capture, staged):
    files = sorted((capture / "steps").glob("e*-s*.jsonl"))
    if not files:
        raise SystemExit(f"No step files under {capture / 'steps'}")
    offset_s, origin_ns, count = 0.0, 1_000_000_000_000_000_000, 0
    with (staged / "events.jsonl").open("w") as out:
        for path in files:
            records = [json.loads(line) for line in path.open()]
            for rec in records:
                # restoring a snapshot = clone it (measured clone_s) + start an instance on it
                boot_s = max(0.0, (rec.get("sandbox_start_s") or 0) - (rec.get("sandbox_fork_s") or 0))
                for turn in rec["turns"]:
                    commands = turn.get("commands", [])
                    for index, call in enumerate(commands):
                        last = index == len(commands) - 1
                        start_s = offset_s + call["start_s"]
                        extra = {}
                        snap = turn.get("snapshot") if last else None
                        if snap and "bytes" in snap and "clone_error" not in snap:
                            extra["snapshot_candidate"] = dict(
                                external_bytes=snap["bytes"], handle_bytes=SNAPSHOT_HANDLE_BYTES,
                                create_ms=1000 * (snap["scan_s"] + snap["clone_s"]),
                                restore_ms=1000 * (snap["clone_s"] + boot_s))
                        out.write(json.dumps(dict(**extra,
                            event="tool", phase="sample", task_id=rec["task_id"], epoch=rec["epoch"],
                            rollout=rec["sample"], turn=turn["turn"], hit=False,
                            tool_call=dict(tool="terminal", mutates_state=True, arguments=dict(
                                keystrokes=call["keystrokes"], is_blocking=call["is_blocking"],
                                timeout_sec=call["timeout_sec"])),
                            result=turn.get("observation", "") if last else "",
                            tool_wall_s=call["wall_s"], total_s=call["wall_s"],
                            unix_ns=origin_ns + round((start_s + call["wall_s"]) * 1e9),
                        )) + "\n")
                        count += 1
            offset_s += max(rec["step_wall_s"] for rec in records)
    return len(files), count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="tb_rollouts.py --output directory")
    parser.add_argument("output", type=Path, help="new replay trace directory")
    args = parser.parse_args()
    config = json.loads((args.capture / "capture-config.json").read_text())
    with TemporaryDirectory(prefix=f"{args.capture.name}-", dir=args.capture) as folder:
        steps, calls = flatten(args.capture, Path(folder))
        export(Path(folder), args.output, checkpoints=True,
               model_revision=Path(config["model"]).name, workload=f"terminal-bench-{config['difficulty']}")
    manifest_path = args.output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(source_run=args.capture.name, steps=steps, commands=calls,
                    event_time_basis="steps laid end to end; measured command starts within each step",
                    capture_config=config)
    manifest.pop("completed_rollouts", None)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("events", "nodes", "steps", "commands")}))


if __name__ == "__main__":
    main()
