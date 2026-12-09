"""Export sql_rollouts.py step files to the Rust replay schema.

Steps are laid end to end in (epoch, step) order using each step's measured wall time, so the
trace follows one sequential training timeline even when epochs were captured on different GPUs.
Within a step, accesses keep their measured tool start times. Partial rollouts (status=error)
keep the calls they completed. Invalid actions issue no database call and are skipped.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from export_sql_trace import export


def flatten(capture, staged):
    files = sorted((capture / "steps").glob("e*-s*.jsonl"))
    if not files:
        raise SystemExit(f"No step files under {capture / 'steps'}")
    offset_s, origin_ns, count = 0.0, 1_000_000_000_000_000_000, 0
    with (staged / "events.jsonl").open("w") as out:
        for path in files:
            records = [json.loads(line) for line in path.open()]
            for rec in records:
                for turn in rec["turns"]:
                    call = turn.get("tool")
                    if not call or call["kind"] != "sql":
                        continue
                    start_s = offset_s + call["exec_start_s"]
                    out.write(json.dumps(dict(
                        event="tool", phase="sample", task_id=rec["task_id"], epoch=rec["epoch"],
                        rollout=rec["sample"], turn=turn["turn"], kind="sql", sql=call["sql"], hit=False,
                        result=call["result"], sql_wall_s=call["exec_wall_s"], total_s=call["exec_wall_s"],
                        unix_ns=origin_ns + round((start_s + call["exec_wall_s"]) * 1e9),
                    )) + "\n")
                    count += 1
            offset_s += max(rec["step_wall_s"] for rec in records)
    return len(files), count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="sql_rollouts.py --output directory")
    parser.add_argument("output", type=Path, help="new replay trace directory")
    args = parser.parse_args()
    config = json.loads((args.capture / "capture-config.json").read_text())
    with TemporaryDirectory(prefix=f"{args.capture.name}-", dir=args.capture) as folder:
        steps, calls = flatten(args.capture, Path(folder))
        export(Path(folder), args.output, checkpoints=True,
               model_revision=Path(config["model"]).name, workload="skyrl-sql")
    manifest_path = args.output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(source_run=args.capture.name, steps=steps, sql_calls=calls,
                    event_time_basis="steps laid end to end; measured tool starts within each step",
                    capture_config=config)
    manifest.pop("completed_rollouts", None)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("events", "nodes", "steps", "sql_calls")}))


if __name__ == "__main__":
    main()
