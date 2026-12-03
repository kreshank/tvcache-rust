"""Sample Linux processes and optionally NVIDIA GPUs for a benchmark run."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def sample_process(pid):
    base = Path(f"/proc/{pid}")
    status = dict(line.split(":", 1) for line in (base / "status").read_text().splitlines())
    stat = (base / "stat").read_text().rsplit(")", 1)[1].split()
    try:
        io = dict(line.split(":", 1) for line in (base / "io").read_text().splitlines())
    except (FileNotFoundError, PermissionError):
        io = {}
    return {
        "rss_kib": int(status["VmRSS"].split()[0]),
        "rss_high_water_kib": int(status["VmHWM"].split()[0]),
        "threads": int(status["Threads"]),
        "cpu_s": (int(stat[11]) + int(stat[12])) / os.sysconf("SC_CLK_TCK"),
        "read_bytes": int(io["read_bytes"]) if "read_bytes" in io else None,
        "write_bytes": int(io["write_bytes"]) if "write_bytes" in io else None,
    }


def gpu_command(device_uuid, interval_ms):
    return [
        "stdbuf", "-oL", "nvidia-smi", "-i", device_uuid,
        "--query-gpu=timestamp,uuid,utilization.gpu,power.draw,memory.used,memory.total,utilization.memory",
        "--format=csv,noheader,nounits", "-lms", str(interval_ms),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--until-pid", type=int, required=True)
    parser.add_argument("--process", action="append", default=[], metavar="LABEL=PID")
    parser.add_argument("--interval-ms", type=int, default=200)
    parser.add_argument("--gpu")
    parser.add_argument("--gpu-csv", type=Path)
    args = parser.parse_args()
    if args.interval_ms < 1 or args.until_pid < 1 or bool(args.gpu) != bool(args.gpu_csv):
        parser.error("provide a positive PID and interval, and pair --gpu with --gpu-csv")
    try:
        pids = {label: int(pid) for label, pid in (item.split("=", 1) for item in args.process)}
        if any(not label or pid < 1 for label, pid in pids.items()):
            raise ValueError
    except ValueError:
        parser.error("--process requires LABEL=PID")
    gpu = None
    if args.gpu:
        with args.gpu_csv.open("w") as output:
            gpu = subprocess.Popen(gpu_command(args.gpu, args.interval_ms), stdout=output)
    try:
        while Path(f"/proc/{args.until_pid}/status").exists():
            sample = {"monotonic_ns": time.monotonic_ns(), "unix_ns": time.time_ns()}
            for label, pid in pids.items():
                try:
                    sample[label] = sample_process(pid)
                except (FileNotFoundError, ProcessLookupError, PermissionError, KeyError):
                    continue
            print(json.dumps(sample), flush=True)
            time.sleep(args.interval_ms / 1000)
    finally:
        if gpu is not None:
            gpu.terminate()
            gpu.wait()


if __name__ == "__main__":
    main()
