# Real workload trace benchmarks

The workload harness records model turns and ordered tool calls. For an offline
policy comparison, run capture with the live cache disabled so each tool call
has a directly measured execution cost. Reuse one exported trace across
policies and keep model seeds, task IDs, and the database revision in the run
metadata. Live cache-on trials answer end-to-end questions such as GPU waiting
and tool latency under concurrency.

## Capture on a GPU host

The Python entry points run on a GPU workstation, inside a container, or in a
cluster allocation. Install PyTorch and vLLM builds compatible with the host's
GPU and driver, plus PyArrow for SQL and PyYAML for Terminal-Bench. Follow the
[vLLM GPU installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/).
NVIDIA Blackwell GPUs such as B200 require a CUDA 12.8 or newer build and a
compatible host driver. Select a matched vLLM and PyTorch build for that host.

Run SkyRL-SQL directly with explicit local paths.

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/sql_batch_bench.py \
    --model "$SQL_MODEL" --dataset "$SQL_PARQUET" --databases "$SQL_DATABASE_DIR" \
    --output "$SQL_OUTPUT" --seconds 300 --concurrency 48
```

Use `--seconds 0` to finish all assigned rollouts. For several independent SQL
workers, expose one GPU to each process, supply a distinct zero-based `--rank`
and the same `--world-size`, and use an individual `--output` per worker and
one shared `--checkpoint-dir`. Adapt the worker placement to your scheduler.
The memory fraction and context limit are configurable. Use
`--no-gpu-sampling` for SQL if NVIDIA telemetry is unavailable in the runtime.
EgoSchema and Terminal-Bench accept `--tensor-parallel-size` for serving a
model across multiple visible GPUs. Start with a small capture to verify
the installed inference backend and model fit.

## Capture on Perlmutter

The launchers use a workspace at `$SCRATCH/tvcache-workloads` by default.
Set `TVCACHE_WORKLOAD_DIR` to use another directory. Prepare
`sql-data/train.parquet`, the SQLite databases under `sql-data/data/`, and
`sql-env/bin/python` with PyTorch, Transformers, PyArrow, and tvclient. The
batched runner also needs a working GPU build of vLLM. The launchers use a
locally cached Qwen2.5-Coder-7B-Instruct snapshot. For the cache-enabled smoke
test, build the Rust server and point `TVCACHE_SERVER_BIN` to the binary if
it is outside the workload directory's `fork-target/debug/` directory.
Set `MODEL_SNAPSHOT` to the local weights directory to override the default.

From the repository root, choose the Slurm launcher for the capture you need.

```bash
sbatch -A "$GPU_ACCOUNT" scripts/sql-smoke.sbatch
sbatch -A "$GPU_ACCOUNT" --time=00:15:00 --export=ALL,TRACE_SQL_MODE=batch,TRACE_CAPTURE_ONLY=1 scripts/sql-smoke.sbatch
sbatch -A "$GPU_ACCOUNT" scripts/sql-batch-4gpu.sbatch
```

The smoke test runs two rollouts. The single-GPU batch benchmark admits up
to 48 concurrent rollouts for five minutes after warmup. The four-GPU
launcher assigns disjoint tasks to each GPU and defaults to 653 tasks,
five rollouts per task, and ten passes with fixed model weights. It writes
completed rollouts into `sql-paper-vllm-rollouts` under the workload
directory. Resubmitting the same capture skips completed checkpoints.
Only reuse a checkpoint directory for the same model and capture settings.

## Capture Terminal-Bench and EgoSchema

Use a Python environment with a GPU build of vLLM and PyYAML for Terminal-Bench.
Pass the local model weights directory with `--model`. Run inside an existing
GPU allocation on your cluster.

```bash
python scripts/capture_tcg.py terminal-bench --model "$TERMINAL_MODEL" \
    --dataset "$TERMINAL_BENCH/original-tasks" --task hello-world \
    --rollouts 2 --output "$TERMINAL_CAPTURE"

python scripts/capture_tcg.py egoschema --model "$EGO_MODEL" \
    --dataset "$EGO_SCHEMA/processed_videos.json" --task "$VIDEO_ID" \
    --video-url "$VIDEOAGENT_URL" --context-length 32768 \
    --rollouts 2 --output "$EGO_CAPTURE"
```

The Terminal-Bench adapter supports `hello-world` and `heterogeneous-dates`.
It uses their published instructions and fixtures with read, write, and list
tools in a fresh workspace per rollout. This is a file-operation trace
benchmark. Paper-scale Terminal-Bench requires its container harness and
benchmark verifiers.

EgoSchema requires a running VideoAgent sandbox API with access to the matching
video files and tool model weights. Configure those paths on the server.
The capture driver creates a fresh sandbox per rollout and records successful
tool calls and tool execution time. Video loading and preprocessing extend the
stateful prefix. Video analysis calls use the current prefix. Provider costs,
sandbox snapshot timings, and snapshot sizes are outside this capture.

Both adapters save completed rollout files and export `replay/events.jsonl`
and `replay/nodes.jsonl`. Use `python -m tvcache_eval validate "$CAPTURE/replay"`
before policy replay.

## Replay a SkyRL-SQL capture

```bash
python scripts/export_sql_trace.py "$RUN_DIR" "$TRACE_DIR"
python -m tvcache_eval validate "$TRACE_DIR"
cargo run --release --bin replay -- "$TRACE_DIR" both 1 "--decisions=$TRACE_DIR/decisions"
```

For a batched run, pass the directory containing the rollout checkpoints
as the input and add `--checkpoints --model-revision "$MODEL_REVISION"`.
Take the snapshot revision from the run metrics. Completed rollouts with
zero tool calls contribute to the checkpoint count and have no replay accesses.

The exporter uses the existing replay schema. The manifest identifies the
source as real model rollouts. Deliberate verification replays are excluded.
All SQLite calls are read-only and have no stateful parent or snapshot.
Exported keys use the replay canonical encoding, so charged sizes account for
the change in key length. Old captures without tool timestamps use cumulative
recorded durations as an approximation. New captures use monotonic start
timestamps. The exporter reports its process CPU time, wall time, and output
bytes.

## Measure overhead

`scripts/sample_resources.py` samples named process PIDs for RAM, CPU, and
disk I/O, and can optionally record GPU utilization, power, and VRAM to CSV.
These samples describe process or device usage. The replay report tracks
callback wall time, candidate construction and application time, and the
original enforcer's combined time separately. Use the same budget and trace for
each policy. Run an additional live stateful workload to measure sandbox
memory and snapshot, fork, and restore costs.
