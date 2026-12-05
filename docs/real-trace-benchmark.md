# Real workload trace benchmarks

## Refresh the complete replay report

Run `scripts/refresh_tvcache.py` from the repository with Python 3.10 or newer
and matplotlib. Edit `WORKLOADS` and `SNAPSHOTS` at the top of the script to set
your defaults. The default sweep uses 512, 1024, and 2048 MiB for each of the
three captured workloads and runs all seven policy configurations. It reads all
available trace events and carries cache state across epochs. A shared limit
charges both result entries and retained snapshots. Set `--no-snapshots` for
result-only replay. Read-only SQL has no snapshot candidates in either mode.

```sh
cargo build --release --bin replay
python3 scripts/refresh_tvcache.py \
  --rollouts ../tvcache-rollouts \
  --model results/learned-1g-val/models/small-belady.json \
  --output results/tvcache-refresh
```

Use `--workload terminalbench_easy_temp1:512,1024` to select a workload and
override its MiB limits. Repeat `--workload` to select several workloads.
`--replay` accepts a prebuilt binary and `--limit-events` is available for
short smoke tests. `--archive` embeds a previously generated standalone HTML
report in an expandable section. To keep the already compiled gallery, pass
`--archive results/tvcache-report.html` when it is available.

The refresh writes the checked benchmark data to `benchmark.json` and CSVs,
one PNG and PDF per figure, one-sentence plot analyses, and a self-contained
`report.html`. Plots are organized in `scripts/tvcache_report/plots/` by policy
outcome, storage, and hardware. Regenerate only the desired groups or named
plots from saved data.

```sh
python3 scripts/refresh_tvcache.py --list-plots
python3 scripts/refresh_tvcache.py --plots-only --plots phases footprint ratios
python3 scripts/refresh_tvcache.py --plots-only --serve --port 8765
```

The server binds to `127.0.0.1`. Forward the port with
`ssh -L 8765:127.0.0.1:8765 YOUR_SSH_HOST` and open
`http://127.0.0.1:8765/report.html` in your browser.

### Sweep CPU/cache and GPU budget ratios

The default hardware mode measures the two CPU replay backends and adds CUDA
when a GPU is assigned. On a GPU allocation, build with `--features cuda-replay`
and select `--hardware cuda` to require CUDA results. The default ratios are
0%, 0.005%, 0.025%, and 0.1%, with an uncapped CUDA control. Supply
`--gpu-percent 0 0.005 0.025 0.1` to override them. For example, at a 1 GiB
logical cache budget, 0.025% permits about 262 KiB of GPU scorer buffers.

The Rust runner accepts the resulting hard limit as `--gpu-budget-bytes=N`.
The limit includes model weights, candidate rows, queued metadata updates,
reduction and result buffers, and the temporary overlap when replacing a
device buffer. It excludes CUDA context memory and host staging. The GPU copy
holds scoring metadata, while the logical denominator also counts any external
snapshots. A decision that cannot fit the GPU cap runs on the compact CPU path.
The resident backend retains pending changes so it can resume GPU scoring
when the candidate table fits. The report plots cap fallbacks, device-buffer
peaks, eviction latency, and speedup. It validates decisions and rejects
unexpected CUDA fallbacks.

For the hardware comparisons, use a basic, uncapped score MLP without
incoming-entry protection. Cache lookup and GPU idle time require live runs.
Supply a measured CSV with `--plots-only --plots live --live-csv PATH` to add
those figures to the saved replay report. CSV rows identify a `workload`,
`cache_budget_mib`, and `baseline`. Optional measurements are
`lookup_hit_p95_us`, `lookup_miss_p95_us`, `gpu_idle_pct`,
`rollouts_per_gpu_hour`, `peak_rss_mib`, and `peak_hbm_mib`. Leave unavailable
measurements blank. Each row's workload and budget must already be in the
saved replay data.

The workload harness records model turns and ordered tool calls. For an offline
policy comparison, run capture with the live cache disabled so each tool call
has a directly measured execution cost. Reuse one exported trace across
policies and keep model seeds, task IDs, and the database revision in the run
metadata. Live cache-on trials answer end-to-end questions such as GPU waiting
and tool latency under concurrency.

## Evaluate captured rollouts

The default suite uses three fixed-weight inference captures from temperature-1
rollouts. Place the workload directories next to the repository under
`../tvcache-rollouts`, or pass `--rollouts-root DIR`. Each workload has a
`replay/` directory containing `manifest.json`, `events.jsonl`, and
`nodes.jsonl`. Only those exports are needed for evaluation.

| Workload directory | Captured rollouts | Tool-call events | Unique nodes |
| --- | ---: | ---: | ---: |
| `skysql_temp1` | 32,000 | 115,744 | 66,332 |
| `terminalbench_easy_temp1` | 4,480 | 21,189 | 16,587 |
| `terminalbench_medium_temp1` | 8,640 | 42,617 | 35,662 |

Replay reports count rollouts with at least one tool call. The manifest's
legacy `tvcache-synthetic-v1` format identifier describes the shared replay
schema. The source and capture configuration identify the workload.

```sh
cargo build --release --bin replay
python3 -m tvcache_eval validate ../tvcache-rollouts/*/replay
python3 scripts/benchmark_compatibility.py
python3 scripts/plots/plots_all.py
```

The sweep starts every policy/budget run with an empty cache. It compares the
Rust policies with independent Python scoring of their decisions and includes
Python no-cache/LRU/LFU references with values and optional snapshots.

[The default budget config](../configs/rollout-budgets.json) keeps the 0 and
33 MiB controls and adds three pressure points per workload. Those points
span roughly one-eighth to one-half of the catalog's logical cache-entry bytes.

| Workload | Tool-cache budgets (MiB) |
| --- | --- |
| SkyRL-SQL | 0, 4, 8, 16, 33 |
| Terminal-Bench Easy | 0, 2, 4, 8, 33 |
| Terminal-Bench Medium | 0, 4, 8, 16, 33 |

Pass `--config FILE` to use another JSON mapping keyed by workload name.
An unlisted workload uses zero and approximately 1/32, 1/8, 1/4, 1/2, and all
of its catalog, rounded up to MiB. Select captures with `--datasets` or pass
replay directories with `--traces`. The `--budgets-mib` flag overrides the
cache grid for every selected workload.

Each workload can also set `external_budget_mib` to cap snapshot storage
separately from cache memory. The default config sets zero for read-only
SkyRL-SQL and leaves Terminal-Bench uncapped. Use `--external-budget-mib` to
override those settings for a run. Resolved cache and external storage budgets
are recorded per workload in `run.json`.

Results go to `results/rollout-replay` by default. `summary.csv` covers
capacity, hit rates, evictions, and modeled tool time. `epochs.csv` compares
cache reuse by captured epoch, including unlimited exact-history references
with carry-over and per-epoch resets. Decision logs and scoring reports sit
under each workload and capacity. The graphs and their CSV exports go to
`results/plots/rollout-replay`.

SkyRL-SQL is read-only. Terminal-Bench adds stateful prefixes and recorded
snapshot size, creation time, and restore time. Replay uses the runtime
recorded for each unique node, including when that node is accessed again.
Time savings model tool work and reconstruction, with zero default cache
overheads. These captures have no tool prices. They model fixed-weight
rollout replay and do not measure RL training wall time or GPU idle time.

### Audit read-only SQL against a flat cache

Use the same trace and byte budget for Rust tree LRU and a flat LRU keyed by
task and SQL query. The audit reconstructs each logical charge from the
serialized key, recorded result length, and 33 bytes of fixed fields. It
compares hits, admissions, and ordered victim lists for every access.

```sh
cargo run --release --bin replay -- ../tvcache-rollouts/skysql_temp1/replay \
  lru 32 --decisions=results/flat-sql-baseline/tree-32mib
python3 -m scripts.benchmark_flat_sql ../tvcache-rollouts/skysql_temp1/replay 32 \
  --tree-decisions results/flat-sql-baseline/tree-32mib/lru.decisions.jsonl \
  --raw-steps ../tvcache-rollouts/skysql_temp1/raw/steps
```

For a short pressure test, use a 1 MiB budget and pass `--limit-events=8000`
to both commands. If the raw capture is available, `--raw-steps` verifies
call counts and UTF-8 result lengths for the full capture, including when
the replay is limited to a prefix. The audit applies to read-only SQL traces
with one fixed database per task. Its sizes are logical charges. Use live
server RSS to measure heap and allocator overhead.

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

## Measure eviction execution time

Use the same basic score MLP for both replay backends. Compact replay maintains
candidate inputs on access, insertion, and removal. It still computes recency
at selection time. Separate setup, metadata maintenance, candidate building,
selection, and removal from trace-estimated tool savings.

```sh
cargo build --release --bin replay
python3 scripts/benchmark_hierarchy.py \
  --traces ../tvcache-rollouts/terminalbench_easy_temp1/replay \
  --budgets-mib 2 33 --output results/hierarchy-cpu/benchmark.json
python3 scripts/plots/plots_hierarchy.py results/hierarchy-cpu/benchmark.json \
  --output results/hierarchy-cpu/plots
```

The driver checks the complete decision log and victim sequence against CPU
reference. Use the 33 MiB run as the no-eviction control. Use smaller budgets
to select cases with enough evictions for latency percentiles. To bound a
pilot run, use `--limit-events` and verify that the prefix still creates pressure.

### Measure CPU/GPU transfers on one GPU

Build with an NVIDIA CUDA toolkit and run on a GPU allocation. The optional
feature defaults to A100 (`CUDA_ARCH=sm_80`). Set `NVCC` to select a toolkit
compiler and `CUDA_ARCH` to target another GPU.

```sh
cargo build --release --bin replay --features cuda-replay
python3 scripts/benchmark_hierarchy.py \
  --traces ../tvcache-rollouts/skysql_temp1/replay \
    ../tvcache-rollouts/terminalbench_easy_temp1/replay \
    ../tvcache-rollouts/terminalbench_medium_temp1/replay \
  --budgets-mib 1 2 4 8 16 32 --limit-events 8000 --repeats 2 \
  --backends cpu-reference cpu-compact gpu-upload gpu-resident \
  --output results/hierarchy-a100-budget-sweep/benchmark.json
```

The comparison uses a basic, uncapped score MLP without incoming-entry
protection. CUDA supports ReLU and identity layers, with up to eight layers
of width 64. The CPU keeps authoritative candidate state and applies
removals. Both GPU modes upload model parameters once. Full-upload copies
all current candidate rows per eviction. Resident mode keeps those rows
in GPU memory and transfers changed slots, including removals that move
another slot. Only the victim rank returns to the host.

CUDA events measure host-to-device copies, device work (including delta
application and victim reduction), and device-to-host copies on one stream.
Host timing also captures packing, synchronization wait, and end-to-end
eviction. Synchronization wait overlaps the measured device phases. Startup,
including the initial weights upload, is in the setup timing. Device
allocation or growth during replay is included in host selection time.
The direct runner records CPU fallback after a GPU failure. The benchmark
rejects fallback runs and requires decision parity for each cell.

Run `scripts/plots/plots_hierarchy.py` on the resulting benchmark JSON.
The phase plot groups eviction p95 by candidate count. The comparison plot
shows replay time, eviction p95, transfer volume, and CUDA stream times
on a base-2 budget axis with ticks at each tested budget. Its CSV also reports
setup time, p50/p99 eviction latency, host packing and synchronization time,
and the number of eviction samples. Zero-eviction runs have no eviction
percentiles. Use the compact
CPU and resident GPU curves at comparable candidate counts to assess any
crossover.
