#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH --gpus=1
#SBATCH --cpus-per-task=32
#SBATCH --time=00:04:00
#SBATCH --job-name=tcg-sql
set -eu
bench_scripts="${TVCACHE_BENCH_SCRIPTS:-${SLURM_SUBMIT_DIR:?}/scripts}"
export TVCACHE_WORKLOAD_DIR="${TVCACHE_WORKLOAD_DIR:-$SCRATCH/tvcache-workloads}"
cd "$TVCACHE_WORKLOAD_DIR"
if [ -n "${TRACE_TASKS_PER_SHARD:-}" ]; then
    export TRACE_TASK_START=$((SLURM_ARRAY_TASK_ID * TRACE_TASKS_PER_SHARD))
    export TRACE_TASK_END=$((TRACE_TASK_START + TRACE_TASKS_PER_SHARD))
fi
export HF_HOME="$SCRATCH/huggingface" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TRACE_DIR="$PWD/sql-run-$SLURM_JOB_ID"
mkdir -p "$TRACE_DIR"
repo="$HF_HOME/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct"
export MODEL_SNAPSHOT="${MODEL_SNAPSHOT:-$repo/snapshots/$(cat "$repo/refs/main")}"
server_pid=
model_pid=
sampler_pid=
cleanup() {
    for pid in "$sampler_pid" "$model_pid" "$server_pid"; do
        if [ -n "$pid" ]; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [ "${TRACE_CAPTURE_ONLY:-0}" != "1" ]; then
    server_bin="${TVCACHE_SERVER_BIN:-$TVCACHE_WORKLOAD_DIR/fork-target/debug/tvcache}"
    TVCACHE_BIND=127.0.0.179:7878 "$server_bin" --eviction-policy=none >"$TRACE_DIR/server.log" 2>&1 &
    server_pid=$!
    sleep 1
    kill -0 "$server_pid"
fi
case "${TRACE_SQL_MODE:-smoke}" in
    smoke) runner=sql_smoke.py ;;
    batch) runner=sql_batch_bench.py ;;
    *) echo "Unknown SQL mode: $TRACE_SQL_MODE" >&2; exit 2 ;;
esac
sql-env/bin/python "$bench_scripts/$runner" &
model_pid=$!
server_arg=()
if [ -n "$server_pid" ]; then
    server_arg=(--process "cache_server=$server_pid")
fi
sql-env/bin/python "$bench_scripts/sample_resources.py" --until-pid "$model_pid" --process "model_client=$model_pid" "${server_arg[@]}" >"$TRACE_DIR/process-resources.jsonl" &
sampler_pid=$!
model_status=0
wait "$model_pid" || model_status=$?
model_pid=
sampler_status=0
wait "$sampler_pid" || sampler_status=$?
sampler_pid=
if [ "$model_status" -ne 0 ]; then
    exit "$model_status"
fi
exit "$sampler_status"
