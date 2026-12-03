#!/bin/bash
#SBATCH -A m4999_g
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
#SBATCH --job-name=tcg-sql-batch4

set -eu
export TVCACHE_BENCH_SCRIPTS="${TVCACHE_BENCH_SCRIPTS:-${SLURM_SUBMIT_DIR:?}/scripts}"
export TVCACHE_WORKLOAD_DIR="${TVCACHE_WORKLOAD_DIR:-$SCRATCH/tvcache-workloads}"
cd "$TVCACHE_WORKLOAD_DIR"
export HF_HOME="$SCRATCH/huggingface" HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
model="$HF_HOME/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct"
export MODEL_SNAPSHOT="${MODEL_SNAPSHOT:-$model/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242}"
export TRACE_CHECKPOINT_DIR="${TRACE_CHECKPOINT_DIR:-$PWD/sql-paper-vllm-rollouts}"
export TRACE_BATCH_CONCURRENCY="${TRACE_BATCH_CONCURRENCY:-48}"
export TRACE_BATCH_SECONDS="${TRACE_BATCH_SECONDS:-0}"
export TRACE_EPOCHS="${TRACE_EPOCHS:-10}" TRACE_PER_TASK="${TRACE_PER_TASK:-5}"
export SQL_JOB_OUTPUT="$PWD/sql-batch-$SLURM_JOB_ID"
mkdir -p "$SQL_JOB_OUTPUT" "$TRACE_CHECKPOINT_DIR"
exec 9>"$TRACE_CHECKPOINT_DIR/.capture.lock"
if ! flock -n 9; then
    echo "Another capture job is using $TRACE_CHECKPOINT_DIR" >&2
    exit 1
fi

srun --gpus-per-task=1 --cpu-bind=cores --label bash -c '
    set -eu
    export TRACE_DIR="$SQL_JOB_OUTPUT/rank-$SLURM_PROCID"
    mkdir -p "$TRACE_DIR"
    exec sql-env/bin/python "$TVCACHE_BENCH_SCRIPTS/sql_batch_bench.py"
'
