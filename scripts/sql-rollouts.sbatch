#!/bin/bash
# SkyRL-SQL capture (inference only) with the TVCache paper's GRPO step structure.
# One GPU per task; ranks split epochs.
#   sbatch scripts/sql-rollouts.sbatch                # all 10 epochs, 1 GPU
#   sbatch --ntasks=2 scripts/sql-rollouts.sbatch     # 2 GPUs, 5 epochs each
#   --export=ALL,SQL_CONCURRENT_EPOCHS=3 runs 3 epochs side by side per GPU (same steps, fuller KV cache)
#   sbatch --time=00:30:00 --export=ALL,SQL_MAX_STEPS=1,SQL_OUTPUT=... scripts/sql-rollouts.sbatch
#SBATCH --job-name=tcg-sql
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=8G
#SBATCH --time=24:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
repo="${SLURM_SUBMIT_DIR:?}"
W="${TVCACHE_WORKLOAD_DIR:-$HOME/scratch/tvcache-workloads}"
out="${SQL_OUTPUT:-$W/sql-rollouts/skysql_temp1}"
model="${MODEL_SNAPSHOT:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242}"
mkdir -p "$out/logs"

# SQLite on NFS adds jittery latency to tool timings; the 70 MB of databases go to node-local disk.
local_db="${TMPDIR:-/tmp}/tcg-sql-$SLURM_JOB_ID"
srun --ntasks-per-node=1 --ntasks="$SLURM_NNODES" bash -c "mkdir -p '$local_db' && cp -r '$W/sql-data/data' '$local_db/'"
trap 'srun --ntasks-per-node=1 --ntasks="$SLURM_NNODES" rm -rf "$local_db" || true' EXIT

export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 PYTHONHASHSEED=0 VLLM_NO_USAGE_STATS=1
export W out model local_db
srun --gpus-per-task=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" bash -c '
  log="$out/logs/rank-$SLURM_PROCID-$SLURM_JOB_ID"
  nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -lms 2000 > "$log.gpu.csv" &
  smi=$!
  "$W/sql-env/bin/python" "$SLURM_SUBMIT_DIR/scripts/sql_rollouts.py" \
    --model "$model" --dataset "$W/sql-data/train.parquet" --databases "$local_db/data" \
    --output "$out" --max-steps "${SQL_MAX_STEPS:-0}" --sql-threads "${SQL_THREADS:-12}" \
    --concurrent-epochs "${SQL_CONCURRENT_EPOCHS:-1}" --temperature "${SQL_TEMPERATURE:-0.6}" >> "$log.log" 2>&1
  status=$?
  kill $smi
  exit $status'
