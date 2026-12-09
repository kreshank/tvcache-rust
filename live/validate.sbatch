#!/bin/bash
# Live validation: GRPO on SkyRL-SQL with a cache policy (or none) on every tool call.
# Two A100 80GB per run: vLLM samples on GPU 0, LoRA training on GPU 1.
#   sbatch --export=ALL,POLICY=none live/validate.sbatch
#   sbatch --export=ALL,POLICY=lru  live/validate.sbatch
# Same tasks, seeds, schedule and hardware for every arm. Overrides: POLICY, BUDGET (bytes), STEPS, OUT.
#SBATCH --job-name=live-val
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
W="${TVCACHE_WORKLOAD_DIR:-$HOME/scratch/tvcache-workloads}"
repo="$SLURM_SUBMIT_DIR"
py="$W/tb-gpu-env/bin/python"
export PATH="$W/tb-gpu-env/bin:$PATH"   # ninja for vLLM/flashinfer JIT
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 VLLM_NO_USAGE_STATS=1
policy="${POLICY:?set POLICY=none|lru|gdsf[:params.json]}"
tag="${TAG:-${policy%%:*}}"
out="${OUT:-$W/live-val/sql-$tag-$SLURM_JOB_ID}"
mkdir -p "$out"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -lms 5000 > "$out/gpu.csv" &
smi=$!
trap 'kill $smi 2>/dev/null || true' EXIT

# 64 held-out tasks (TASKS, default: SQL 2-fold half 0's test set), 16 prompts x 5 samples per step,
# 4 steps per epoch, 5 epochs.
# Every executed query pays a 55 ms database round trip; cache hits are local.
"$py" "$repo/live/train.py" sql \
    --model "$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242" \
    --dataset "$W/sql-data/train.parquet" --databases "$W/sql-data/data" \
    --task-list "${TASKS:-$W/splits/live-final/sql-tasks.json}" \
    --batch-size 16 --group 5 --epochs 5 --max-steps "${STEPS:-20}" --lr 5e-5 --seed 42 \
    --sql-latency-ms 55 \
    --server-bin "$repo/target/release/tvcache" --cache-policy "$policy" \
    --cache-capacity-bytes "${BUDGET:-4194304}" \
    --gpu-memory-utilization 0.85 --train-device 1 --output "$out"
echo "done: $out"
