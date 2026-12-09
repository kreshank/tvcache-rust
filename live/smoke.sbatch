#!/bin/bash
# Live GRPO + TVCache smoke test on one GPU (a few steps; small cache budgets so the policy evicts).
#   sbatch --export=ALL,WORKLOAD=sql live/smoke.sbatch
#   sbatch --export=ALL,WORKLOAD=tb  live/smoke.sbatch
# Overrides: POLICY (lru), STEPS, OUT.
#SBATCH --job-name=live-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
W="${TVCACHE_WORKLOAD_DIR:-$HOME/scratch/tvcache-workloads}"
repo="$SLURM_SUBMIT_DIR"
py="$W/tb-gpu-env/bin/python"
export PATH="$W/tb-gpu-env/bin:$PATH"   # ninja for vLLM/flashinfer JIT
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 VLLM_NO_USAGE_STATS=1
workload="${WORKLOAD:?set WORKLOAD=sql|tb}"
policy="${POLICY:-lru}"
out="${OUT:-$W/live-smoke/$workload-$policy-$SLURM_JOB_ID}"
mkdir -p "$out"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -lms 5000 > "$out/gpu.csv" &
smi=$!
local="/scratch/$USER/tcg-tb"
work="$local/live-$SLURM_JOB_ID"
trap 'kill $smi 2>/dev/null || true; chmod -R u+rwX "$work" 2>/dev/null || true; rm -rf "$work" || true' EXIT

if [ "$workload" = sql ]; then
    # 16 tasks, 8 prompts x 5 samples per step, 2 steps per epoch: tasks recur every 2 steps,
    # so both learning and cross-epoch cache reuse show up within a few steps.
    "$py" "$repo/live/train.py" sql \
        --model "$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-7B-Instruct/snapshots/c03e6d358207e414f1eca0bb1891e29f1db0e242" \
        --dataset "$W/sql-data/train.parquet" --databases "$W/sql-data/data" --max-tasks 16 \
        --batch-size 8 --group 5 --epochs 6 --max-steps "${STEPS:-12}" --lr 5e-5 \
        --server-bin "$repo/target/release/tvcache" --cache-policy "$policy" --cache-capacity-bytes 65536 \
        --gpu-memory-utilization 0.35 --output "$out"
else
    images="$local/images-docker"
    flock "$local/prepare.lock" "$py" "$repo/scripts/tb_fetch_images.py" prepare \
        --sif-dir "$W/tb-images-sif" --images "$images" --threads 8
    mkdir -p "$work"
    # 4 easy tasks with mixed outcomes, 2 tasks x 8 samples per step, 2 steps per epoch.
    "$py" "$repo/live/train.py" tb \
        --model "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554" \
        --tasks-dir "$W/downloads/terminal-bench/original-tasks" --images-dir "$images" --work-root "$work" \
        --task fix-permissions --task cpp-compatibility --task pandas-sql-query --task log-summary \
        --batch-size 2 --group 8 --epochs 3 --max-steps "${STEPS:-6}" --lr 5e-5 \
        --server-bin "$repo/target/release/tvcache" --cache-policy "$policy" \
        --cache-capacity-bytes 262144 --snapshot-capacity-bytes $((2 * 1024 * 1024 * 1024)) \
        --gpu-memory-utilization 0.35 --output "$out"
fi
echo "done: $out"
