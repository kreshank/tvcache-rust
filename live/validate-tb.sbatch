#!/bin/bash
# Live validation on Terminal-Bench easy: GRPO with a cache policy (or none) on every tool call.
# One A100 80GB per run (Qwen3-4B: vLLM and LoRA training share the GPU).
#   sbatch --export=ALL,POLICY=none live/validate-tb.sbatch
#   sbatch --export=ALL,POLICY=linear:FILE live/validate-tb.sbatch
# Same tasks, seeds, schedule and hardware for every arm. Overrides: POLICY, BUDGET (bytes), STEPS, OUT.
# Cache: results and snapshots share BUDGET (default 1 GiB), the paper's snapshot rule, snapshots
# taken in the background, hits returned at once and run in the rollout's sandbox in the background,
# one warm fork kept per admitted snapshot.
#SBATCH --job-name=live-val-tb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=128G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
W="${TVCACHE_WORKLOAD_DIR:-$HOME/scratch/tvcache-workloads}"
repo="$SLURM_SUBMIT_DIR"
py="$W/tb-gpu-env/bin/python"
export PATH="$W/tb-gpu-env/bin:$PATH"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 VLLM_NO_USAGE_STATS=1
policy="${POLICY:?set POLICY=none|linear:FILE|mlp:FILE}"
tag="${TAG:-${policy%%:*}}"
out="${OUT:-$W/live-val/tbeasy-$tag-$SLURM_JOB_ID}"
tasks="$W/splits/live-final/tbeasy-tasks.json"
mkdir -p "$out"
local="/scratch/$USER/tcg-tb"
work="$local/live-$SLURM_JOB_ID"
mkdir -p "$work"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -lms 5000 > "$out/gpu.csv" &
smi=$!
trap 'kill $smi 2>/dev/null || true; chmod -R u+rwX "$work" 2>/dev/null || true; rm -rf "$work" || true' EXIT

# Unpack only this run's task images on the node (shared by concurrent runs on the node).
sifs="$work/sifs"; mkdir -p "$sifs"
for t in $("$py" -c "import json,sys; print(' '.join(json.load(open(sys.argv[1]))))" "$tasks"); do
    ln -s "$W/tb-images-sif/$t.sif" "$sifs/$t.sif"; ln -s "$W/tb-images-sif/$t.json" "$sifs/$t.json"
done
mkdir -p "$local"
flock "$local/prepare.lock" "$py" "$repo/scripts/tb_fetch_images.py" prepare \
    --sif-dir "$sifs" --images "$local/images-docker" --threads 8

# 8 held-out easy tasks (2-fold half 0's test set), 2 tasks x 8 samples per step, 4 steps per epoch, 4 epochs.
"$py" "$repo/live/train.py" tb \
    --model "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554" \
    --tasks-dir "$W/downloads/terminal-bench/original-tasks" --images-dir "$local/images-docker" --work-root "$work" \
    --task-file "$tasks" --batch-size 2 --group 8 --epochs 4 --max-steps "${STEPS:-16}" --lr 5e-5 --seed 42 \
    --server-bin "$repo/target/release/tvcache" --cache-policy "$policy" \
    --cache-capacity-bytes "${BUDGET:-1073741824}" --combined-budget --snapshot-rule paper \
    --background-hits --prefork --gpu-memory-utilization 0.35 --output "$out"
echo "done: $out"
