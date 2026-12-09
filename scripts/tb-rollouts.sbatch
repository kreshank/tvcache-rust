#!/bin/bash
# Terminal-Bench capture (inference only) with the TVCache paper's GRPO step structure, Apptainer backend.
#   sbatch --export=ALL,TB_DIFFICULTY=easy scripts/tb-rollouts.sbatch
#   TB_IMAGES=release uses images built with docker on GitHub Actions (tb_fetch_images.py fetch first).
#   TB_MAX_STEPS=1 for smoke tests. Settings: Qwen3-4B-Instruct-2507, 8 rollouts, batch 4, 10 epochs.
#   TB_EPOCH_START/TB_EPOCH_END split the epochs over several jobs writing to the same TB_OUTPUT
#   (same task orders; capture-config.json must match, so all jobs must see the same task images).
#SBATCH --job-name=tcg-tb
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=192G
#SBATCH --time=48:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
W="${TVCACHE_WORKLOAD_DIR:-$HOME/scratch/tvcache-workloads}"
difficulty="${TB_DIFFICULTY:?set TB_DIFFICULTY=easy|medium}"
out="${TB_OUTPUT:-$W/tb-rollouts/qwen3-4b-$difficulty-apptainer}"
model="${MODEL_SNAPSHOT:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554}"
local="/scratch/$USER/tcg-tb"   # node-local disk; images are cached per node across jobs
mkdir -p "$out/logs" "$local"
py="$W/tb-gpu-env/bin/python"
export PATH="$W/tb-gpu-env/bin:$PATH"   # vLLM/flashinfer JIT compile needs ninja from the env
tasks="$W/downloads/terminal-bench/original-tasks"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 VLLM_NO_USAGE_STATS=1
if [ "${TB_IMAGES:-replay}" = "release" ]; then
    # images built by `docker compose build` on GitHub Actions, fetched once to $W/tb-images-sif
    images="$local/images-docker"
    # several capture jobs can land on one node and share its image cache: prepare under a lock
    flock "$local/prepare.lock" "$py" "$SLURM_SUBMIT_DIR/scripts/tb_fetch_images.py" prepare \
        --sif-dir "$W/tb-images-sif" --images "$images" --threads 8 2>&1 | tee -a "$out/logs/build-$SLURM_JOB_ID.log"
else
    # Dockerfile replay as the calling user (tasks needing root are skipped)
    images="$local/images"
    "$py" "$SLURM_SUBMIT_DIR/scripts/tb_apptainer.py" --tasks-dir "$tasks" --difficulty "$difficulty" \
        --images "$images" --cache "$local/base" --threads 4 \
        --report "$out/builds-$SLURM_JOB_ID.json" 2>&1 | tee -a "$out/logs/build-$SLURM_JOB_ID.log"
fi
log="$out/logs/capture-$SLURM_JOB_ID"
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -lms 2000 > "$log.gpu.csv" &
smi=$!
# sandbox copies keep read-only dirs: restore owner write before removing
trap 'kill $smi 2>/dev/null || true; chmod -R u+rwX "$local/rollouts-$SLURM_JOB_ID" 2>/dev/null; rm -rf "$local/rollouts-$SLURM_JOB_ID" || true' EXIT
"$py" "$SLURM_SUBMIT_DIR/scripts/tb_rollouts.py" --backend apptainer \
    --images-dir "$images" --work-root "$local/rollouts-$SLURM_JOB_ID" \
    --model "$model" --tasks-dir "$tasks" --difficulty "$difficulty" --output "$out" \
    --max-steps "${TB_MAX_STEPS:-0}" --epoch-start "${TB_EPOCH_START:-0}" ${TB_EPOCH_END:+--epoch-end "$TB_EPOCH_END"} --gpu-memory-utilization "${TB_GPU_MEM:-0.85}" ${TB_EXTRA_ARGS:-} >> "$log.log" 2>&1
