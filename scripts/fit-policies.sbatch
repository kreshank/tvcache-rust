#!/bin/bash
# Fit / tune / train the cache policies on TRAIN data only (CPU-bound replays).
#   sbatch --export=ALL,WORKLOAD=sql scripts/fit-policies.sbatch
#   sbatch --export=ALL,WORKLOAD=tb  scripts/fit-policies.sbatch
# SQL: per 2-fold half (fold0, fold1) at 2/8 MiB (= 4/16 MiB on the full trace).
# TB:  cross-trace (fit on easy -> test medium, fit on medium -> test easy) at 512/1024/2048 MiB,
#      combined result+snapshot budget, paper snapshot rule, background snapshot creation.
# Steps per unit: linear (fit_linear) -> GDSF (tune_gdsf) -> MLP (es_mlp, from the linear fit).
# Finished outputs are kept, so a resubmission continues where it stopped.
# Env: ONLY=TAG (one unit: sql-fold0|sql-fold1|tb-from-easy|tb-from-medium), STEPS="linear gdsf mlp",
#      ES_SIGMA, ES_LR, ES_PAIRS, ES_ITERS (evolution strategies for the MLP),
#      COST="--hit-execution background --prefork" (cost model for every objective).
# WORKLOAD=tbfold: Terminal-Bench 2-fold by task inside each trace (tb-easy-fold0/1, tb-medium-fold0/1)
#      at 256/512/1024 MiB per half (= 512/1024/2048 MiB on the full trace).
#SBATCH --job-name=fit-policies
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=96
#SBATCH --mem=192G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
W="${TVCACHE_WORKLOAD_DIR:-$HOME/scratch/tvcache-workloads}"
cd "$SLURM_SUBMIT_DIR"
py="$W/analysis-env/bin/python"
M="$W/splits/manifests"
O="$W/policy-dev/fit"
mkdir -p "$O"
workload="${WORKLOAD:?set WORKLOAD=sql|tb}"
cpus="$SLURM_CPUS_PER_TASK"
steps="${STEPS:-linear gdsf mlp}"
only="${ONLY:-}"

run() {  # run NAME OUTPUT CMD...: skip when OUTPUT exists, log to $O/NAME.log
    local name=$1 output=$2; shift 2
    if [ -s "$output" ]; then echo "skip $name (have $output)"; return; fi
    echo "start $name $(date +%T)"
    "$@" > "$O/$name.log" 2>&1
    echo "done  $name $(date +%T): $(tail -n 1 "$O/$name.log")"
}

unit() {  # unit TAG SPLIT BUDGETS SNAPSHOT_FLAG GDSF_TRAIN WORKERS [MLP_SPLIT MLP_BUDGETS]
    local tag=$1 split=$2 budgets=$3 snap=$4 gdsf_train=$5 workers=$6
    local mlp_split=${7:-$2} mlp_budgets=${8:-$3}
    if [ -n "$only" ] && [ "$only" != "$tag" ]; then return; fi
    # GDSF tuning is independent of the linear -> MLP chain: run it alongside
    [[ " $steps " == *" gdsf "* ]] && run "gdsf-$tag" "$O/gdsf-$tag.json" \
        "$py" -m tvcache_learn.tune_gdsf $snap ${COST:-} --train "$gdsf_train" --jobs "$((workers / 2))" \
        --out "$O/gdsf-$tag.json" &
    [[ " $steps " == *" linear "* ]] && run "linear-$tag" "$O/linear-$tag.json" \
        "$py" -m tvcache_learn.fit_linear "$split" $snap ${COST:-} --budgets-mib $budgets \
        --samples 32 --refine 2 --steps 0.5 0.2 0.05 --top 1 --workers "$workers" --out "$O/linear-$tag.json"
    # MLP: two hidden layers, from the linear fit
    [[ " $steps " == *" mlp "* ]] && run "mlp2-$tag" "$O/mlp2-$tag.json" \
        "$py" -m tvcache_learn.es_mlp "$mlp_split" $snap --budgets-mib $mlp_budgets --init-linear "$O/linear-$tag.json" \
        --hidden 32 32 --iters "${ES_ITERS:-40}" --pairs "${ES_PAIRS:-16}" --sigma "${ES_SIGMA:-0.01}" \
        --lr "${ES_LR:-0.005}" ${ES_EXTRA:-} ${COST:-} --workers "$workers" --out "$O/mlp2-$tag.json"
    wait
    return 0
}

R="$HOME/dev/tvcache-rollouts"
if [ "$workload" = sql ]; then
    for k in 0 1; do
        # MLP trains on 25% of the train tasks (MLP scoring over ~10^4 candidates per eviction is slow)
        unit "sql-fold$k" "$M/sql2-fold$k.json" "2 8" "" "$W/splits/sql-2fold/fold$k/train:2,8" \
            "$([ -n "$only" ] && echo "$cpus" || echo "$((cpus / 2))")" "$M/sql2-fold$k-sub.json" "1 2" &
    done
elif [ "$workload" = tbfold ]; then
    for w in easy medium; do
        for k in 0 1; do
            unit "tb-$w-fold$k" "$M/tb-$w-fold$k.json" "256 512 1024" "--snapshots" \
                "$W/splits/tb-$w-2fold/fold$k/train:256,512,1024" \
                "$([ -n "$only" ] && echo "$cpus" || echo "$((cpus / 4))")" &
        done
    done
else
    share="$([ -n "$only" ] && echo "$cpus" || echo "$((cpus / 2))")"
    unit "tb-from-easy" "$M/tb-from-easy.json" "512 1024 2048" "--snapshots" \
        "$R/terminalbench_easy_temp1/replay:512,1024,2048" "$share" &
    unit "tb-from-medium" "$M/tb-from-medium.json" "512 1024 2048" "--snapshots" \
        "$R/terminalbench_medium_temp1/replay:512,1024,2048" "$share" &
fi
wait
echo "all done $(date +%T)"
ls -la "$O"
