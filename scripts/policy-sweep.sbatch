#!/bin/bash
# Final policy sweep: one refresh_tvcache.py process per (workload, policy), all in parallel.
#   sbatch --export=ALL,POLICIES="lru gdsf",WORKLOADS="skysql-fold0:2+8+32" scripts/policy-sweep.sbatch
# Workloads: the two held-out SQL halves at 2/8/32 MiB (= 4/16/32 MiB on the full trace) and
# Terminal-Bench easy/medium at 512/1024/2048 MiB, each scored with the policies fitted on the
# other half / trace (final-sweep/policy-files.json). Combined result+snapshot budget, paper
# snapshot rule for baselines, background snapshot creation. Outputs: final-sweep/runs/W-P/.
# Merge and plot: python3 scripts/plot_policy_sweep.py (see final-sweep/README after merging).
#SBATCH --job-name=policy-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=48
#SBATCH --mem=192G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
W="${TVCACHE_WORKLOAD_DIR:-$HOME/scratch/tvcache-workloads}"
cd "$SLURM_SUBMIT_DIR"
py="$W/analysis-env/bin/python"
F="$W/final-sweep"
policies="${POLICIES:-original fifo lru lfu lfu-persistent linear mlp linear-fit gdsf}"
workloads="${WORKLOADS:-skysql-fold0:2,8,32 skysql-fold1:2,8,32 terminalbench_easy_temp1:512,1024,2048 terminalbench_medium_temp1:512,1024,2048}"
RUNS="${RUNS:-runs}"            # output folder under final-sweep/
EXTRA="${EXTRA:-}"               # extra refresh flags, e.g. "--hit-execution background --prefork"
mkdir -p "$F/$RUNS"
for spec in $workloads; do
    spec="${spec//+/,}"   # budgets may be written 2+8+32 (sbatch --export splits on commas)
    name="${spec%%:*}"
    for policy in $policies; do
        out="$F/$RUNS/$name-$policy"
        if [ -s "$out/summary.csv" ]; then echo "skip $name $policy"; continue; fi
        (
            "$py" scripts/refresh_tvcache.py --rollouts "$F/rollouts" --policy-files "$F/${POLICY_FILES:-policy-files.json}" \
                --workload "$spec" --policies "$policy" --snapshot-rule "${RULE:-paper}" --snapshot-timing async \
                --hardware off --plots speedup $EXTRA --output "$out" > "$out.log" 2>&1
            echo "$(date +%T) $name $policy exit $? $(tail -n 1 "$out.log" | cut -c1-120)"
        ) &
    done
done
wait
echo "all done $(date +%T)"
