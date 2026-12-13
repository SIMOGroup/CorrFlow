#!/bin/bash
# Block-bootstrap intervals and paired differences for the basin and gauge results (evaluation/independent_bootstrap.py;
# CPU), from the outputs of basin_scores.slurm and gauges.slurm: day blocks, and a 5-day-block sensitivity check.
#   sbatch slurm/independent_bootstrap.slurm        LIMIT=5: 5 resamples only (a check of the job)
#   BASINS=<basin_scores folder> SHUFFLE=<seed>: the shuffled-aggregation check (basins from that folder, gauge daily
#   totals with permuted member labels)
#SBATCH --job-name=independent_bootstrap
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
R=$CORRFLOW_CODE
E=$CORRFLOW_OUT
O=$E/independent_bootstrap${SHUFFLE:+_shuffled}_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/independent_bootstrap_$SLURM_JOB_ID
mkdir -p $O $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{independent_bootstrap,basin_scores,scores}.py $0 $P/
ARGS=(--basins ${BASINS:-$E/basin_scores_69495} --basin-file $E/basins_69196/basins_L5.npz --gauges $E/gauges_69492 --n-boot ${LIMIT:-2000} ${SHUFFLE:+--shuffle-members $SHUFFLE})
echo "Start: $(date -u) | $(hostname) | out $O"
rc=0
python -u $R/evaluation/independent_bootstrap.py "${ARGS[@]}" --out $O/independent.csv > $O/block1.log 2>&1 & p1=$!
python -u $R/evaluation/independent_bootstrap.py "${ARGS[@]}" --block-days 5 --out $O/independent_block5.csv > $O/block5.log 2>&1 & p2=$!
wait $p1 || rc=1; wait $p2 || rc=1
tail -3 $O/block1.log $O/block5.log
echo "End: $(date -u) | exit $rc"
exit $rc
