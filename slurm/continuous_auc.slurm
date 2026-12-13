#!/bin/bash
# ROC area of continuous outputs (rainfall amount or ensemble mean) on the 2025 broad sample, with the probability-based
# area checked against the bootstrap table (evaluation/continuous_auc.py; CPU).
#   sbatch slurm/continuous_auc.slurm
#SBATCH --job-name=continuous_auc
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
R=$CORRFLOW_CODE
O=$CORRFLOW_OUT/continuous_auc_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/continuous_auc_$SLURM_JOB_ID
mkdir -p $O $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{continuous_auc,paths,era5}.py $0 $P/
echo "Start: $(date -u) | $(hostname) | out $O"
python -u $R/evaluation/continuous_auc.py --boot $CORRFLOW_OUT/bootstrap_70241 --out $O
rc=$?
echo "End: $(date -u) | exit $rc"
exit $rc
