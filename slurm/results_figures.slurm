#!/bin/bash
# Results figures and the performance-cost table (evaluation/results_figures.py; CPU): calibration, tradeoff, costtable
# from the scores and bootstrap tables, and the power spectra from the saved predictions of the broad sample.
#   sbatch slurm/results_figures.slurm             (FIGS="calibration" sbatch ... for a subset)
#SBATCH --job-name=results_figures
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
R=$CORRFLOW_CODE
O=$CORRFLOW_OUT/figures_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/results_figures_$SLURM_JOB_ID
mkdir -p $O $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{results_figures,bootstrap,paths,era5}.py $0 $P/
echo "Start: $(date -u) | $(hostname) | out $O"
python -u $R/evaluation/results_figures.py --out $O --figures ${FIGS:-calibration tradeoff costtable spectra}
rc=$?
echo "End: $(date -u) | exit $rc"
exit $rc
