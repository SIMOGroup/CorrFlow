#!/bin/bash
# Ground check against Thailand's HII hourly rain gauges, 2025 (evaluation/gauges.py; CPU). Needs the whole-year
# predictions of predict_2025.slurm.   sbatch --dependency=afterok:<predict_2025 job> slurm/gauges.slurm
#SBATCH --job-name=gauges
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
R=$CORRFLOW_CODE
D=$CORRFLOW_OUT/gauges_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/gauges_$SLURM_JOB_ID
mkdir -p $D $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{gauges,scores,paths,era5,independent}.py $CORRFLOW_DATA/independent/hii/README.md $0 $P/
echo "Start: $(date -u) | $(hostname) | out $D"
python -u $R/evaluation/gauges.py --out $D
rc=$?
echo "End: $(date -u) | exit $rc"
exit $rc
