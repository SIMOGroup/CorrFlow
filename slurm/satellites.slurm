#!/bin/bash
# The satellite references: their checks (evaluation/check_satellites.py: grid, time labels, alignment), then, only
# if those pass, Table 1 (evaluation/reference_quality.py: ERA5-Land and ERA5 against IMERG and GSMaP). CPU only.
#   sbatch slurm/satellites.slurm
#SBATCH --job-name=satellites
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=8
R=$CORRFLOW_CODE
E=$R/evaluation
D=$CORRFLOW_OUT/satellites_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/satellites_$SLURM_JOB_ID
mkdir -p $D $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $E/{check_satellites,reference_quality,independent,era5,scores,paths}.py $0 $P/
echo "Start: $(date -u) | $(hostname) | out $D"
python -u $E/check_satellites.py --out $D/check || { echo "check failed: Table 1 not computed"; exit 1; }
python -u $E/reference_quality.py --years 2024 2025 --label y2024_2025 --out $D/quality
rc=$?
echo "End: $(date -u) | exit $rc"
exit $rc
