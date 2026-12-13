#!/bin/bash
# Scale of the synthetic residual for the controlled experiment (evaluation/synthetic_calibration.py). CPU only.
#   sbatch --export=ALL,UNET=<U-Net weights> slurm/calibrate_synthetic.slurm
#SBATCH --job-name=calibrate_synthetic
#SBATCH --partition=main
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -euo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=16
: "${UNET:?set UNET}"
R=$CORRFLOW_CODE
OUT=$CORRFLOW_OUT/synthetic_calibration_$SLURM_JOB_ID.json
P=$CORRFLOW_PROVENANCE/calibrate_synthetic_$SLURM_JOB_ID
mkdir -p $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/synthetic_calibration.py $R/training/synthetic_residual.py $0 $P/
echo "Start: $(date -u) | $(hostname) | U-Net $UNET | out $OUT | provenance $P"
cd $R/evaluation
python -u synthetic_calibration.py --unet $UNET --hours ${HOURS:-500} --out $OUT
cp $OUT $P/
echo "End: $(date -u)"
