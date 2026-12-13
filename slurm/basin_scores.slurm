#!/bin/bash
# Basin scores of 2025 (evaluation/basin_scores.py; CPU): 38 level-5 basins, daily against ERA5-Land, IMERG and GSMaP,
# 5-day totals against CHIRPS (appendix). Needs the whole-year predictions of predict_2025.slurm.
#   sbatch --dependency=afterok:<predict_2025 job> slurm/basin_scores.slurm
#   SHUFFLE=<seed>: member labels permuted at every hour before the daily sums (basin_scores.py --shuffle-members)
#SBATCH --job-name=basin_scores
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
R=$CORRFLOW_CODE
S=$CORRFLOW_OUT/predictions
D=$CORRFLOW_OUT/basin_scores${SHUFFLE:+_shuffled}_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/basin_scores_$SLURM_JOB_ID
mkdir -p $D $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{basin_scores,basins,scores,paths,era5}.py $0 $P/
M=(); for n in unet_s0 corrdet_s0 corrdet_s1 corrflow_s0_euler1 corrflow_s1_euler1 corrdiff_s0_heun50 corrdiff_s1_heun50; do
  M+=(--method $n=preds:$S/$n); done
echo "Start: $(date -u) | $(hostname) | out $D"
python -u $R/evaluation/basin_scores.py --basins $CORRFLOW_OUT/basins_69196/basins_L5.npz \
  "${M[@]}" --method bilinear_log=bilinear_log --method bilinear_mm=bilinear_mm ${SHUFFLE:+--shuffle-members $SHUFFLE} \
  --out $D
rc=$?
echo "End: $(date -u) | exit $rc"
exit $rc
