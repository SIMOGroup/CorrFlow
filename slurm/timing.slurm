#!/bin/bash
# Inference cost of every configuration in one job on one GPU (evaluation/timing.py): the same code, precision and
# noise as the predictions (sampling.py), 100 validation hours, configurations in a shuffled order every hour.
#   sbatch slurm/timing.slurm        SMOKE=1: on CPU, 2 hours, a few configurations (a check of the script)
#SBATCH --job-name=timing
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
R=$CORRFLOW_CODE
D=$CORRFLOW_OUT/timing_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/timing_$SLURM_JOB_ID
mkdir -p $D $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{timing,sampling,predict,paths}.py $R/training/{models,losses,dataset}.py $0 $P/
echo "Start: $(date -u) | $(hostname) | GPU ${CUDA_VISIBLE_DEVICES:-cpu} | $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) | out $D"
if [[ "${SMOKE:-0}" == 1 ]]; then
  python -u $R/evaluation/timing.py --device cpu --hours 2 --warmup 1 --out $D --only unet,corrdet,corrflow_euler1_k16,corrdiff_heun10_k1
else
  python -u $R/evaluation/timing.py --hours 100 --out $D
fi
rc=$?
echo "End: $(date -u) | exit $rc"
exit $rc
