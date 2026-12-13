#!/bin/bash
# CorrFlow with 100 Euler steps on the step-curve hours (both seeds; predict.py), then the noise test of the trained
# velocity (evaluation/noise_test.py, both seeds). One GPU. Float32, noise and CUDA settings as every prediction.
#   sbatch slurm/euler100_noise.slurm        SMOKE=1: on CPU, 1 hour, 2 members, noise test on 1 hour
#SBATCH --job-name=euler100_noise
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
RUNS=$CORRFLOW_RUNS
if [[ "${SMOKE:-0}" == 1 ]]; then
  D=$CORRFLOW_OUT/smoke_euler100_noise_$SLURM_JOB_ID
  PRED=(--limit 1 --members 2 --device cpu); NOISE=(--hours 1 --device cpu)
else
  D=$CORRFLOW_OUT
  PRED=(); NOISE=()
fi
N=$D/noise_test_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/euler100_noise_$SLURM_JOB_ID
mkdir -p $D/predictions $N $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{predict,sampling,paths,noise_test}.py $R/training/{models,losses,dataset}.py $0 $P/
echo "Start: $(date -u) | $(hostname) | GPU ${CUDA_VISIBLE_DEVICES:-cpu} | out $D | provenance $P"
rc=0
for s in 0 1; do
  python -u $R/evaluation/predict.py --allow-test --out $D/predictions --run $RUNS/corrflow_s$s --split steps \
    --solver euler --steps 100 "${PRED[@]}" || { echo "PREDICTION FAILED: corrflow_s$s euler100"; rc=1; }
done
python -u $R/evaluation/noise_test.py --run $RUNS/corrflow_s0 --run $RUNS/corrflow_s1 --out $N "${NOISE[@]}" \
  || { echo "NOISE TEST FAILED"; rc=1; }
for s in 0 1; do echo "corrflow_s${s}_euler100: $(ls $D/predictions/corrflow_s${s}_euler100/2025 2>/dev/null | wc -l) hours"; done
echo "End: $(date -u) | exit $rc"
exit $rc
