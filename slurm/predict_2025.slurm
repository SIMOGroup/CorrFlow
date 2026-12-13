#!/bin/bash
# Predictions of 2025 for the evaluation (evaluation/predict.py, float32, 16 members, member k from seed k), into
# <out>/predictions/<name>/2025/. Every hour of 2025 (split year: the test hours and the basin analysis) for every model
# and seed in its main setting (U-Net; CorrDet; CorrFlow one Euler step; CorrDiff Heun 50), then the step curves on
# the 590 step hours (CorrFlow Euler 5, 10, 25 and Heun 5, 10; CorrDiff Heun 10, 25, 100). GPU 0: CorrDiff s0;
# GPU 1: the cheap models first (U-Net, CorrDet, CorrFlow; about 1.5 h), then CorrDiff s1. With one GPU
# (--gres=gpu:...:1) both lanes share it. Hours already written are skipped, so the job can be resubmitted.
#   sbatch slurm/predict_2025.slurm        SMOKE=1: on CPU, 2 test hours, 2 members (a check of the script)
#SBATCH --job-name=predict_2025
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
R=$CORRFLOW_CODE
RUNS=$CORRFLOW_RUNS
if [[ "${SMOKE:-0}" == 1 ]]; then
  D=$CORRFLOW_OUT/smoke_predict_2025_$SLURM_JOB_ID
  YEAR=(--split test --limit 2 --members 2 --device cpu); STEPS=(--split steps --limit 2 --members 2 --device cpu); GPUS=(cpu cpu)
else
  D=$CORRFLOW_OUT
  YEAR=(--split year); STEPS=(--split steps); read -ra GPUS <<< "$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' ' ')"
  [ ${#GPUS[@]} -eq 1 ] && GPUS+=("${GPUS[0]}")          # one GPU: both lanes share it
fi
P=$CORRFLOW_PROVENANCE/predict_2025_$SLURM_JOB_ID
mkdir -p $D/predictions $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{predict,sampling,paths}.py $R/training/{models,losses,dataset}.py $0 $P/
echo "Start: $(date -u) | $(hostname) | GPUs ${GPUS[*]} | out $D/predictions | provenance $P"
pred() { python -u $R/evaluation/predict.py --allow-test --out $D/predictions "$@" || echo "PREDICTION FAILED: $*"; }
lane0() {
  pred --run $RUNS/corrdiff_s0 "${YEAR[@]}"
  for n in 10 25 100; do pred --run $RUNS/corrdiff_s0 --steps $n "${STEPS[@]}"; done
}
lane1() {
  pred --run $RUNS/unet_s0 "${YEAR[@]}"
  for s in 0 1; do
    pred --run $RUNS/corrdet_s$s "${YEAR[@]}"
    pred --run $RUNS/corrflow_s$s "${YEAR[@]}"
    for n in 5 10 25; do pred --run $RUNS/corrflow_s$s --steps $n "${STEPS[@]}"; done
    for n in 5 10; do pred --run $RUNS/corrflow_s$s --solver heun --steps $n "${STEPS[@]}"; done
  done
  pred --run $RUNS/corrdiff_s1 "${YEAR[@]}"
  for n in 10 25 100; do pred --run $RUNS/corrdiff_s1 --steps $n "${STEPS[@]}"; done
}
L=$D/predictions/logs_$SLURM_JOB_ID; mkdir -p $L
rc=0
( [[ ${GPUS[0]} != cpu ]] && export CUDA_VISIBLE_DEVICES=${GPUS[0]}; lane0 > $L/lane0.log 2>&1 ) & p0=$!
( [[ ${GPUS[1]} != cpu ]] && export CUDA_VISIBLE_DEVICES=${GPUS[1]}; lane1 > $L/lane1.log 2>&1 ) & p1=$!
wait $p0 || rc=1; wait $p1 || rc=1
grep -h -E "^done:|PREDICTION FAILED|Traceback" $L/lane*.log
grep -q "PREDICTION FAILED" $L/lane*.log && rc=1
echo "End: $(date -u) | exit $rc"
exit $rc
