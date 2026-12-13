#!/bin/bash
# Predictions on the 2024 validation hours (every 24th, 226 hours) for the checks before 2025 is opened
# (selection/validation_report.py): CorrDiff Heun 50 / Heun 100 / published sampler (its main setting); every 1 M
# checkpoint and best/ of every corrector (CRPS check); U-Net, CorrDet, CorrFlow and CorrDiff in float32 on the
# first 24 hours (precision check). GPU 0: seed 0, the U-Net and the precision check; GPU 1: seed 1.
# The checks are made in the training precision (bfloat16, folders *_bf16) against float32 (no suffix). First run:
# job 69141 at dev 906a28d, whose folder names were <name> (bfloat16) and <name>_fp32 (float32).
#   sbatch slurm/validation.slurm        then  sbatch --dependency=afterok:<job> --export=ALL,DIR=<out> slurm/validation_scores.slurm
#   SMOKE=1: the same on CPU, 2 hours, 2 members, one checkpoint per run (a check of the scripts)
#SBATCH --job-name=validation
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
R=$CORRFLOW_CODE
RUNS=$CORRFLOW_RUNS
TAG=validation; [[ "${SMOKE:-0}" == 1 ]] && TAG=smoke_validation
D=$CORRFLOW_OUT/${TAG}_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/${TAG}_$SLURM_JOB_ID
mkdir -p $D $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{predict,sampling,paths}.py $R/training/{models,losses,dataset}.py $0 $P/
if [[ "${SMOKE:-0}" == 1 ]]; then
  DEV=(--device cpu); LIM=(--limit 2 --members 2); PLIM=(--limit 1 --members 2); NCKPT=1; GPUS=(cpu cpu)
else
  DEV=(); LIM=(); PLIM=(--limit 24); NCKPT=1000; read -ra GPUS <<< "$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' ' ')"
fi
echo "Start: $(date -u) | $(hostname) | GPUs ${GPUS[*]} | out $D"
pred() { python -u $R/evaluation/predict.py --split val --precision bfloat16 --out $D/predictions "${DEV[@]}" "$@"; }
pred32() { python -u $R/evaluation/predict.py --split val --out $D/predictions "${DEV[@]}" "$@"; }
ckpts() { ls $RUNS/$1/checkpoints/*.ema.*.pt | sort -t. -k3 -n | head -n $NCKPT; }
lane() {  # seed
  local s=$1
  pred --run $RUNS/corrdiff_s$s "${LIM[@]}"
  pred --run $RUNS/corrdiff_s$s --steps 100 "${LIM[@]}"
  pred --run $RUNS/corrdiff_s$s --solver published "${LIM[@]}"
  pred --run $RUNS/corrflow_s$s "${LIM[@]}"
  pred --run $RUNS/corrdet_s$s "${LIM[@]}"
  for c in $(ckpts corrflow_s$s); do pred --run $RUNS/corrflow_s$s --checkpoint $c "${LIM[@]}"; done
  for c in $(ckpts corrdet_s$s); do pred --run $RUNS/corrdet_s$s --checkpoint $c "${LIM[@]}"; done
  if [[ $s == 0 ]]; then
    pred --run $RUNS/unet_s0 "${LIM[@]}"
    for r in unet_s0 corrdet_s0 corrflow_s0 corrdiff_s0; do pred32 --run $RUNS/$r "${PLIM[@]}"; done
  fi
  for c in $(ckpts corrdiff_s$s); do pred --run $RUNS/corrdiff_s$s --checkpoint $c "${LIM[@]}"; done
}
rc=0
( [[ ${GPUS[0]} != cpu ]] && export CUDA_VISIBLE_DEVICES=${GPUS[0]}; lane 0 > $D/lane0.log 2>&1 ) & p0=$!
( [[ ${GPUS[1]} != cpu ]] && export CUDA_VISIBLE_DEVICES=${GPUS[1]}; lane 1 > $D/lane1.log 2>&1 ) & p1=$!
wait $p0 || rc=1; wait $p1 || rc=1
grep -h -E "^done:|Error|Traceback" $D/lane*.log
echo "folders: $(ls $D/predictions | wc -l) | End: $(date -u) | exit $rc"
exit $rc
