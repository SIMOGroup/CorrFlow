#!/bin/bash
# Re-scores the 1 M checkpoints of finished runs, EMA weights or RAW=1 for the raw ones (selection/select_checkpoints.py),
# with the same validation as during training. Not needed for the normal choice, which is each run's best/.
#   MODEL: unet | corrflow | corrdet | corrdiff;  RUNS: run folders;  UNET: the U-Net weights (correctors);
#   EXTRA: more checkpoint files to score alongside;  STRIDE=24 for a quick check;  SYNTHETIC=1: controlled experiment.
#   sbatch --export=ALL,MODEL=unet,RUNS=$CORRFLOW_RUNS/unet_s0 slurm/select.slurm
#   sbatch --export=ALL,MODEL=corrflow,UNET=<U-Net weights>,RUNS="<run s0> <run s1>" slurm/select.slurm
#SBATCH --job-name=select
#SBATCH --partition=main
#SBATCH --qos=<your QOS>
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -euo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore
: "${MODEL:?set MODEL}" "${RUNS:?set RUNS}"
R=$CORRFLOW_CODE
TAG=$([[ "${RAW:-0}" == 1 ]] && echo raw || echo ema)
case $MODEL in
  unet)             PAT=checkpoints/UNet.$TAG.*.pt ;;
  corrdiff)         PAT=checkpoints/EDMPrecondSR.$TAG.*.pt ;;
  corrflow)         PAT=checkpoints/FlowUNet.$TAG.*.pt ;;
  corrdet)          PAT=checkpoints/DetUNet.$TAG.*.pt ;;
  *) echo "unknown MODEL $MODEL"; exit 1 ;;
esac
CK=(); for run in $RUNS; do CK+=("$run/$PAT"); done
read -ra EX <<< "${EXTRA:-}"
ARGS=(--model $MODEL --out $CORRFLOW_OUT/select_${MODEL}_${TAG}_$SLURM_JOB_ID.csv)
[[ -n "${UNET:-}" ]] && ARGS+=(--unet $UNET)
[[ -n "${STRIDE:-}" ]] && ARGS+=(--hour-stride $STRIDE)
[[ "${SYNTHETIC:-0}" == 1 ]] && ARGS+=(--synthetic)
P=$CORRFLOW_PROVENANCE/select_${MODEL}_$SLURM_JOB_ID
mkdir -p $P $CORRFLOW_OUT
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/selection/*.py $R/training/{models,losses,dataset}.py $0 $P/; cp -r $R/conf $P/conf
printf '%q ' python -u select_checkpoints.py "${ARGS[@]}" "${EX[@]}" "${CK[@]}" > $P/cmd.txt
echo "Start: $(date -u) | $(hostname) | model $MODEL | runs $RUNS | provenance $P"
cd $R/selection
python -u select_checkpoints.py "${ARGS[@]}" "${EX[@]}" "${CK[@]}"
cp $CORRFLOW_OUT/select_${MODEL}_${TAG}_$SLURM_JOB_ID.csv $P/
echo "End: $(date -u)"
