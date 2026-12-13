#!/bin/bash
# Train one or more models, one per GPU, with training/train.py and conf/vietnam_<model>.yaml; runs go to
# $CORRFLOW_RUNS/<model>_s<seed>.
#   RUNS: space-separated model:seed, model = unet | corrflow | corrdet | corrdiff | synthetic_corrflow | synthetic_corrdiff
#   UNET: the chosen U-Net weights, e.g. $CORRFLOW_RUNS/unet_s0/best/UNet.ema.<n>.pt (every model except unet);  SMOKE=1: a short check in separate folders
# Each run resumes from its own state; a finished run (DONE) is skipped. Ten minutes before the time limit the
# runs save their state and the job requeues itself; a node failure requeues it too (--requeue).
#   sbatch -J unet --gres=gpu:nvidia_h100_80gb_hbm3:1 -c 8 --mem=24G --export=ALL,RUNS="unet:0" slurm/train.slurm
#   sbatch -J corrflow --qos=normal --gres=gpu:nvidia_h100_80gb_hbm3:2 -c 16 --mem=48G \
#     --export=ALL,UNET=<U-Net weights>,RUNS="corrflow:0 corrflow:1" slurm/train.slurm
#SBATCH --job-name=train
#SBATCH --partition=main
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@600
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=2
: "${RUNS:?set RUNS}"
R=$CORRFLOW_CODE
C=$R/conf
LOGS=$R/logs/runs
TRY=${SLURM_RESTART_COUNT:-0}
if [[ "${SMOKE:-0}" == 1 ]]; then
  TAG=_smoke_$SLURM_JOB_ID
  EXTRA=(training.hp.training_duration=40960 training.hp.lr_rampup=10240 training.io.validation_freq=10240
         training.io.checkpoint_freq=20480)
  SEL=(--selection selection.hour_stride=24)
else TAG=""; EXTRA=(); SEL=(); fi
P=$CORRFLOW_PROVENANCE/train_${SLURM_JOB_ID}_try$TRY
mkdir -p $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/training/{train,models,losses,dataset,synthetic_residual}.py $R/selection/validation_set.py $0 $P/; cp -r $C $P/conf
read -ra GPUS <<< "$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr ',' ' ')"
read -ra LIST <<< "$RUNS"
[ ${#GPUS[@]} -ge ${#LIST[@]} ] || { echo "need ${#LIST[@]} GPUs, have ${#GPUS[@]}"; exit 1; }
echo "Start: $(date -u) | $(hostname) | job $SLURM_JOB_ID try $TRY | GPUs ${CUDA_VISIBLE_DEVICES:-?} | runs $RUNS | provenance $P"
pids=(); names=(); outs=(); REQUEUE=0
trap 'echo "$(date -u): time limit near, saving and requeueing"; REQUEUE=1; for p in "${pids[@]}"; do kill -USR1 "$p" 2>/dev/null; done' USR1
for i in "${!LIST[@]}"; do
  model=${LIST[$i]%%:*}; seed=${LIST[$i]##*:}
  name=${model}_s${seed}; out=$CORRFLOW_RUNS/${name}${TAG}; log=$LOGS/${name}${TAG}
  outs+=($out); names+=($name)
  if [ -f $out/DONE ]; then echo "  $name: finished before ($(cat $out/DONE)); skipped"; pids+=(""); continue; fi
  cmd=(python -u $R/training/train.py --config-name vietnam_$model run.out_dir=$out training.seed=$seed)
  if [[ $model != unet ]]; then
    [ -f "${UNET:-}" ] || { echo "UNET not set or missing: ${UNET:-}"; exit 1; }
    cmd+=(training.io.regression_checkpoint_path=$UNET)
  fi
  cmd+=("${EXTRA[@]}" "${SEL[@]}")
  printf '%q ' "${cmd[@]}" > $P/cmd_${name}.txt
  echo "$(date -u) | job $SLURM_JOB_ID try $TRY | GPU ${GPUS[$i]} | out $out" >> $log.log
  ( export CUDA_VISIBLE_DEVICES=${GPUS[$i]}
    cd $R/training && exec "${cmd[@]}" >> $log.log 2>> $log.err ) &
  pids+=($!)
  echo "  $name on GPU ${GPUS[$i]} (pid ${pids[-1]}) -> $out"
done
fail=0
for i in "${!pids[@]}"; do
  p=${pids[$i]}; [ -z "$p" ] && continue
  while :; do wait "$p"; rc=$?; kill -0 "$p" 2>/dev/null || break; done
  if [ -f ${outs[$i]}/DONE ]; then echo "${names[$i]}: $(cat ${outs[$i]}/DONE)"
  elif [ $rc = 0 ]; then echo "${names[$i]}: state saved, not finished"
  else echo "${names[$i]}: FAILED (exit $rc, see $LOGS/${names[$i]}${TAG}.err)"; fail=1; fi
done
alldone=1; for o in "${outs[@]}"; do [ -f $o/DONE ] || alldone=0; done
if [ $REQUEUE = 1 ] && [ $alldone = 0 ] && [ $fail = 0 ]; then
  echo "$(date -u): requeueing job $SLURM_JOB_ID"; scontrol requeue $SLURM_JOB_ID; exit 0
fi
if [[ "${SMOKE:-0}" == 1 ]]; then
  for o in "${outs[@]}"; do
    nb=$(ls $o/best 2>/dev/null | wc -l); nc=$(ls $o/checkpoints 2>/dev/null | wc -l); nf=$(ls $o/final 2>/dev/null | wc -l)
    nv=$(($(wc -l < $o/val_history.csv) - 1)); nr=$(awk -F, 'NR>1 && $3!=""' $o/val_history.csv | wc -l)
    echo "$o: best $nb, checkpoints $nc, final $nf, validations $nv (raw $nr), state $(ls $o/state | tr '\n' ' ')"
    [[ $nb == 2 && $nc -ge 4 && $nf == 2 && $nv -ge 4 && $nr -ge 2 && -f $o/DONE && -f $o/state/latest.pt \
       && -f $o/loss_curves.png ]] \
      || { echo "SMOKE CHECK FAILED: $o"; fail=1; }
  done
fi
echo "End: $(date -u) | $([ $fail = 0 ] && echo OK || echo FAILURES)"
exit $fail
