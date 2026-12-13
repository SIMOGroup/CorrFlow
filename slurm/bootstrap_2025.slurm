#!/bin/bash
# Scores of 2025 with 95% block-bootstrap intervals and paired differences (evaluation/bootstrap.py; CPU), from the
# per-hour scores of score_2025.slurm. Main settings on the broad sample and the heavy-rain hours against ERA5-Land,
# IMERG and GSMaP; the step sweep against ERA5-Land; a 5-day-block sensitivity check of the main comparison.
# Each seed is also a method of its own, so seed-specific values sit next to the two-seed means.
#   sbatch slurm/bootstrap_2025.slurm        LIMIT=50: 50 resamples only (a check of the job)
#SBATCH --job-name=bootstrap_2025
#SBATCH --partition=main
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
R=$CORRFLOW_CODE
O=$CORRFLOW_OUT/bootstrap_$SLURM_JOB_ID; L=$O/logs
P=$CORRFLOW_PROVENANCE/bootstrap_2025_$SLURM_JOB_ID
mkdir -p $O $L $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{bootstrap,scores,paths}.py $0 $P/
NB="--n-boot ${LIMIT:-2000}"
echo "Start: $(date -u) | $(hostname) | out $O | $NB"
MAIN="--method unet_s0 --method bilinear_log --method bilinear_mm
  --method corrdet_s0 --method corrdet_s1 --method corrflow_s0_euler1 --method corrflow_s1_euler1
  --method corrdiff_s0_heun50 --method corrdiff_s1_heun50
  --group corrdet=corrdet_s0,corrdet_s1 --group corrflow=corrflow_s0_euler1,corrflow_s1_euler1
  --group corrdiff=corrdiff_s0_heun50,corrdiff_s1_heun50
  --compare corrflow:corrdiff --compare corrflow:corrdet --compare corrdet:unet_s0 --compare corrflow:unet_s0
  --compare corrdiff:unet_s0 --compare corrflow_s0_euler1:corrdiff_s0_heun50 --compare corrflow_s1_euler1:corrdiff_s1_heun50"
STEPS=""
for s in 0 1; do
  for n in 1 5 10 25 100; do STEPS="$STEPS --method corrflow_s${s}_euler$n"; done
  for n in 5 10; do STEPS="$STEPS --method corrflow_s${s}_heun$n"; done
  for n in 10 25 50 100; do STEPS="$STEPS --method corrdiff_s${s}_heun$n"; done
done
for n in 1 5 10 25 100; do STEPS="$STEPS --group cf$n=corrflow_s0_euler$n,corrflow_s1_euler$n"; done
for n in 5 10; do STEPS="$STEPS --group cfh$n=corrflow_s0_heun$n,corrflow_s1_heun$n"; done
for n in 10 25 50 100; do STEPS="$STEPS --group cd$n=corrdiff_s0_heun$n,corrdiff_s1_heun$n"; done
STEPS="$STEPS --compare cf5:cf1 --compare cf5:cd50 --compare cf1:cd50 --compare cf100:cf25 --compare cf100:cd50
  --compare cf25:cd50 --compare cf10:cf5"
{
  for sub in sample heavy; do
    echo "--split test --subset $sub --reference era5land $MAIN --out $O/main_${sub}_era5land.csv"
    for ref in imerg gsmap; do
      echo "--split test --subset $sub --reference $ref $MAIN --method era5land --compare corrflow:era5land --out $O/main_${sub}_$ref.csv"
    done
    echo "--split steps --subset $sub $STEPS --out $O/steps_$sub.csv"
    echo "--split test --subset $sub --block-days 5 $MAIN --out $O/main_${sub}_era5land_block5.csv"
  done
} | tr -s ' \n' ' ' | sed 's/ --split/\n--split/g' | sed '/^\s*$/d' > $L/tasks.txt
echo "tasks: $(wc -l < $L/tasks.txt)"
i=0
while read -r args || [[ -n "$args" ]]; do
  i=$((i + 1))
  echo "python -u $R/evaluation/bootstrap.py $NB $args > $L/task_$i.log 2>&1 || echo \"task $i: $args\" >> $L/failed.txt"
done < $L/tasks.txt | xargs -P 10 -I{} sh -c "{}"
rc=0
[ -s $L/failed.txt ] && { echo "FAILED: $(cut -c1-200 $L/failed.txt)"; rc=1; }
echo "files: $(ls $O/*.csv 2>/dev/null | wc -l) of $(wc -l < $L/tasks.txt) | End: $(date -u) | exit $rc"
exit $rc
