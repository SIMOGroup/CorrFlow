#!/bin/bash
# Scores of the 2025 predictions (evaluation/score_sets.py; CPU): the test hours (tags sample and heavy) for every
# model in its main setting and the two ERA5-Bilinear baselines, against ERA5-Land, IMERG and GSMaP; the step hours for
# every setting of the step curves, against ERA5-Land. One process per method and reference, 16 at a time.
#   sbatch --dependency=afterok:<predict_2025 job> slurm/score_2025.slurm
#   SMOKE=1 DIR=<smoke folder of predict_2025.slurm>: the first 2 hours, step curves without their main settings
#   ONLY="<method> ...": score only these methods (e.g. settings added later to the step curves)
#SBATCH --job-name=score_2025
#SBATCH --partition=main
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
R=$CORRFLOW_CODE
D=${DIR:-$CORRFLOW_OUT}
S=$D/predictions; O=$D/scores; L=$O/logs_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/score_2025_$SLURM_JOB_ID
mkdir -p $O $L $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{score_sets,scores,paths,era5,independent}.py $0 $P/
MAIN="unet_s0 corrdet_s0 corrdet_s1 corrflow_s0_euler1 corrflow_s1_euler1 corrdiff_s0_heun50 corrdiff_s1_heun50"
STEPS="$(for s in 0 1; do echo corrflow_s${s}_euler{1,5,10,25,100} corrflow_s${s}_heun{5,10} corrdiff_s${s}_heun{10,25,50,100}; done)"
LIM=""
if [[ "${SMOKE:-0}" == 1 ]]; then
  LIM="--limit 2"
  STEPS="$(for s in 0 1; do echo corrflow_s${s}_euler{5,10,25} corrflow_s${s}_heun{5,10} corrdiff_s${s}_heun{10,25,100}; done)"
fi
echo "Start: $(date -u) | $(hostname) | $S -> $O"
{
  for ref in era5land imerg gsmap; do
    for n in $MAIN; do echo "--split test --reference $ref --method $n=preds:$S/$n"; done
    echo "--split test --reference $ref --method bilinear_log=bilinear_log"
    echo "--split test --reference $ref --method bilinear_mm=bilinear_mm"
    [[ $ref != era5land ]] && echo "--split test --reference $ref --method era5land=era5land"
  done
  for n in $STEPS; do echo "--split steps --reference era5land --method $n=preds:$S/${n}"; done
} > $L/tasks.txt
if [[ -n "${ONLY:-}" ]]; then
  grep -E -- "--method ($(echo $ONLY | tr ' ' '|'))=" $L/tasks.txt > $L/tasks_only.txt; mv $L/tasks_only.txt $L/tasks.txt
fi
echo "tasks: $(wc -l < $L/tasks.txt)"
i=0
while read -r args; do
  i=$((i + 1))
  echo "python -u $R/evaluation/score_sets.py --allow-test $LIM --out $O $args > $L/task_$i.log 2>&1 || echo \"task $i: $args\" >> $L/failed.txt"
done < $L/tasks.txt | xargs -P 16 -I{} sh -c "{}"
rc=0
[ -s $L/failed.txt ] && { echo "SCORING FAILED for $(wc -l < $L/failed.txt) tasks:"; head -5 $L/failed.txt; rc=1; }
echo "score files: $(ls $O/*.npz 2>/dev/null | wc -l) | End: $(date -u) | exit $rc"
exit $rc
