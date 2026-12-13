#!/bin/bash
# Scores of the validation predictions of slurm/validation.slurm and the report (selection/validation_report.py).
# CPU only.   sbatch --dependency=afterok:<job> --export=ALL,DIR=<the validation job's output folder> slurm/validation_scores.slurm
#   SMOKE=1 for the outputs of a SMOKE=1 validation job (2 hours; 1 for the float32 folders, which have no suffix)
#SBATCH --job-name=validation_scores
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
: "${DIR:?set DIR}"
P=$CORRFLOW_PROVENANCE/validation_scores_$SLURM_JOB_ID
mkdir -p $P $DIR/scores
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{score_sets,scores,paths,era5,independent}.py $R/selection/validation_report.py $0 $P/
if [[ "${SMOKE:-0}" == 1 ]]; then LIM="--limit 2"; PLIM="--limit 1"; else LIM=""; PLIM="--limit 24"; fi
echo "Start: $(date -u) | $(hostname) | $DIR"
ls $DIR/predictions | xargs -P 16 -I{} sh -c \
  'n={}; lim="'"$PLIM"'"; case $n in *_bf16) lim="'"$LIM"'";; esac;
   python '$R'/evaluation/score_sets.py --split val $lim --out '$DIR'/scores --method $n=preds:'$DIR'/predictions/$n > '$DIR'/scores/$n.log 2>&1 || echo "FAILED $n"'
python -u $R/selection/validation_report.py --predictions $DIR/predictions --scores $DIR/scores --out $DIR/report
rc=$?
echo "End: $(date -u) | exit $rc"
exit $rc
