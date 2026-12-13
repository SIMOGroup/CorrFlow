#!/bin/bash
# Calibration diagnostics on input-defined wet and dry cells and a units audit (evaluation/calibration_check.py; CPU):
# the main settings on the 1,999 random hours, every CorrFlow Euler setting and CorrDiff-50 on the 300 random
# step-sweep hours. One process per method, in parallel.
#   sbatch slurm/calibration_check.slurm
#SBATCH --job-name=calibration_check
#SBATCH --partition=main
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
R=$CORRFLOW_CODE
O=$CORRFLOW_OUT/calibration_check_$SLURM_JOB_ID; L=$O/logs
P=$CORRFLOW_PROVENANCE/calibration_check_$SLURM_JOB_ID
mkdir -p $O $L $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{calibration_check,paths,independent}.py $0 $P/
echo "Start: $(date -u) | $(hostname) | out $O"
{
  echo "--method corrflow_s0_euler1 --hours sample --satellites"
  for m in corrflow_s1_euler1 corrdiff_s0_heun50 corrdiff_s1_heun50; do echo "--method $m --hours sample"; done
  for s in 0 1; do
    for n in 1 5 10 25 100; do echo "--method corrflow_s${s}_euler$n --hours steps"; done
    echo "--method corrdiff_s${s}_heun50 --hours steps"
  done
} > $L/tasks.txt
i=0
while read -r args || [[ -n "$args" ]]; do
  i=$((i + 1))
  echo "python -u $R/evaluation/calibration_check.py --out $O $args > $L/task_$i.log 2>&1 || echo \"task $i: $args\" >> $L/failed.txt"
done < $L/tasks.txt | xargs -P 16 -I{} sh -c "{}"
rc=0
[ -s $L/failed.txt ] && { echo "FAILED: $(cat $L/failed.txt)"; rc=1; }
echo "files: $(ls $O/*.json | wc -l) of $(wc -l < $L/tasks.txt) | End: $(date -u) | exit $rc"
exit $rc
