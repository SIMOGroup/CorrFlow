#!/bin/bash
# Builds the dataset from the raw ERA5 and ERA5-Land files (preprocessing/build_dataset.py) into a new folder and
# compares it with the previous store. CPU only.
#   sbatch --qos=<your QOS> slurm/build_dataset.slurm
#SBATCH --job-name=build_dataset
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
R=$CORRFLOW_CODE
OUT=$CORRFLOW_DATA/vietnam_tp_v2
OLD=$CORRFLOW_DATA/vietnam_train_tp_only
P=$OUT/provenance
mkdir -p $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/preprocessing/{build_dataset.py,download.py,the earlier preprocessing notebook (release v1.0)} $0 $P/
echo "job $SLURM_JOB_ID on $(hostname)" > $P/job.txt
echo "Start: $(date -u) | $(hostname) | out $OUT"
python -u $R/preprocessing/build_dataset.py --out $OUT --old $OLD --workers 8
rc=$?
echo "End: $(date -u) | exit $rc"
exit $rc
