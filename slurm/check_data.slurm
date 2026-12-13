#!/bin/bash
# Checks the preprocessed data against the raw ERA5 and ERA5-Land files (preprocessing/check_data.py). CPU only.
#   sbatch --qos=<your QOS> slurm/check_data.slurm   (DATA=<folder>, RULES=v2 or notebook; default: the v2 store)
#SBATCH --job-name=check_data
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
R=$CORRFLOW_CODE
D=$CORRFLOW_OUT/check_data_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/check_data_$SLURM_JOB_ID
mkdir -p $D $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/preprocessing/{check_data,build_dataset}.py $R/preprocessing/the earlier preprocessing notebook (release v1.0) $0 $P/
echo "Start: $(date -u) | $(hostname) | out $D"
python -u $R/preprocessing/check_data.py --data ${DATA:-$CORRFLOW_DATA/vietnam_tp_v2} --rules ${RULES:-v2} --out $D --workers 8
rc=$?
echo "End: $(date -u) | exit $rc"
exit $rc
