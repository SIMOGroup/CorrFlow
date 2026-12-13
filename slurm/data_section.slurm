#!/bin/bash
# Every number and the figure data of the paper's data section, from the dataset of conf/dataset/vietnam.yaml.
# CPU only.   sbatch slurm/data_section.slurm   (Table 1, against the satellites: slurm/satellites.slurm)
#   data_facts.py         Table 2, tau99, the record hour, the 2025 evaluation hours (compared with evaluation/paths.py SETS)
#   year_consistency.py   ERA5 vs ERA5-Land spatial correlation by month (the 1 July - 17 November 2024 mismatch)
#   study_area_data.py    Figure 1b: hours per year above tau99, 2017-2023
#SBATCH --job-name=data_section
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=8
R=$CORRFLOW_CODE
E=$R/evaluation
D=$CORRFLOW_OUT/data_section_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/data_section_$SLURM_JOB_ID
mkdir -p $D $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $E/*.py $R/preprocessing/viz_utils.py $R/conf/dataset/vietnam.yaml $0 $P/
SETS=$(python -c "import sys; sys.path.insert(0, '$E'); import paths; print(paths.SETS)")
echo "Start: $(date -u) | $(hostname) | out $D | evaluation hours in use: $SETS"
rc=0
python -u $E/data_facts.py --out $D/data_facts || rc=1
for f in broad.json heavy_2025.json; do
  if cmp -s $D/data_facts/sets/$f $SETS/$f; then echo "sets/$f: identical to the evaluation hours in use"
  else echo "sets/$f: DIFFERS from $SETS/$f"; rc=1; fi
done
mkdir -p $D/year_consistency
python -u $E/year_consistency.py --out $D/year_consistency/year_consistency || rc=1
python -u $E/study_area_data.py --part rain --out $D/figure1/rain.npz || rc=1
echo "End: $(date -u) | exit $rc"
exit $rc
