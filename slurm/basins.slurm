#!/bin/bash
# Basin reference data (evaluation/basins.py): basin weights and coverage (HydroBASINS levels 5 and 6), daily basin
# rainfall of ERA5-Land 2017-2025 and of CHIRPS, GSMaP and IMERG 2024-2025, the twCRPS thresholds (P95, P99 of daily
# ERA5-Land basin rainfall 2017-2023) and the CHIRPS day-alignment check. CPU only.   sbatch slurm/basins.slurm
#SBATCH --job-name=basins
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
R=$CORRFLOW_CODE
D=$CORRFLOW_OUT/basins_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/basins_$SLURM_JOB_ID
mkdir -p $D $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{basins,independent,paths}.py $0 $P/
echo "Start: $(date -u) | $(hostname) | out $D"
python -u $R/evaluation/basins.py --out $D
rc=$?
echo "End: $(date -u) | exit $rc"
exit $rc
