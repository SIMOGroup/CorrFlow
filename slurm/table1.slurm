#!/bin/bash
# Table 1: ERA5-Land and ERA5 against IMERG and GSMaP, hourly and daily, 2024-2025 outside 1 July - 17 November 2024,
# with 95% day-block intervals (period_tags.py, then bootstrap.py), from the per-hour scores of reference_quality.py.
# CPU only.   sbatch slurm/table1.slurm   (Q=<quality folder>; default: the satellite job 69135)
#SBATCH --job-name=table1
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1
R=$CORRFLOW_CODE; E=$R/evaluation
Q=${Q:-$CORRFLOW_OUT/satellites_69135/quality}
T=$CORRFLOW_OUT/table1_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/table1_$SLURM_JOB_ID
mkdir -p $T $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $E/{period_tags,bootstrap,paths}.py $0 $P/
echo "Start: $(date -u) | $(hostname) | $Q -> $T"
cd $E
for res in hourly daily; do
  python -u period_tags.py --scores $Q --src y2024_2025_$res --dst q2024_2025_$res || exit 1
done
pids=""
for res in hourly daily; do
  for ref in imerg gsmap; do
    python -u bootstrap.py --scores $Q --split q2024_2025_$res --reference $ref --subset clean --method era5land \
        --method era5 --compare era5land:era5 --out $T/quality_clean_${res}_vs_${ref}.csv > $T/boot_${res}_$ref.log 2>&1 &
    pids="$pids $!"
  done
done
fail=0; for p in $pids; do wait $p || fail=1; done
ls $T/*.csv
echo "End: $(date -u) | exit $fail"
exit $fail
