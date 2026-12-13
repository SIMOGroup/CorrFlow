#!/bin/bash
# Download CHIRPS v2.0 daily over Vietnam, 2024-2025, from Earth Engine (preprocessing/download_independent.py, CPU
# only). Resumable: resubmit to fill any missing days. Output: $CORRFLOW_DATA/independent/chirps/
#   sbatch --qos=<your QOS> slurm/download_chirps.slurm
#SBATCH --job-name=download_chirps
#SBATCH --partition=main
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $EE_VENV/bin/activate
export PYTHONWARNINGS=ignore
umask 002
R=$CORRFLOW_CODE
OUT=$CORRFLOW_DATA/independent
P=$CORRFLOW_PROVENANCE/download_chirps_$SLURM_JOB_ID
mkdir -p $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/preprocessing/download_independent.py $0 $P/
echo "Start: $(date -u) | $(hostname)"
python -u $R/preprocessing/download_independent.py --product chirps --start 2024-01-01 --end 2026-01-01 --out $OUT --workers 4
echo "=== summary"
python -u - <<'PY'
import glob, os, collections
import numpy as np
files = sorted(glob.glob("$CORRFLOW_DATA/independent/chirps/????????.npz"))
shapes, bad = collections.Counter(), []
for f in files:
    z = np.load(f)
    shapes[tuple(z["precip"].shape)] += 1
    if len(z["time_start"]) != 1:
        bad.append(os.path.basename(f))
size = sum(os.path.getsize(f) for f in files) / 2**30
print(f"chirps: {len(files)} days (expected 731), shapes {dict(shapes)}, {size:.2f} GB, days without one image {bad[:10]}")
PY
echo "End: $(date -u)"
