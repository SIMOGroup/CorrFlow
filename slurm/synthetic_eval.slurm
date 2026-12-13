#!/bin/bash
# Controlled experiment (evaluation/synthetic_eval.py): how much of a known spread each sampler recovers, on the 300
# random 2025 hours of the step sweep, with the synthetic CorrFlow and CorrDiff runs. One GPU. A 2-hour check with the
# same checkpoints runs first; the full run starts only if it passes.
#   sbatch slurm/synthetic_eval.slurm        SMOKE=1: on CPU, 1 hour, 2 members, the smoke checkpoints
#SBATCH --job-name=synthetic_eval
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4
R=$CORRFLOW_CODE
RUNS=$CORRFLOW_RUNS
D=$CORRFLOW_OUT/synthetic_eval_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/synthetic_eval_$SLURM_JOB_ID
mkdir -p $D $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $R/evaluation/{synthetic_eval,sampling,predict,paths,scores}.py $R/training/{models,losses,dataset,synthetic_residual}.py $0 $P/
echo "Start: $(date -u) | $(hostname) | GPU ${CUDA_VISIBLE_DEVICES:-cpu} | $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1) | out $D"
check() {
  grep -q "^corrflow_euler100,wet," $1/summary.csv && \
  python -c "import numpy as np, sys; z = np.load(sys.argv[1]); assert len(z['zi']) == len(z['cells']) > 0" $1/corrflow_euler100_land.npz
}
if [[ "${SMOKE:-0}" == 1 ]]; then
  python -u $R/evaluation/synthetic_eval.py --allow-test --device cpu --hours 1 --members 2 --out $D \
    --flow-run $RUNS/synthetic_corrflow_s0_smoke_69362 --diff-run $RUNS/synthetic_corrdiff_s0_smoke_69362 \
    && check $D && echo "SYNTHETIC EVAL SMOKE PASSED"
  rc=$?
else
  python -u $R/evaluation/synthetic_eval.py --allow-test --hours 2 --members 2 --out $D/check \
    --flow-run $RUNS/synthetic_corrflow_s0 --diff-run $RUNS/synthetic_corrdiff_s0 && check $D/check
  rc=$?
  if [[ $rc == 0 ]]; then
    echo "Check passed: $(date -u)"
    python -u $R/evaluation/synthetic_eval.py --allow-test --out $D \
      --flow-run $RUNS/synthetic_corrflow_s0 --diff-run $RUNS/synthetic_corrdiff_s0 && check $D
    rc=$?
  else
    echo "CHECK FAILED, full run not started"
  fi
fi
echo "End: $(date -u) | exit $rc"
exit $rc
