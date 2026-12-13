#!/bin/bash
# Checks training/train.py before real runs (2 GPUs, ~30 min). Fails if a check fails.
#   1. Every model trains: a short run of each (20,480 samples) finishes and saves its files.
#   2. Exact resume (CorrFlow, deterministic kernels): a run stopped by SIGUSR1 and resumed logs the same losses,
#      validation losses and best weights as an uninterrupted run.
#   3. Early stopping: CorrDet with patience 0 stops at its first validation and writes DONE.
#   sbatch slurm/check_training.slurm   (UNET=<U-Net weights>; default: the chosen U-Net)
#SBATCH --job-name=check_training
#SBATCH --partition=main
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=$CORRFLOW_CODE/logs/jobs/%j_%x.log
#SBATCH --error=$CORRFLOW_CODE/logs/jobs/%j_%x.err
set -uo pipefail
source $CORRFLOW_VENV/bin/activate
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=2
R=$CORRFLOW_CODE
T=$R/training
U=${UNET:-$CORRFLOW_RUNS/unet_s0/best/UNet.ema.1800192.pt}
D=$CORRFLOW_OUT/check_training_$SLURM_JOB_ID
P=$CORRFLOW_PROVENANCE/check_training_$SLURM_JOB_ID
mkdir -p $D $P
git -C $R rev-parse HEAD > $P/git_commit.txt; git -C $R diff > $P/uncommitted.diff
cp $T/{train,models,losses,dataset}.py $R/selection/validation_set.py $0 $P/; cp -r $R/conf $P/conf
read -ra G <<< "$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' ' ')"
echo "Start: $(date -u) | $(hostname) | GPUs ${G[*]} | U-Net $U | out $D"
SHORT=(training.hp.training_duration=20480 training.io.validation_freq=1000000000)
QUICK=(--selection selection.hour_stride=24)
RESUME=(training.hp.training_duration=30720 training.io.validation_freq=10240 training.io.checkpoint_freq=10240)

run() {  # gpu, folder, command... (the command sets run.out_dir=<folder> itself)
  local gpu=$1 out=$2; shift 2
  ( export CUDA_VISIBLE_DEVICES=$gpu; cd $T && "$@" > $out.stdout 2>&1 )
}
args_for() {  # model -> config name and U-Net argument
  case $1 in unet) echo "vietnam_unet" ;; *) echo "vietnam_$1 training.io.regression_checkpoint_path=$U" ;; esac
}

(  # GPU 0: a short run of every model, then early stopping
  for m in unet corrdiff corrflow corrdet; do
    run ${G[0]} $D/new_$m python -u train.py --config-name $(args_for $m) training.seed=0 \
      run.out_dir=$D/new_$m "${SHORT[@]}" "${QUICK[@]}"
  done
  run ${G[0]} $D/earlystop python -u train.py --config-name vietnam_corrdet training.io.regression_checkpoint_path=$U \
    training.seed=0 run.out_dir=$D/earlystop training.hp.training_duration=40960 training.io.validation_freq=10240 \
    training.io.patience=0 "${QUICK[@]}"
) &
P0=$!
(  # GPU 1: exact resume
  for x in a a2; do
    run ${G[1]} $D/resume_$x python -u train.py --config-name vietnam_corrflow training.io.regression_checkpoint_path=$U \
      training.seed=0 run.out_dir=$D/resume_$x "${RESUME[@]}" "${QUICK[@]}" --deterministic
  done
  ( export CUDA_VISIBLE_DEVICES=${G[1]}; cd $T
    python -u train.py --config-name vietnam_corrflow training.io.regression_checkpoint_path=$U training.seed=0 "${RESUME[@]}" \
      run.out_dir=$D/resume_b "${QUICK[@]}" --deterministic > $D/resume_b.stdout 2>&1 &
    pid=$!
    until grep -qE "main: samples +1[5-9]," $D/resume_b/train.log 2>/dev/null || ! kill -0 $pid 2>/dev/null; do sleep 2; done
    kill -USR1 $pid; wait $pid; echo "resume_b stopped: $(grep -c 'Stopped by a signal' $D/resume_b/train.log) signal stop(s)"
    python -u train.py --config-name vietnam_corrflow training.io.regression_checkpoint_path=$U training.seed=0 "${RESUME[@]}" \
      run.out_dir=$D/resume_b "${QUICK[@]}" --deterministic >> $D/resume_b.stdout 2>&1 )
) &
P1=$!
wait $P0; wait $P1

python - $D <<'PY'
import csv, glob, os, re, sys
import torch
d = sys.argv[1]
pat = re.compile(r"main: samples\s+([\d,]+)\s+loss\s+([\d.eE+-]+)")
def losses(run):
    return {int(m.group(1).replace(",", "")): float(m.group(2))
            for m in map(pat.search, open(f"{d}/{run}/train.log", errors="ignore")) if m}
ok = True
print("1. exact resume")
A, A2, B = losses("resume_a"), losses("resume_a2"), losses("resume_b")
det = A == A2
same = A == B
va = list(csv.DictReader(open(f"{d}/resume_a/val_history.csv")))
vb = list(csv.DictReader(open(f"{d}/resume_b/val_history.csv")))
same_val = [{k: v for k, v in r.items() if k != "time_utc"} for r in va] == \
           [{k: v for k, v in r.items() if k != "time_utc"} for r in vb]
same_w = True
for tag in ("ema", "raw"):
    fa, fb = (glob.glob(f"{d}/{x}/best/*.{tag}.*.pt") for x in ("resume_a", "resume_b"))
    if len(fa) != 1 or len(fb) != 1 or os.path.basename(fa[0]) != os.path.basename(fb[0]):
        same_w = False
        continue
    wa, wb = (torch.load(f[0], map_location="cpu") for f in (fa, fb))
    same_w &= all(torch.equal(wa[k], wb[k]) for k in wa)
stops = open(f"{d}/resume_b/train.log").read().count("Stopped by a signal")
print(f"  deterministic (two uninterrupted runs equal): {det}; stopped and resumed {stops} time(s)")
print(f"  stopped-and-resumed vs uninterrupted: losses equal {same} ({len(A)} points), validation equal {same_val} "
      f"({len(va)} checks, every column incl. raw validation, training-loss mean, gradient norms), best weights equal (EMA and raw) {same_w}")
ok &= det and same and same_val and same_w and stops == 1
print("2. early stopping")
done = open(f"{d}/earlystop/DONE").read().strip() if os.path.exists(f"{d}/earlystop/DONE") else "no DONE file"
rows = list(csv.DictReader(open(f"{d}/earlystop/val_history.csv")))
good = "early stopping" in done and len(rows) == 1
ok &= good
print(f"  {'ok' if good else 'FAILED'}: {done}; {len(rows)} validation(s)")
print("3. every run finished and saved its files")
for run in [f"new_{m}" for m in ("unet", "corrdiff", "corrflow", "corrdet")] + ["resume_a", "resume_a2", "resume_b", "earlystop"]:
    r = f"{d}/{run}"
    err = "Traceback" in open(f"{r}.stdout", errors="ignore").read()
    nb, nf = (len(os.listdir(f"{r}/{x}")) if os.path.isdir(f"{r}/{x}") else 0 for x in ("best", "final"))
    good = os.path.exists(f"{r}/DONE") and not err and nb == 2 and nf == 2 and os.path.exists(f"{r}/loss_curves.png")
    ok &= good
    print(f"  {run:10s} {'ok' if good else 'FAILED'}: DONE {os.path.exists(f'{r}/DONE')}, error {err}, best {nb}, final {nf}, "
          f"figure {os.path.exists(f'{r}/loss_curves.png')}")
print("CHECK PASSED" if ok else "CHECK FAILED")
sys.exit(0 if ok else 1)
PY
rc=$?
for x in resume_a resume_b earlystop; do [ -f $D/$x/loss_curves.png ] || { echo "no loss figure in $x"; rc=1; }; done
cp $D/*/train.log $P/ 2>/dev/null
echo "End: $(date -u)"
exit $rc
