"""Score every checkpoint on the validation set and name the one with the lowest loss.

One procedure for every model (conf/vietnam_selection.yaml): the 2024 hours outside selection.exclude_period,
residuals and conditioning from one U-Net, and each model's own training loss on fixed inputs
(selection/validation_set.py, the same code that validates during training). Writes one CSV row per
checkpoint and prints the best checkpoint of each run folder. Never reads 2025.

    python select_checkpoints.py --model unet --out <csv> "<run>/checkpoints/UNet.ema.*.pt"
    python select_checkpoints.py --model corrflow --unet <U-Net weights> --out <csv> "<run>/checkpoints/FlowUNet.ema.*.pt"
"""
import argparse
import csv
import glob
import os
import re
import sys
import time

import torch
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "training")))
from models import CONF_DIR, kind_from_file, load_weights                       # noqa: E402
from synthetic_residual import from_config as synthetic_from_config         # noqa: E402
from validation_set import validation_dataset, load_hours, residuals, score, corrdiff_sigmas  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("checkpoints", nargs="+", help="checkpoint files or glob patterns")
ap.add_argument("--model", required=True, choices=["unet", "corrflow", "corrdet", "corrdiff"])
ap.add_argument("--out", required=True, help="CSV to write")
ap.add_argument("--unet", help="U-Net weights the correctors were trained on (correctors only)")
ap.add_argument("--hour-stride", type=int, default=None, help="default: from the config (smoke tests: larger)")
ap.add_argument("--config-name", default="vietnam_selection")
ap.add_argument("--synthetic", action="store_true", help="controlled experiment: synthetic residual (conf/synthetic/vietnam.yaml)")
args = ap.parse_args()
if (args.model == "unet") == bool(args.unet):
    sys.exit("--unet is needed for a corrector and not for the U-Net")

from hydra import initialize_config_dir, compose                            # noqa: E402
with initialize_config_dir(version_base="1.2", config_dir=CONF_DIR):
    cfg = compose(config_name=args.config_name, overrides=["+synthetic=vietnam"] if args.synthetic else [])
OmegaConf.resolve(cfg)
sel = cfg.selection
stride = args.hour_stride or int(sel.hour_stride)
exclude_period = list(sel.exclude_period)
synthetic = synthetic_from_config(cfg)
if synthetic and args.model == "unet":
    sys.exit("--synthetic is for correctors only")

device = torch.device("cuda")
amp_dtype, enable_amp = torch.bfloat16, cfg.training.perf.fp_optimizations.startswith("amp")
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False


def step_of(f):
    return int(re.search(r"\.(\d+)\.(?:pt|mdlus)$", f).group(1))


files = sorted({f for pat in args.checkpoints for f in glob.glob(pat)}, key=step_of)
if not files:
    sys.exit("No checkpoint files matched.")


def load(path):
    """Any weights file (.pt with its run's config.yaml, or an older .mdlus), ready for scoring."""
    return load_weights(path, cfg=cfg, dataset=val_ds).eval().requires_grad_(False).to(device)


val_ds = validation_dataset(cfg)
land_mask = val_ds.land_mask
t0 = time.time()
data = load_hours(val_ds, stride, exclude_period, batch_size=int(sel.batch_size))
if args.model != "unet":
    data = residuals(data, load(args.unet), device, bool(cfg.model.hr_mean_conditioning), amp_dtype, enable_amp,
                     batch_size=int(sel.batch_size), synthetic=synthetic, synthetic_seed=int(sel.noise_seed) + 1)
print(f"Validation set: {len(data['hours']):,} hours (stride {stride}, excluding {exclude_period[0]} to "
      f"{exclude_period[1]}), ready in {time.time() - t0:.0f} s" + (f"; U-Net {args.unet}" if args.unet else ""), flush=True)
if args.model == "corrdiff":
    print("Noise levels sigma: " + ", ".join(
        f"{s:.3f}" for s in corrdiff_sigmas(int(sel.levels))), flush=True)


def network(f):
    if kind_from_file(f) != args.model:
        sys.exit(f"{f} is not a {args.model} file")
    return load(f)


rows = []
for f in files:
    t0 = time.time()
    loss = score(args.model, network(f), data, land_mask, device, amp_dtype, enable_amp, sel)
    rows.append({"model": args.model, "run": os.path.dirname(os.path.dirname(os.path.abspath(f))), "checkpoint": f,
                 "step": step_of(f), "val_loss": f"{loss:.6f}", "hours": len(data["hours"]), "hour_stride": stride,
                 "excluded": " to ".join(exclude_period), "noise_seed": int(sel.noise_seed), "unet": args.unet or "",
                 "synthetic": bool(synthetic)})
    print(f"{step_of(f):>12,}  val_loss {loss:.6f}  ({time.time() - t0:.0f} s)  {f}", flush=True)
    torch.cuda.empty_cache()

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for run in dict.fromkeys(r["run"] for r in rows):
    rs = [r for r in rows if r["run"] == run]
    best = min(rs, key=lambda r: float(r["val_loss"]))
    print(f"Best in {run}: step {best['step']:,} (val_loss {best['val_loss']}, {len(rs)} checkpoints) {best['checkpoint']}")
print(f"-> {args.out}")
