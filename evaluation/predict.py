"""Predictions of a trained run on a set of hours: the precipitation field of every ensemble member, in mm/hr.

    python evaluation/predict.py --run $CORRFLOW_RUNS/corrflow_s0 --split val
    python evaluation/predict.py --run $CORRFLOW_RUNS/corrdiff_s0 --split year --allow-test --steps 50

The weights are the run's best/ EMA file (--checkpoint for another one); a corrector adds its residual to the U-Net
it was trained on. The models, samplers, noise and precision are those of sampling.py (--solver, --steps, --members).

Hours (paths.hours): val = the 2024 validation hours, every --stride-th; test = 2025, the broad sample and the
heavy-rain hours; steps = the hours of the step curves; year = every hour of 2025. The 2025 splits need --allow-test.

Writes <out>/<name>/<folder>/<hour index>.npz with mm (members, H, W) float32, NaN outside land (folder: val, or 2025
for every 2025 split, so the test and step hours are read from the whole-year predictions), and
<out>/<name>/source_<split>.json. Hours already written are skipped, so a stopped job can be rerun.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sampling import Sampler                                                    # noqa: E402
from paths import FOLDER, OUT, SETS, hours                                      # noqa: E402
from models import run_config                                                   # noqa: E402
from dataset import dataset_from_config                                         # noqa: E402


def best_file(run):
    files = [f for f in os.listdir(os.path.join(run, "best")) if ".ema." in f]
    if len(files) != 1:
        raise RuntimeError(f"{run}/best holds {files}, expected one EMA file")
    return os.path.join(run, "best", files[0])


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder: $CORRFLOW_RUNS/<model>_s<seed>")
    ap.add_argument("--split", choices=["val", "test", "steps", "year"], required=True)
    ap.add_argument("--solver", default=None, help="corrflow: euler or heun; corrdiff: heun or published")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--stride", type=int, default=24, help="val: every n-th validation hour")
    ap.add_argument("--checkpoint", default=None, help="weights other than best/ (e.g. a 1 M checkpoint)")
    ap.add_argument("--name", default=None, help="output folder name (default from run, solver and steps)")
    ap.add_argument("--sets", default=SETS)
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="first N hours only")
    ap.add_argument("--out", default=os.path.join(OUT, "predictions"))
    ap.add_argument("--device", default="cuda", help="cpu for a quick check without a GPU (float32: CorrDiff's "
                    "networks accept autocast on CUDA only)")
    ap.add_argument("--overwrite", action="store_true",
                    help="recompute every hour, also when the output folder holds predictions with other settings")
    ap.add_argument("--precision", choices=["float32", "bfloat16"], default="float32",
                    help="bfloat16: the training precision, for the precision check (output folder suffix _bf16)")
    args = ap.parse_args()
    if args.split != "val" and not args.allow_test:
        sys.exit("2025 stays closed until every checkpoint and sampler setting is fixed; then add --allow-test.")

    if (args.steps is not None and args.steps < 1) or args.members < 1:
        sys.exit("--steps and --members must be at least 1")
    ckpt = args.checkpoint or best_file(args.run)
    cfg = run_config(ckpt)
    run_stats = os.path.join(args.run, "stats.json")
    if not os.path.exists(run_stats):
        sys.exit(f"{run_stats} is missing: the run's normalization is needed to check the dataset")
    if json.load(open(run_stats)) != json.load(open(cfg.dataset.stats_path)):
        sys.exit(f"the normalization of the dataset ({cfg.dataset.stats_path}) differs from the run's ({run_stats})")
    dataset = dataset_from_config(cfg.dataset, {"time_range": None})
    sampler = Sampler(ckpt, dataset, torch.device(args.device), args.solver, args.steps, args.members, cfg,
                      args.precision)
    base = os.path.basename(os.path.normpath(args.run))
    name = args.name or (base if sampler.solver is None else f"{base}_{sampler.solver}{sampler.steps}")
    if args.checkpoint and not args.name:
        name += "_" + os.path.basename(ckpt).split(".")[-2]
    if args.precision == "bfloat16" and not args.name:
        name += "_bf16"

    times = np.array(dataset.time(), dtype="datetime64[s]")
    land = dataset.land_mask[0].numpy().astype(bool)
    idx, _ = hours(args.split, times, args.stride, args.sets)
    if args.limit:
        idx = idx[:args.limit]
    out_dir = os.path.join(args.out, name, FOLDER.get(args.split, args.split))
    os.makedirs(out_dir, exist_ok=True)
    source = {"run": args.run, **sampler.describe(), "device": args.device, "data": cfg.dataset.data_path,
              "sets": args.sets, "split": args.split, "stride": args.stride if args.split == "val" else None,
              "hours": len(idx)}
    settings = {k: v for k, v in source.items() if k not in ("hours", "split", "stride", "sets", "run")}
    settings["checkpoint_sha256"] = sha256(ckpt)
    settings["unet_sha256"] = sha256(sampler.unet_path)
    settings_file = os.path.join(out_dir, "settings.json")          # one per folder, shared by every split
    if os.path.exists(settings_file):
        old = json.load(open(settings_file))
        changed = [k for k in settings if old.get(k) != settings[k]]
        if changed and not args.overwrite:
            sys.exit(f"{out_dir} holds predictions with other settings ({', '.join(changed)}); "
                     "use another --out or --name, or --overwrite")
        if changed:
            for f in os.listdir(out_dir):
                if f.endswith(".npz"):
                    os.remove(os.path.join(out_dir, f))
            print(f"--overwrite: removed the predictions with other settings in {out_dir}", flush=True)
    elif any(f.endswith(".npz") for f in os.listdir(out_dir)) and not args.overwrite:
        sys.exit(f"{out_dir} holds predictions without a settings.json; use another --out or --name, or --overwrite")
    json.dump(settings, open(settings_file, "w"), indent=2)
    json.dump(source, open(os.path.join(args.out, name, f"source_{args.split}.json"), "w"), indent=2)
    print(json.dumps(source, indent=2), flush=True)

    t0, done = time.time(), 0
    for i, zi in enumerate(idx):
        path = os.path.join(out_dir, f"{zi}.npz")
        if os.path.exists(path) and not args.overwrite:
            continue
        _, x, _ = dataset[int(zi)]
        z = sampler(torch.from_numpy(x)[None].to(sampler.device))
        mm = np.clip(np.expm1(dataset.denormalize_output(z[:, 0].cpu().numpy())), 0, None)
        tmp = path[:-len(".npz")] + ".tmp.npz"
        np.savez_compressed(tmp, mm=np.where(land[None], mm, np.nan).astype(np.float32))
        os.replace(tmp, path)
        done += 1
        if done % 100 == 0:
            print(f"  {i + 1}/{len(idx)}  {(time.time() - t0) / done:.3f} s/hour", flush=True)
    print(f"done: {len(idx)} hours ({done} new) in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
