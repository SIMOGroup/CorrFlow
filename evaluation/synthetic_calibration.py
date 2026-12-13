"""Scale of the synthetic residual (training/synthetic_residual.py) for the controlled experiment.

On a fixed random sample of training hours (2017-2023), with the chosen U-Net, the real residual
R = target - mu is compared with the synthetic spread s1(mu) = floor + rain(mu) at scale 1, on wet land
cells (the U-Net's rain >= 0.1 mm/hr). The scale is RMS(R) / RMS(s1) there, so the synthetic residual has
the real residual's spread where it rains. Dry land cells are reported for reference. CPU only.

    python synthetic_calibration.py --unet <U-Net weights> --hours 500 --out <json>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "training")))
from synthetic_residual import SyntheticResidual                         # noqa: E402
from models import load_weights                                          # noqa: E402
from losses import unet_output                                           # noqa: E402
sys.path.insert(0, HERE)
from paths import DATA as ZARR, STATS                                     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unet", required=True)
    ap.add_argument("--hours", type=int, default=500)
    ap.add_argument("--floor", type=float, default=0.1)
    ap.add_argument("--wet-mm", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))

    ds = xr.open_dataset(ZARR, engine="zarr", chunks=None)
    years = ds["time"].dt.year.values
    pool = np.flatnonzero((years >= 2017) & (years <= 2023))
    hours = np.sort(np.random.default_rng(args.seed).choice(pool, size=args.hours, replace=False))
    st = json.load(open(STATS))
    m_in, s_in = st["input"]["tp_coarse"]["mean"], st["input"]["tp_coarse"]["std"] + 1e-6
    m_out, s_out = st["output"]["tp"]["mean"], st["output"]["tp"]["std"] + 1e-6
    land = ~np.isnan(ds["tp"].isel(time=0).values)
    syn = SyntheticResidual(1.0, args.floor, 2.0, STATS)
    unet = load_weights(args.unet).eval().requires_grad_(False)
    wet_log = np.log1p(args.wet_mm)

    sums = {"wet": [0.0, 0.0, 0], "dry": [0.0, 0.0, 0]}            # sum R^2, sum s1^2, count
    for i in range(0, len(hours), args.batch):
        idx = hours[i:i + args.batch]
        x = np.nan_to_num(ds["tp_coarse"].isel(time=idx).values, nan=0.0)
        y = ds["tp"].isel(time=idx).values
        img_lr = torch.from_numpy(((x - m_in) / s_in)[:, None].astype(np.float32))
        with torch.no_grad():
            mu = unet_output(unet, img_lr)
        mu = mu[:, 0].numpy()
        res = (y - m_out) / s_out - mu
        rain = syn.rain(torch.from_numpy(mu)).numpy()
        s1 = args.floor + rain
        for key, sel in (("wet", (rain >= wet_log) & land), ("dry", (rain < wet_log) & land)):
            sums[key][0] += float(np.sum(res[sel] ** 2))
            sums[key][1] += float(np.sum(s1[sel] ** 2))
            sums[key][2] += int(sel.sum())
        print(f"{i + len(idx)}/{len(hours)} hours", flush=True)

    out = {"unet": args.unet, "hours": int(len(hours)), "seed": args.seed, "floor": args.floor,
           "wet_mm": args.wet_mm, "corr_cells": 2.0}
    for key, (r2, s2, n) in sums.items():
        out[key] = {"cells": n, "rms_residual": (r2 / n) ** 0.5, "rms_s1": (s2 / n) ** 0.5}
    out["scale"] = out["wet"]["rms_residual"] / out["wet"]["rms_s1"]
    out["dry"]["rms_synthetic"] = out["scale"] * out["dry"]["rms_s1"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
