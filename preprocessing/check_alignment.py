"""Spatial alignment of the ERA5 input and the ERA5-Land target in the zarr store. CPU only.

For random wet hours, the spatial correlation over land cells between the target and the input, as stored and
shifted by one cell north, south, east or west, or flipped north-south. Aligned fields correlate best as stored.
Also the correlation of the 2017-2025 mean maps (log1p space) under the same shifts.

    python check_alignment.py --data <folder with vietnam_data.zarr> --out <json> [--hours 1000]
"""
import argparse
import json
import os

import numpy as np
import xarray as xr


def shifted(a, kind):
    if kind == "stored":
        return a
    if kind == "flip_ns":
        return a[..., ::-1, :]
    dy, dx = {"north": (-1, 0), "south": (1, 0), "west": (0, -1), "east": (0, 1)}[kind]
    return np.roll(a, (dy, dx), axis=(-2, -1))


def corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=int, default=1000)
    args = ap.parse_args()
    z = xr.open_zarr(os.path.join(args.data, "vietnam_data.zarr"), consolidated=True, chunks=None)
    land = ~np.isnan(z["tp"].isel(time=0).values)
    inner = land.copy()
    inner[[0, 1, -2, -1], :] = False
    inner[:, [0, -1]] = False
    n = z.sizes["time"]
    idx = np.sort(np.random.default_rng(2026).choice(n, size=args.hours, replace=False))
    kinds = ["stored", "north", "south", "west", "east", "flip_ns"]
    per = {k: [] for k in kinds}
    mean_tp = np.zeros(land.shape)
    mean_tc = np.zeros(land.shape)
    used = 0
    for i in idx:
        tp = np.nan_to_num(z["tp"].isel(time=int(i)).values)
        tc = np.nan_to_num(z["tp_coarse"].isel(time=int(i)).values)
        mean_tp += tp
        mean_tc += tc
        if tp[inner].std() == 0 or tc[inner].std() == 0 or np.expm1(tp[inner]).mean() < 0.05:
            continue
        used += 1
        for k in kinds:
            per[k].append(corr(tp[inner], shifted(tc, k)[inner]))
    out = {"data": args.data, "hours_sampled": len(idx), "wet_hours_used": used, "cells": int(inner.sum()),
           "hourly_corr_mean": {k: float(np.mean(v)) for k, v in per.items()},
           "hourly_best_is_stored_share": float(np.mean(np.argmax(np.array([per[k] for k in kinds]), axis=0) == 0)),
           "mean_map_corr": {k: corr(mean_tp[inner], shifted(mean_tc, k)[inner]) for k in kinds}}
    json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
