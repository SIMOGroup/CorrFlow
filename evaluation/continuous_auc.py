"""ROC area of continuous rainfall outputs on the broad sample of 2025 (CPU).

The paper's ROC area (bootstrap.py, AUC_<thr>) ranks cells by the exceedance probability of the members, so a
deterministic output has a single operating point. Here every method is also ranked by a continuous score: its
rainfall amount (Bilinear, U-Net, CorrDet) or its ensemble mean (CorrDiff, CorrFlow). The event is ERA5-Land > thr
(as bootstrap.py), at 1, tau99 and 10 mm/hr, pooled over all land cells of the 1,999 broad-sample hours. Ties get
average ranks (Mann-Whitney form of the ROC area). The probability-based area is recomputed the same way and checked
against the bootstrap table, so both columns come from one code path.

    python continuous_auc.py --boot <bootstrap dir> --out <dir> [--hours N]
"""
import argparse
import csv
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from era5 import era5_bilinear_mm                                               # noqa: E402
from paths import DATA, OUT, hours                                              # noqa: E402

PRED = os.path.join(OUT, "predictions")
RUNS = ["bilinear_mm", "unet_s0", "corrdet_s0", "corrdet_s1", "corrdiff_s0_heun50", "corrdiff_s1_heun50",
        "corrflow_s0_euler1", "corrflow_s1_euler1"]
THRESHOLDS = (1.0, 3.31271, 10.0)


def auc(score, event):
    """Mann-Whitney ROC area with average ranks for ties."""
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    first = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    rank = (first + (cnt + 1) / 2.0)[inv]
    n1 = int(event.sum())
    n0 = event.size - n1
    return (rank[event].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hours", type=int, default=None, help="smoke test: first N hours, no check against the table")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ds = xr.open_dataset(DATA, engine="zarr", chunks=None)
    land = ~np.isnan(ds["tp"].isel(time=0).values)
    zis, tags = hours("test", ds["time"].values)
    zis = zis[tags["sample"]][:args.hours]
    times = ds["time"].values[zis]
    n = len(zis) * int(land.sum())
    print(f"{len(zis)} hours, {int(land.sum())} land cells, {n:,} points", flush=True)
    target = np.empty(n, np.float32)
    mean = {m: np.empty(n, np.float32) for m in RUNS}
    prob = {m: {t: np.empty(n, np.float32) for t in THRESHOLDS} for m in RUNS}
    for j, (zi, t) in enumerate(zip(zis, times)):
        sl = slice(j * int(land.sum()), (j + 1) * int(land.sum()))
        target[sl] = np.expm1(ds["tp"].isel(time=int(zi)).values)[land]
        for m in RUNS:
            if m == "bilinear_mm":
                mem = era5_bilinear_mm(t)[None]
            else:
                mem = np.load(os.path.join(PRED, m, "2025", f"{zi}.npz"))["mm"]
            mem = mem[:, land]
            mean[m][sl] = mem.mean(0)
            for thr in THRESHOLDS:
                prob[m][thr][sl] = (mem > thr).mean(0)
        if (j + 1) % 200 == 0:
            print(f"  {j + 1}/{len(zis)} hours", flush=True)
    tab = {(r["metric"], r["method"]): float(r["value"])
           for r in csv.DictReader(open(os.path.join(args.boot, "main_sample_era5land.csv"))) if r["subset"] == "sample"}
    rows = []
    for thr in THRESHOLDS:
        event = target > thr
        print(f"threshold {thr:g}: event frequency {event.mean():.5f}")
        for m in RUNS:
            a_c, a_p = auc(mean[m], event), auc(prob[m][thr], event)
            key = (f"AUC_{thr:g}", m)
            ref = tab.get(key)
            if args.hours is None and ref is not None and abs(a_p - ref) > 2e-4:
                raise SystemExit(f"MISMATCH {m} {thr:g}: probability AUC {a_p:.6f} vs bootstrap table {ref:.6f}")
            print(f"  {m:20s} continuous {a_c:.4f}  probability {a_p:.4f}  (table {ref})")
            rows.append({"threshold": f"{thr:g}", "method": m, "auc_continuous": f"{a_c:.6f}",
                         "auc_probability": f"{a_p:.6f}", "event_frequency": f"{event.mean():.6f}"})
    with open(os.path.join(args.out, "continuous_auc.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {args.out}/continuous_auc.csv")


if __name__ == "__main__":
    main()
