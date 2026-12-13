"""Calibration diagnostics against ERA5-Land on cells chosen by the input, and a units audit (CPU).

For each method, over the random 2025 hours (the broad sample, or the 300 random hours of the step sweep for step
settings), on land cells split by the ERA5 input (wet: at least 0.1 mm/hr, dry: below), all pooled over hours:
    spread      sqrt of the mean unbiased member variance; rmse of the ensemble mean;
    ssr         sqrt((K + 1) / K) spread / rmse,
    cov80       share of cells inside the central 80% interval of the members (np.quantile, inclusive, as scores.py),
    ties0       share of cells where the target and all members are exactly 0 (they count as inside),
    cov80_no0   cov80 without those cells (a diagnostic only: the exclusion depends on the outcome),
    below/above share of cells below / above the 80% interval (the two tails of the misses),
    rank_low/rank_high  share of target ranks 0 and K (ties broken at random, as scores.py), 1 / (K + 1) if calibrated.
Units audit: over the same hours, the land mean of the target, of each method's ensemble mean (mm/hr, as written by
predict.py) and, on the broad sample, of IMERG and GSMaP for the hour ending at T.

    python calibration_check.py --method corrflow_s0_euler1 --hours sample --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import DATA, OUT, hours                                              # noqa: E402
from independent import reference_hour                                          # noqa: E402

PRED = os.path.join(OUT, "predictions")
FIELDS = ("n", "var", "se", "inside", "ties0", "inside_no0", "below", "above", "rank_low", "rank_high", "obs", "mean")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, help="prediction folder name, e.g. corrflow_s0_euler1")
    ap.add_argument("--hours", choices=["sample", "steps"], required=True,
                    help="sample: the 1,999 random hours; steps: the 300 random hours of the step sweep")
    ap.add_argument("--satellites", action="store_true", help="also the land means of IMERG and GSMaP (units audit)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ds = xr.open_dataset(DATA, engine="zarr", chunks=None)
    times = ds["time"].values
    zis, tags = hours("test" if args.hours == "sample" else "steps", times)
    zis = zis[tags["sample"]][:args.limit]
    land = ~np.isnan(ds["tp"].isel(time=0).values)
    rng = np.random.default_rng(12345)
    acc = {s: dict.fromkeys(FIELDS, 0.0) for s in ("wet", "dry", "land")}
    sat = {"imerg": [0.0, 0.0, 0], "gsmap": [0.0, 0.0, 0]}
    k = None
    for zi in zis:
        obs = np.expm1(ds["tp"].isel(time=int(zi)).values)[land].astype(np.float64)
        wet_by = np.clip(np.expm1(ds["tp_coarse"].isel(time=int(zi)).values), 0, None)[land]
        e = np.load(os.path.join(PRED, args.method, "2025", f"{zi}.npz"))["mm"][:, land].astype(np.float64)
        k = e.shape[0]
        m = e.mean(0)
        var = e.var(0, ddof=1)
        lo, hi = np.quantile(e, [0.1, 0.9], axis=0)
        inside = (obs >= lo) & (obs <= hi)
        ties0 = (obs == 0) & np.all(e == 0, axis=0)
        below, ties = np.sum(e < obs, axis=0), np.sum(e == obs, axis=0)
        rank = below + np.floor(rng.random(obs.size) * (ties + 1)).astype(int)
        for name, sel in (("wet", wet_by >= 0.1), ("dry", wet_by < 0.1), ("land", np.ones(obs.size, bool))):
            a = acc[name]
            a["n"] += sel.sum()
            a["var"] += var[sel].sum()
            a["se"] += ((m - obs) ** 2)[sel].sum()
            a["inside"] += inside[sel].sum()
            a["ties0"] += ties0[sel].sum()
            a["inside_no0"] += (inside & ~ties0)[sel].sum()
            a["below"] += (obs < lo)[sel].sum()
            a["above"] += (obs > hi)[sel].sum()
            a["rank_low"] += (rank == 0)[sel].sum()
            a["rank_high"] += (rank == k)[sel].sum()
            a["obs"] += obs[sel].sum()
            a["mean"] += m[sel].sum()
        if args.satellites:
            for ref in sat:
                r = reference_hour(ref, times[zi])
                if r is not None:
                    sat[ref][0] += np.nansum(r[land])
                    sat[ref][1] += obs.sum()
                    sat[ref][2] += land.sum()
    res = {"method": args.method, "hours": args.hours, "n_hours": int(len(zis)), "members": int(k)}
    for name, a in acc.items():
        n = a["n"]
        spread, rmse = np.sqrt(a["var"] / n), np.sqrt(a["se"] / n)
        res[name] = {"cells": int(n), "target_mean_mm_hr": a["obs"] / n, "ens_mean_mm_hr": a["mean"] / n,
                     "spread": spread, "rmse": rmse, "ssr": np.sqrt((k + 1) / k) * spread / rmse,
                     "cov80": a["inside"] / n, "ties0": a["ties0"] / n,
                     "cov80_no0": a["inside_no0"] / (n - a["ties0"]) if n > a["ties0"] else None,
                     "below": a["below"] / n, "above": a["above"] / n,
                     "rank_low": a["rank_low"] / n, "rank_high": a["rank_high"] / n, "rank_flat": 1 / (k + 1)}
    if args.satellites:
        res["satellites_land_mean_mm_hr"] = {ref: {"product": v[0] / v[2], "era5land_same_hours": v[1] / v[2]}
                                             for ref, v in sat.items() if v[2]}
    os.makedirs(args.out, exist_ok=True)
    json.dump(res, open(os.path.join(args.out, f"{args.method}_{args.hours}.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
