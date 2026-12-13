"""Checks of the satellite references (independent.py) before they are used: grid, time labels and alignment.

1. Grid: every ERA5-Land cell centre is the centre of the four satellite cells averaged into it.
2. Time labels: each IMERG day holds 48 half-hours and each GSMaP day 24 hours, starting at 00:00 UTC of that day.
3. Alignment: for hours sampled every 7 h over 2024-2025, the spatial correlation over land (log1p) of the hour
   ending at T in one product with the hour ending at T + lag in another, lag -3..+3 h: IMERG with GSMaP (two
   satellite products, the decisive test of the time conversion) and each with ERA5-Land. With the right conversion
   IMERG and GSMaP agree best at lag 0. ERA5-Land is reported too; its peak can be broader, since ERA5's rain may
   come earlier or later than observed.

PASS needs 1, 2 and IMERG-GSMaP agreeing best at lag 0. Writes <out>/check_satellites.json and _hours.csv.
"""
import argparse
import datetime as dt
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from independent import NX, NY, R0, C0, reference_hour                          # noqa: E402
from paths import DATA, SATELLITES                                               # noqa: E402

LAGS = list(range(-3, 4))


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else np.nan


def check_grid(lat, lon):
    sat = np.load(sorted(glob.glob(os.path.join(SATELLITES, "imerg", "*.npz")))[0])
    slat, slon = sat["lat"], sat["lon"]
    la = 0.5 * (slat[R0:R0 + NY] + slat[R0 + 1:R0 + NY + 1])
    lo = 0.5 * (slon[C0:C0 + NX] + slon[C0 + 1:C0 + NX + 1])
    off = max(np.abs(la - lat).max(), np.abs(lo - lon).max())
    return {"satellite_rows": len(slat), "satellite_cols": len(slon), "largest_centre_offset_deg": float(off),
            "ok": bool(off < 1e-4)}


def check_labels(product, steps, minutes):
    bad, status = [], {}
    files = sorted(glob.glob(os.path.join(SATELLITES, product, "*.npz")))
    for f in files:
        z = np.load(f)
        day = dt.datetime.strptime(os.path.basename(f)[:8], "%Y%m%d").replace(tzinfo=dt.timezone.utc)
        want = [int((day + dt.timedelta(minutes=minutes * i)).timestamp() * 1000) for i in range(steps)]
        if list(z["time_start"].astype(np.int64)) != want:
            bad.append(os.path.basename(f))
        for s in z["status"]:
            status[str(s)] = status.get(str(s), 0) + 1
    return {"days": len(files), "days_with_unexpected_labels": len(bad), "first_bad": bad[:5], "status": status,
            "ok": not bad}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ds = xr.open_dataset(DATA, engine="zarr", chunks=None)
    times = ds["time"].values
    land = ~np.isnan(ds["tp"].isel(time=0).values)
    lat, lon = ds["latitude"].values, ds["longitude"].values
    result = {"grid": check_grid(lat, lon), "labels": {"imerg": check_labels("imerg", 48, 30),
                                                       "gsmap": check_labels("gsmap", 24, 60)}}
    print(json.dumps(result, indent=2), flush=True)

    idx = np.flatnonzero(times.astype("datetime64[Y]") >= np.datetime64("2024", "Y"))[3:-3:args.stride]
    rows = []
    for n, zi in enumerate(idx):
        t = times[zi]
        sat = {p: {lag: reference_hour(p, t + np.timedelta64(lag, "h")) for lag in LAGS} for p in ("imerg", "gsmap")}
        if sat["imerg"][0] is None or sat["gsmap"][0] is None:
            continue
        e5l = {lag: ds["tp"].isel(time=int(zi + lag)).values[land] for lag in LAGS}
        rec = {"time": str(t)[:16]}
        for lag in LAGS:
            g = sat["gsmap"][lag]
            rec[f"imerg_gsmap{lag:+d}"] = corr(np.log1p(sat["imerg"][0][land]), np.log1p(g[land])) \
                if g is not None else np.nan
            for p in ("imerg", "gsmap"):
                rec[f"{p}_era5land{lag:+d}"] = corr(np.log1p(sat[p][0][land]), e5l[lag])
        rows.append(rec)
        if (n + 1) % 500 == 0:
            print(f"  {n + 1}/{len(idx)} hours", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "check_satellites_hours.csv"), index=False)
    align = {}
    for pair in ("imerg_gsmap", "imerg_era5land", "gsmap_era5land"):
        cols = [f"{pair}{lag:+d}" for lag in LAGS]
        mean = df[cols].mean()
        full = df[cols].dropna()
        best = full.idxmax(axis=1).str.replace(pair, "").astype(int)
        align[pair] = {"hours_with_every_lag": len(full),
                       "mean_corr_by_lag": {lag: round(float(mean[c]), 4) for lag, c in zip(LAGS, cols)},
                       "best_lag": LAGS[int(np.argmax(mean.values))],
                       "share_of_hours_best_at_lag": {lag: round(float((best == lag).mean()), 3) for lag in LAGS}}
    result["alignment"] = {"hours": len(df), "lag_meaning": "second product at T + lag", **align}
    result["pass"] = bool(result["grid"]["ok"] and result["labels"]["imerg"]["ok"] and result["labels"]["gsmap"]["ok"]
                          and align["imerg_gsmap"]["best_lag"] == 0)
    json.dump(result, open(os.path.join(args.out, "check_satellites.json"), "w"), indent=2)
    print(json.dumps(result["alignment"], indent=2))
    print("SATELLITE CHECK PASSED" if result["pass"] else "SATELLITE CHECK FAILED")
    sys.exit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
