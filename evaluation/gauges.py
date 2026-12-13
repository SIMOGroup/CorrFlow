"""Ground check: every method against Thailand's HII hourly rain gauges inside the domain, 2025.

Gauges: HII main and MOU watershed networks (open data of the Hydro-Informatics Institute, Thailand, in $CORRFLOW_DATA/independent/hii),
stations on our land grid with at least 90% of the 2025 hours valid; values flagged S (suspect) are dropped. The
gauge time is Thai local time (UTC+7) at the end of the hour, so the hour ending at local time F is the hour ending at
F - 7 h UTC, the convention of ERA5-Land and of the predictions. Each gauge is compared with the 0.1 degree cell that
contains it; a gauge measures a point and a cell is about 11 km wide, which hurts every method alike, so the methods
are compared with each other rather than read as absolute errors.

Scores, over every valid station-hour of 2025 (never hours chosen by the observed rain), per method: MAE of the
ensemble mean, CRPS, twCRPS at the thresholds of scores.py, spread and RMSE; and over UTC days on which a station has
all 24 hours: MAE and CRPS of the daily totals. Methods: the predictions of predict.py (whole year) and the references
ERA5-Land, ERA5 (bilinear, as the model input and in mm/hr), IMERG (Final run only) and GSMaP.

    python gauges.py --out <dir> [--limit-days N]
"""
import argparse
import csv
import io
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scores import crps_ensemble, TWCRPS_THRESHOLDS                             # noqa: E402
from era5 import era5_bilinear_mm                                               # noqa: E402
from independent import reference_hour                                          # noqa: E402
from paths import DATA, OUT                                                     # noqa: E402

HII = os.environ.get("CORRFLOW_DATA", "/path/to/data") + "/independent/hii"
ZIPS = ("main_hourly_2025.zip", "mou_hourly_2025.zip")
MIN_VALID = 0.90
UTC_OFFSET_H = 7
PREDS = ["unet_s0", "corrdet_s0", "corrdet_s1", "corrflow_s0_euler1", "corrflow_s1_euler1", "corrdiff_s0_heun50",
         "corrdiff_s1_heun50"]
REFS = ["era5land", "bilinear_log", "bilinear_mm", "imerg", "gsmap"]


SENTINELS = [-999.0, 9999.0, 999999.0]                                       # HII missing-value codes (none in 2025)


def stations(lat, lon, land):
    """Gauge stations on the land grid: code, latitude, longitude, grid row and column."""
    main = pd.read_csv(os.path.join(HII, "main_station_metadata.csv"), encoding="utf-8-sig")
    main = main.rename(columns={"Station_Code": "code", "Latitude": "lat", "Longitude": "lon"})[["code", "lat", "lon"]]
    zf = zipfile.ZipFile(os.path.join(HII, "mou_hourly_2025.zip"))
    last = sorted(n for n in zf.namelist() if n.endswith("0station_metadata.csv"))[-1]
    mou = pd.read_csv(io.BytesIO(zf.read(last)), encoding="utf-8-sig")
    mou = mou.rename(columns={"station_code": "code", "latitude": "lat", "longitude": "lon"})[["code", "lat", "lon"]]
    st = pd.concat([main, mou[~mou.code.isin(main.code)]], ignore_index=True).dropna()
    st = st[(st.lat >= lat.min() - 0.05) & (st.lat <= lat.max() + 0.05) & (st.lon >= lon.min() - 0.05)
            & (st.lon <= lon.max() + 0.05)].copy()
    st["i"] = np.abs(lat[None, :] - st.lat.values[:, None]).argmin(1)
    st["j"] = np.abs(lon[None, :] - st.lon.values[:, None]).argmin(1)
    return st[land[st.i, st.j]].reset_index(drop=True)


def gauge_series(codes, utc_hours):
    """(hours, stations) gauge rain in mm for the hours ending at utc_hours; NaN where missing, flagged S (suspect),
    negative or a missing-value code of HII."""
    frames = []
    for z in ZIPS:
        zf = zipfile.ZipFile(os.path.join(HII, z))
        for n in zf.namelist():
            c = re.sub(r"\.csv$", "", n.split("/")[-1])
            if n.endswith(".csv") and c in codes:
                frames.append(pd.read_csv(io.BytesIO(zf.read(n)), dtype=str))
    d = pd.concat(frames, ignore_index=True)
    flag = d.quality_flag.fillna("").str.strip().str.upper()
    d["r"] = pd.to_numeric(d.rainfall_1h, errors="coerce").where(flag != "S")
    d.loc[d.r.isin(SENTINELS) | (d.r < 0), "r"] = np.nan
    d["t"] = pd.to_datetime(d.measure_datetime) - pd.Timedelta(hours=UTC_OFFSET_H)
    d = d.dropna(subset=["r"]).drop_duplicates(["station_code", "t"])
    return d.pivot(index="t", columns="station_code", values="r").reindex(index=utc_hours, columns=codes).values


def score(name, x, y, days):
    """x (hours, K, S) method, y (hours, S) gauges -> hourly and daily scores (dicts)."""
    ok = np.isfinite(y) & np.isfinite(x).all(1)
    e = np.moveaxis(x, 1, 0)[:, ok]                                             # (K, N)
    o = y[ok]
    k = e.shape[0]
    mean = e.mean(0)
    out = {"method": name, "members": k, "station_hours": int(ok.sum()), "mae": np.abs(mean - o).mean(),
           "rmse": np.sqrt(((mean - o) ** 2).mean()), "bias": (mean - o).mean(), "crps": crps_ensemble(e, o)[0].mean()}
    for t in TWCRPS_THRESHOLDS:
        out[f"twcrps_{t:g}"] = crps_ensemble(np.maximum(e, t), np.maximum(o, t))[0].mean()
    out["spread"] = np.sqrt(e.var(0, ddof=1).mean()) if k > 1 else 0.0
    out["spread_skill"] = np.sqrt((k + 1) / k) * out["spread"] / out["rmse"] if k > 1 else 0.0
    xd, yd = [], []
    for d in np.unique(days):
        sel = days == d
        if sel.sum() != 24:
            continue
        full = np.isfinite(y[sel]).all(0) & np.isfinite(x[sel]).all((0, 1))
        xd.append(np.where(full[None], x[sel].sum(0), np.nan))
        yd.append(np.where(full, y[sel].sum(0), np.nan))
    xd, yd = np.stack(xd), np.stack(yd)
    okd = np.isfinite(yd) & np.isfinite(xd).all(1)
    ed, od = np.moveaxis(xd, 1, 0)[:, okd], yd[okd]
    out.update({"station_days": int(okd.sum()), "daily_mae": np.abs(ed.mean(0) - od).mean(),
                "daily_bias": (ed.mean(0) - od).mean(), "daily_crps": crps_ensemble(ed, od)[0].mean()})
    out = {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}
    per_station = {"crps": np.array([crps_ensemble(np.moveaxis(x[:, :, s], 1, 0)[:, ok[:, s]], y[ok[:, s], s])[0].mean()
                                     if ok[:, s].any() else np.nan for s in range(y.shape[1])])}
    return out, per_station


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--preds", default=os.path.join(OUT, "predictions"))
    ap.add_argument("--limit-days", type=int, default=None, help="first N days of 2025 only (a check)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ds = xr.open_dataset(DATA, engine="zarr", chunks=None)
    times = ds["time"].values
    lat, lon = ds["latitude"].values, ds["longitude"].values
    land = ~np.isnan(ds["tp"].isel(time=0).values)
    zis = np.flatnonzero(times.astype("datetime64[Y]") == np.datetime64("2025", "Y"))
    if args.limit_days:
        zis = zis[:24 * args.limit_days]
    utc = pd.DatetimeIndex(times[zis])
    days = (utc - pd.Timedelta(hours=1)).floor("D").values

    st = stations(lat, lon, land)
    y_all = gauge_series(list(st.code), pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h")
                         - pd.Timedelta(hours=UTC_OFFSET_H))
    valid = np.isfinite(y_all).mean(0)
    keep = valid >= MIN_VALID
    st = st[keep].reset_index(drop=True)
    y = gauge_series(list(st.code), utc)
    print(f"{len(keep)} HII stations on the land grid, {keep.sum()} with >= {MIN_VALID:.0%} of 2025 hours valid; "
          f"{len(utc)} hours, {np.isfinite(y).sum():,} valid station-hours", flush=True)
    ci, cj = st.i.values, st.j.values

    series = {}
    for name in PREDS:
        series[name] = np.stack([np.load(os.path.join(args.preds, name, "2025", f"{zi}.npz"))["mm"][:, ci, cj]
                                 for zi in zis])
        print(f"  {name}: {series[name].shape}", flush=True)
    series["era5land"] = np.expm1(ds["tp"].isel(time=zis).values[:, ci, cj])[:, None]
    series["bilinear_log"] = np.clip(np.expm1(ds["tp_coarse"].isel(time=zis).values[:, ci, cj]), 0, None)[:, None]
    series["bilinear_mm"] = np.stack([era5_bilinear_mm(t)[ci, cj] for t in times[zis]])[:, None]
    for p in ("imerg", "gsmap"):
        f = [reference_hour(p, t) for t in times[zis]]
        series[p] = np.stack([np.full(len(ci), np.nan) if a is None else a[ci, cj] for a in f])[:, None]
    print("  references done", flush=True)

    rows, per = [], {"code": st.code, "lat": st.lat, "lon": st.lon, "valid_share": valid[keep]}
    for name in PREDS + REFS:
        r, ps = score(name, series[name], y, days)
        rows.append(r)
        per[f"crps_{name}"] = ps["crps"]
        print("  ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)
    with open(os.path.join(args.out, "gauges_summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: (f"{v:.5f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    pd.DataFrame(per).to_csv(os.path.join(args.out, "gauges_per_station.csv"), index=False, float_format="%.5f")
    np.savez_compressed(os.path.join(args.out, "gauge_series.npz"), codes=st.code.values, utc=utc.values.astype(str),
                        gauges=y, **{k: v.astype(np.float32) for k, v in series.items()})


if __name__ == "__main__":
    main()
