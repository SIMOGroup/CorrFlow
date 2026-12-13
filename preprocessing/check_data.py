"""Checks of a preprocessed store (vietnam_data.zarr, stats.json) against the raw ERA5 and ERA5-Land files. CPU only.

--rules notebook: the store of the earlier preprocessing notebook (release v1.0) (ERA5-Land reset detected by a drop; ERA5 cropped to the domain).
--rules v2: the store of build_dataset.py (reset by the clock at 01 UTC; ERA5 cropped with a margin).

1. Zarr store, every hour: hourly time axis and split sizes, the land/ocean NaN pattern, value ranges, per-cell
   input and target totals (edge cells), normalization statistics recomputed on 2017-2023 (stats.json),
   ERA5 vs ERA5-Land timing (land-mean correlation at lags -3..3 h) and the diurnal cycle.
2. Raw ERA5-Land, every month: the zarr target vs the rule recomputed from the raw file; the hours of
   day at which the accumulation resets; the 01 UTC hours the threshold rule misses (first hour wetter than the
   previous day's total) and the rain they lose against a reset by the clock at 01 UTC.
3. Raw ERA5, every year: the time axis; the coarse grid kept by the crop vs the fine grid (fine cells outside it
   get input 0); the input those cells get from a wider crop; the zarr input vs a recomputation for 48 hours.

    python check_data.py --data <folder with vietnam_data.zarr and stats.json> --rules v2 --out <dir>
"""
import argparse
import json
import os
import time
import traceback
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_dataset as bd                                               # noqa: E402

RAW_INPUT_TP = os.environ.get("CORRFLOW_DATA", "/path/to/data") + "/vietnam/input_tp"
RAW_OUTPUT_DIR = os.environ.get("CORRFLOW_DATA", "/path/to/data") + "/vietnam/output"
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 5.8, 25.0, 102.0, 118.0
YEARS = list(range(2017, 2026))
TRAIN_YEARS = list(range(2017, 2024))
RESET_THRESHOLD_M = 1e-5
G = {}


def clean_ds(ds):
    """As in the earlier preprocessing notebook (release v1.0)."""
    if "valid_time" in ds.dims or "valid_time" in ds.coords:
        ds = ds.rename({"valid_time": "time"})
    for dim in ("expver", "number"):
        if dim in ds.dims:
            ds = ds.isel({dim: 0}, drop=True)
        if dim in ds.coords:
            ds = ds.drop_vars(dim)
    ds.attrs = {}
    for v in ds.variables:
        ds[v].attrs = {}
    return ds


def crop(ds):
    """As in the earlier preprocessing notebook (release v1.0)."""
    return ds.sel(latitude=slice(LAT_MAX, LAT_MIN), longitude=slice(LON_MIN, LON_MAX))


def init(data, rules):
    G["zarr"] = os.path.join(data, "vietnam_data.zarr")
    G["stats"] = os.path.join(data, "stats.json")
    G["rules"] = rules
    z = xr.open_zarr(G["zarr"], consolidated=True, chunks=None)
    G["lat"], G["lon"] = z["latitude"].values, z["longitude"].values
    G["land"] = ~np.isnan(z["tp"].isel(time=0).values)
    G["years"] = z["time"].dt.year.values


def zarr_year(year):
    z = xr.open_zarr(G["zarr"], consolidated=True, chunks=None)
    land = G["land"]
    idx = np.flatnonzero(G["years"] == year)
    assert np.all(np.diff(idx) == 1)
    n = len(idx)
    hourly = {k: np.zeros(n) for k in ("tp_mean", "tc_mean", "tp_max", "tc_max")}
    cnt = dict(tp_nan_land=0, tc_nan_land=0, tp_value_ocean=0, tc_value_ocean=0, tp_negative=0, tc_negative=0,
               nonfinite=0, hours_tp_nan_land=0, hours_tc_nan_land=0)
    cell = {k: np.zeros(land.shape) for k in ("tp_mm", "tc_mm", "tc_zero")}
    mom = {"tp": [0.0, 0.0, 0], "tc": [0.0, 0.0, 0]}
    for s in range(0, n, 720):
        e = min(s + 720, n)
        sl = slice(int(idx[s]), int(idx[e - 1]) + 1)
        tp = z["tp"].isel(time=sl).values
        tc = z["tp_coarse"].isel(time=sl).values
        for name, a in (("tp", tp), ("tc", tc)):
            al, ao = a[:, land], a[:, ~land]
            nan_l = np.isnan(al)
            cnt[f"{name}_nan_land"] += int(nan_l.sum())
            cnt[f"hours_{name}_nan_land"] += int(nan_l.any(axis=1).sum())
            cnt[f"{name}_value_ocean"] += int((~np.isnan(ao)).sum())
            cnt[f"{name}_negative"] += int((al < 0).sum())
            cnt["nonfinite"] += int(np.isinf(al).sum())
            mm = np.expm1(al.astype(np.float64))
            hourly[f"{name}_mean"][s:e] = np.nanmean(mm, axis=1)
            hourly[f"{name}_max"][s:e] = np.nanmax(mm, axis=1)
            full = np.where(land, np.expm1(a.astype(np.float64)), 0.0)
            cell[f"{name}_mm"] += np.nansum(full, axis=0)
            if year in TRAIN_YEARS:
                x = al.astype(np.float64)
                mom[name][0] += float(np.nansum(x))
                mom[name][1] += float(np.nansum(x * x))
                mom[name][2] += int(np.isfinite(x).sum())
        cell["tc_zero"] += ((tc == 0) & land).sum(axis=0)
    return {"part": "zarr", "year": year, "hours": n, "counts": cnt, "hourly": hourly, "cell": cell,
            "moments": mom}


def land_month(ym):
    year, month = ym
    py, pm = (year - 1, 12) if month == 1 else (year, month - 1)
    f0 = os.path.join(RAW_OUTPUT_DIR, f"era5_land_tp_{py}_{pm:02d}.nc")
    f1 = os.path.join(RAW_OUTPUT_DIR, f"era5_land_tp_{year}_{month:02d}.nc")
    with xr.open_dataset(f0) as a, xr.open_dataset(f1) as b:
        ext = crop(xr.concat([clean_ds(a).isel(time=[-1]), clean_ds(b)], dim="time"))
        tp_da = ext["tp"].load()
    land = G["land"]
    out = {"part": "land", "year": year, "month": month,
           "grid_matches_zarr": bool(np.array_equal(tp_da["latitude"].values, G["lat"])
                                     and np.array_equal(tp_da["longitude"].values, G["lon"]))}
    if not out["grid_matches_zarr"]:
        return out
    raw_nan = np.isnan(tp_da.values)
    out["raw_nan_land"] = int(raw_nan[:, land].sum())
    out["raw_value_ocean"] = int((~raw_nan[:, ~land]).sum())

    tp_diff = tp_da.diff(dim="time")
    if G["rules"] == "v2":
        rep = bd.era5_land_tp_to_hourly(tp_da).astype("float32")
    else:
        rep = xr.where(tp_diff < -RESET_THRESHOLD_M, tp_da.isel(time=slice(1, None)), tp_diff)
        rep = np.log1p((rep * 1000.0).clip(min=0.0)).astype("float32")
    times = rep["time"].values
    z = xr.open_zarr(G["zarr"], consolidated=True, chunks=None)
    zt = z["tp"].sel(time=times).values
    dz = np.abs(zt[:, land] - rep.values[:, land])
    out["hours"] = len(times)
    out["zarr_vs_rule_max_abs_log"] = float(np.nanmax(dz))
    out["zarr_vs_rule_cells_differ"] = int((dz > 1e-6).sum())

    d = tp_diff.values[:, land].astype(np.float64)
    r = tp_da.values[1:][:, land].astype(np.float64)
    hours = pd.DatetimeIndex(times).hour.values
    reset = d < -RESET_THRESHOLD_M
    out["resets_by_utc_hour"] = [int(reset[hours == h].sum()) for h in range(24)]
    out["drops_not_at_01_max_mm"] = float(np.nanmax(np.where(reset & (hours[:, None] != 1), -d, 0.0)) * 1000)

    stored = np.clip(np.where(reset, r, d), 0, None) * 1000
    clock = np.where(hours[:, None] == 1, np.clip(r, 0, None), np.clip(d, 0, None)) * 1000
    at01 = hours == 1
    err = (clock - stored)[at01]
    out["cells_01"] = int(np.isfinite(err).sum())
    out["wet_01"] = int((clock[at01] >= 0.01).sum())
    out["missed_01"] = int((~reset[at01] & (np.clip(r[at01], 0, None) * 1000 >= 0.01)).sum())
    out["err_01_gt_0p01mm"] = int((err > 0.01).sum())
    out["err_01_gt_0p1mm"] = int((err > 0.1).sum())
    out["err_01_gt_1mm"] = int((err > 1.0).sum())
    out["err_01_sum_mm"] = float(np.nansum(err))
    out["err_01_max_mm"] = float(np.nanmax(err)) if err.size else 0.0
    out["rain_01_clock_sum_mm"] = float(np.nansum(clock[at01]))
    out["rain_all_stored_sum_mm"] = float(np.nansum(stored))
    out["clock_vs_stored_other_hours_max_mm"] = float(np.nanmax(np.abs(clock - stored)[~at01]))
    return out


def era5_year(year):
    ds = clean_ds(xr.open_dataset(os.path.join(RAW_INPUT_TP, f"era5_sl_tp_{year}.nc")))
    out = {"part": "era5", "year": year}
    t = pd.DatetimeIndex(ds["time"].values)
    out["time_first"], out["time_last"], out["hours"] = str(t[0]), str(t[-1]), len(t)
    out["time_hourly"] = bool(np.all(np.diff(t.values) == np.timedelta64(1, "h")))
    lat, lon = G["lat"], G["lon"]
    land = G["land"]
    c = bd.crop_input(ds) if G["rules"] == "v2" else crop(ds)
    clat, clon = c["latitude"].values, c["longitude"].values
    out["coarse_lat_range"] = [float(clat.min()), float(clat.max())]
    out["coarse_lon_range"] = [float(clon.min()), float(clon.max())]
    lat_asc = np.sort(clat)
    out_lat = (lat < lat_asc[0]) | (lat > lat_asc[-1])
    out_lon = (lon < clon[0]) | (lon > clon[-1])
    outside = (out_lat[:, None] | out_lon[None, :])
    out["fine_rows_outside"] = [float(x) for x in lat[out_lat]]
    out["fine_cols_outside"] = [float(x) for x in lon[out_lon]]
    out["land_cells_outside"] = int((outside & land).sum())
    out["nan_in_crop"] = int(np.isnan(c["tp"].values).sum())

    w = ds.sel(latitude=slice(LAT_MAX + 0.5, LAT_MIN - 0.5), longitude=slice(LON_MIN - 0.5, LON_MAX + 0.5))
    wv = np.log1p(np.clip(w["tp"].values.astype(np.float64) * 1000.0, 0, None))
    wlat = w["latitude"].values
    if wlat[0] > wlat[-1]:
        wv, wlat = wv[:, ::-1], wlat[::-1]
    cells = np.argwhere(outside & land)
    wide_sum = np.zeros(land.shape)
    if len(cells):
        pts = np.stack([lat[cells[:, 0]], lon[cells[:, 1]]], axis=1)
        f = RegularGridInterpolator((wlat, w["longitude"].values), np.moveaxis(wv, 0, -1), method="linear")
        mm = np.clip(np.expm1(f(pts)), 0, None)
        wide_sum[cells[:, 0], cells[:, 1]] = mm.sum(axis=1)
    out["wide_sum"] = wide_sum

    z = xr.open_zarr(G["zarr"], consolidated=True, chunks=None)
    zsel = np.linspace(0, len(t) - 1, 48).astype(int)
    v = np.log1p(np.clip(c["tp"].values[zsel].astype(np.float32) * 1000.0, 0, None)).astype("float32")
    if clat[0] > clat[-1]:
        v = v[:, ::-1]
    fine_lat_asc = lat[::-1] if lat[0] > lat[-1] else lat
    pts = np.array(np.meshgrid(fine_lat_asc, lon, indexing="ij")).reshape(2, -1).T
    worst = 0.0
    for k, ti in enumerate(zsel):
        f = RegularGridInterpolator((lat_asc, clon), np.nan_to_num(v[k], nan=0.0), method="linear",
                                    bounds_error=False, fill_value=0.0)
        o = f(pts).reshape(len(fine_lat_asc), len(lon))
        if lat[0] > lat[-1]:
            o = o[::-1]
        o = np.clip(o, 0.0, None).astype(np.float32)
        zt = z["tp_coarse"].sel(time=t[ti]).values
        worst = max(worst, float(np.nanmax(np.abs(zt[land] - o[land]))))
    out["zarr_vs_recomputed_48h_max_abs_log"] = worst
    return out


def run(task):
    kind, arg = task
    t0 = time.time()
    print(f"{kind} {arg} start", flush=True)
    try:
        res = {"zarr": zarr_year, "land": land_month, "era5": era5_year}[kind](arg)
    except Exception:
        print(f"{kind} {arg} FAILED\n{traceback.format_exc()}", flush=True)
        return {"part": "error", "task": f"{kind} {arg}", "error": traceback.format_exc()}
    res["seconds"] = round(time.time() - t0, 1)
    print(f"{kind} {arg} done in {res['seconds']} s", flush=True)
    return res


def lag_corr(a, b, lags=range(-3, 4)):
    out = {}
    for k in lags:
        x, y = (a[:len(a) - k], b[k:]) if k >= 0 else (a[-k:], b[:len(b) + k])
        out[str(k)] = float(np.corrcoef(x, y)[0, 1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--rules", choices=["notebook", "v2"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    init(args.data, args.rules)
    z = xr.open_zarr(G["zarr"], consolidated=True, chunks=None)
    times = pd.DatetimeIndex(z["time"].values)
    land = G["land"]
    rep = {"data": args.data, "rules": args.rules, "zarr": {"shape": list(land.shape), "land_cells": int(land.sum()), "hours": len(times),
                    "time_first": str(times[0]), "time_last": str(times[-1]),
                    "hourly_no_gaps": bool(np.all(np.diff(times.values) == np.timedelta64(1, "h"))),
                    "duplicates": int(times.duplicated().sum()),
                    "split_hours": {"train 2017-2023": int(np.isin(times.year, TRAIN_YEARS).sum()),
                                    "val 2024": int((times.year == 2024).sum()),
                                    "test 2025": int((times.year == 2025).sum())},
                    "lat": [float(G["lat"][0]), float(G["lat"][-1]), len(G["lat"])],
                    "lon": [float(G["lon"][0]), float(G["lon"][-1]), len(G["lon"])]}}

    tasks = ([("era5", y) for y in YEARS] + [("zarr", y) for y in YEARS]
             + [("land", (y, m)) for y in YEARS for m in range(1, 13)])
    with mp.get_context("spawn").Pool(args.workers, initializer=init, initargs=(args.data, args.rules)) as pool:
        results = list(pool.imap_unordered(run, tasks, chunksize=1))

    zr = sorted([r for r in results if r["part"] == "zarr"], key=lambda r: r["year"])
    cnt = {k: sum(r["counts"][k] for r in zr) for k in zr[0]["counts"]}
    rep["zarr"]["counts"] = cnt
    hourly = {k: np.concatenate([r["hourly"][k] for r in zr]) for k in zr[0]["hourly"]}
    np.savez_compressed(os.path.join(args.out, "hourly_land_series.npz"), time=times.values.astype("int64"),
                        **hourly)
    rep["zarr"]["max_mm_by_year"] = {str(r["year"]): [round(float(r["hourly"]["tp_max"].max()), 2),
                                                      round(float(r["hourly"]["tc_max"].max()), 2)] for r in zr}
    top = np.argsort(hourly["tp_max"])[::-1][:10]
    rep["zarr"]["top10_target_hours"] = [[str(times[i]), round(float(hourly["tp_max"][i]), 2),
                                          round(float(hourly["tc_max"][i]), 2)] for i in top]
    rep["zarr"]["hours_target_max_gt_150mm"] = int((hourly["tp_max"] > 150).sum())
    rep["zarr"]["hours_input_all_zero_target_max_gt_1mm"] = int(((hourly["tc_max"] == 0)
                                                                 & (hourly["tp_max"] > 1)).sum())
    st = json.load(open(G["stats"]))
    for name, grp, var in (("tc", "input", "tp_coarse"), ("tp", "output", "tp")):
        s, ss, n = (sum(r["moments"][name][i] for r in zr) for i in range(3))
        mean = s / n
        std = (ss / n - mean * mean) ** 0.5
        rep["zarr"][f"stats_{var}"] = {"recomputed_mean": mean, "recomputed_std": std, "n": n,
                                       "stats_json_mean": st[grp][var]["mean"], "stats_json_std": st[grp][var]["std"]}
    rep["zarr"]["lag_corr_land_mean_mm (k: target[t] vs input[t+k])"] = lag_corr(hourly["tp_mean"],
                                                                                    hourly["tc_mean"])
    rep["zarr"]["diurnal_mean_mm_by_utc_hour"] = {
        "target": [round(float(hourly["tp_mean"][times.hour == h].mean()), 5) for h in range(24)],
        "input": [round(float(hourly["tc_mean"][times.hour == h].mean()), 5) for h in range(24)]}
    cell = {k: sum(r["cell"][k] for r in zr) for k in zr[0]["cell"]}

    er = sorted([r for r in results if r["part"] == "era5"], key=lambda r: r["year"])
    wide = sum(r.pop("wide_sum") for r in er)
    outside = np.zeros(land.shape, bool)
    lat, lon = G["lat"], G["lon"]
    outside |= np.isin(lat, er[0]["fine_rows_outside"])[:, None]
    outside |= np.isin(lon, er[0]["fine_cols_outside"])[None, :]
    ol = outside & land
    n_hours = len(times)
    rep["edge"] = {"land_cells_outside_coarse_grid": int(ol.sum()),
                   "rows_outside": er[0]["fine_rows_outside"], "cols_outside": er[0]["fine_cols_outside"],
                   "coarse_lat_range": er[0]["coarse_lat_range"], "coarse_lon_range": er[0]["coarse_lon_range"],
                   "share_of_land_cells": float(ol.sum() / land.sum())}
    if ol.any():
        rep["edge"].update({
            "stored_input_mean_mm_per_hour": float(cell["tc_mm"][ol].sum() / ol.sum() / n_hours),
            "stored_input_zero_share": float(cell["tc_zero"][ol].sum() / ol.sum() / n_hours),
            "wider_crop_input_mean_mm_per_hour": float(wide[ol].sum() / ol.sum() / n_hours),
            "target_mean_mm_per_hour": float(cell["tp_mm"][ol].sum() / ol.sum() / n_hours),
            "inside_land_input_mean_mm_per_hour": float(cell["tc_mm"][land & ~outside].sum()
                                                        / (land & ~outside).sum() / n_hours),
            "inside_land_target_mean_mm_per_hour": float(cell["tp_mm"][land & ~outside].sum()
                                                         / (land & ~outside).sum() / n_hours),
            "cells": [[float(lat[i]), float(lon[j])] for i, j in np.argwhere(ol)]})
    rep["era5"] = er

    lr = sorted([r for r in results if r["part"] == "land"], key=lambda r: (r["year"], r["month"]))
    keys = ["raw_nan_land", "raw_value_ocean", "zarr_vs_rule_cells_differ", "cells_01", "wet_01", "missed_01",
            "err_01_gt_0p01mm", "err_01_gt_0p1mm", "err_01_gt_1mm", "err_01_sum_mm", "rain_01_clock_sum_mm",
            "rain_all_stored_sum_mm"]
    tot = {k: sum(r.get(k, 0) for r in lr) for k in keys}
    tot["months"] = len(lr)
    tot["grid_mismatch_months"] = [f"{r['year']}-{r['month']:02d}" for r in lr if not r["grid_matches_zarr"]]
    tot["resets_by_utc_hour"] = [sum(r.get("resets_by_utc_hour", [0] * 24)[h] for r in lr) for h in range(24)]
    tot["zarr_vs_rule_max_abs_log"] = max(r.get("zarr_vs_rule_max_abs_log", 0) for r in lr)
    tot["drops_not_at_01_max_mm"] = max(r.get("drops_not_at_01_max_mm", 0) for r in lr)
    tot["err_01_max_mm"] = max(r.get("err_01_max_mm", 0) for r in lr)
    tot["clock_vs_stored_other_hours_max_mm"] = max(r.get("clock_vs_stored_other_hours_max_mm", 0) for r in lr)
    tot["err_01_share_of_01_rain"] = tot["err_01_sum_mm"] / max(tot["rain_01_clock_sum_mm"], 1e-9)
    tot["err_01_share_of_all_rain"] = tot["err_01_sum_mm"] / max(tot["rain_all_stored_sum_mm"], 1e-9)
    tot["err_01_sum_mm_by_year"] = {str(y): round(sum(r.get("err_01_sum_mm", 0) for r in lr if r["year"] == y), 1)
                                    for y in YEARS}
    rep["era5_land"] = tot
    rep["errors"] = [r for r in results if r["part"] == "error"]
    rep["era5_land_months"] = lr

    def default(o):
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o))
    json.dump(rep, open(os.path.join(args.out, "summary.json"), "w"), indent=1, default=default)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("era5", "era5_land_months")}, indent=1,
                     default=default))


if __name__ == "__main__":
    main()
