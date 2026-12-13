"""Last checks before a dataset is frozen, on two stores side by side (the first store and v2). CPU only.

1. Raw files: units of tp and the ERA5 production (expver: 0001 final ERA5, 0005 preliminary ERA5T) of every
   ERA5 year and ERA5-Land month.
2. Daily water balance: for every land cell and day, the sum of the 24 stored hourly amounts (01 UTC to 00 UTC
   of the next day) against ERA5-Land's own accumulation at 00 UTC of the next day (the day's total).
3. Evaluation sets: the threshold Q99 (99th percentile of hourly land values, 2017-2023, mm/hr) and the hours whose
   spatial 99th percentile exceeds it, per split, computed as in evaluation/cache_extremes.py; the first store must
   reproduce extreme_meta.json.

    python check_final.py --stores <first store folder> <v2 folder> --out <json>
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_dataset as bd                                               # noqa: E402

YEARS = list(range(2017, 2026))
SPLITS = {"train": list(range(2017, 2024)), "val": [2024], "test": [2025]}
EXTREME_META = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "hours", "extreme_meta.json")


def raw_meta(path):
    with xr.open_dataset(path) as ds:
        ev = None
        if "expver" in ds.coords or "expver" in ds.variables:
            ev = sorted(set(str(x) for x in np.unique(ds["expver"].values)))
        return {"file": os.path.basename(path), "tp_units": ds["tp"].attrs.get("units"),
                "expver": ev, "hours": int(ds.sizes.get("valid_time", ds.sizes.get("time", 0)))}


def era5_meta(year):
    return {"part": "era5_meta", **raw_meta(os.path.join(bd.RAW_INPUT_TP, f"era5_sl_tp_{year}.nc"))}


def balance_month(args):
    """Daily water balance of one month for every store; the last day needs the next month's first hour."""
    stores, year, month = args
    f = os.path.join(bd.RAW_OUTPUT_DIR, f"era5_land_tp_{year}_{month:02d}.nc")
    ny, nm = (year + 1, 1) if month == 12 else (year, month + 1)
    fn = os.path.join(bd.RAW_OUTPUT_DIR, f"era5_land_tp_{ny}_{nm:02d}.nc")
    out = {"part": "balance", "year": year, "month": month, "meta": raw_meta(f)}
    with xr.open_dataset(f) as ds:
        raw = bd.crop_target(bd.clean_ds(ds))["tp"].load()
    if os.path.exists(fn):
        with xr.open_dataset(fn) as ds:
            raw = xr.concat([raw, bd.crop_target(bd.clean_ds(ds))["tp"].isel(time=[0]).load()], dim="time")
    t = pd.DatetimeIndex(raw["time"].values)
    ends = [i for i in range(len(t)) if t[i].hour == 0 and i >= 24 and t[i - 23].hour == 1]
    land = ~np.isnan(raw.isel(time=0).values)
    total = raw.values[ends][:, land].astype(np.float64) * 1000.0
    for name, store in stores.items():
        z = xr.open_zarr(os.path.join(store, "vietnam_data.zarr"), consolidated=True, chunks=None)
        zt = pd.DatetimeIndex(z["time"].values)
        pos = zt.get_indexer(t)
        ok = [e for e in range(len(ends)) if pos[ends[e] - 23] >= 0 and pos[ends[e]] >= 0]
        sums = np.zeros((len(ok), int(land.sum())))
        for k, e in enumerate(ok):
            i0, i1 = pos[ends[e] - 23], pos[ends[e]]
            assert i1 - i0 == 23
            v = z["tp"].isel(time=slice(int(i0), int(i1) + 1)).values[:, land].astype(np.float64)
            sums[k] = np.expm1(v).sum(axis=0)
        d = sums - total[ok]
        out[name] = {"days": len(ok), "cell_days": int(d.size), "max_abs_mm": float(np.abs(d).max()),
                     "gt_0p01mm": int((np.abs(d) > 0.01).sum()), "gt_0p1mm": int((np.abs(d) > 0.1).sum()),
                     "gt_1mm": int((np.abs(d) > 1.0).sum()), "sum_diff_mm": float(d.sum()),
                     "sum_total_mm": float(total[ok].sum())}
    return out


def run(task):
    kind, arg = task
    try:
        return {"era5_meta": era5_meta, "balance": balance_month}[kind](arg)
    except Exception as exc:
        return {"part": "error", "task": f"{kind} {arg}", "error": repr(exc)}


def eval_sets(store):
    """Q99 and the heavy-rain hours per split, as evaluation/cache_extremes.py."""
    ds = xr.open_dataset(os.path.join(store, "vietnam_data.zarr"), engine="zarr", chunks=None)
    yrs = ds["time"].dt.year.values
    tr = np.where(np.isin(yrs, SPLITS["train"]))[0]
    tp_tr = np.expm1(ds["tp"].isel(time=tr).values)
    flat = tp_tr[~np.isnan(tp_tr)]
    del tp_tr
    q90, q99 = float(np.nanquantile(flat, 0.90)), float(np.nanquantile(flat, 0.99))
    del flat
    out = {"Q90_MM": q90, "Q99_MM": q99, "extreme_idxs": {}}
    for split, years in SPLITS.items():
        idx = np.where(np.isin(yrs, years))[0]
        sel = []
        for s in range(0, len(idx), 2000):
            part = idx[s:s + 2000]
            spat = np.nanquantile(np.expm1(ds["tp"].isel(time=part).values), 0.99, axis=(1, 2))
            sel.extend(part[spat > q99].tolist())
        out["extreme_idxs"][split] = sel
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stores", nargs=2, required=True, help="first store folder, v2 folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    stores = {"first": args.stores[0], "v2": args.stores[1]}
    tasks = [("era5_meta", y) for y in YEARS] + [("balance", (stores, y, m)) for y in YEARS for m in range(1, 13)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        res = list(pool.imap_unordered(run, tasks, chunksize=1))
    print(f"raw and balance done ({time.time() - t0:.0f} s)", flush=True)
    rep = {"stores": stores, "errors": [r for r in res if r["part"] == "error"]}
    em = sorted([r for r in res if r["part"] == "era5_meta"], key=lambda r: r["file"])
    bal = sorted([r for r in res if r["part"] == "balance"], key=lambda r: (r["year"], r["month"]))
    rep["raw_era5"] = {"tp_units": sorted(set(str(r["tp_units"]) for r in em)),
                       "expver": {r["file"]: r["expver"] for r in em}}
    rep["raw_era5_land"] = {"tp_units": sorted(set(str(r["meta"]["tp_units"]) for r in bal)),
                            "expver": {r["meta"]["file"]: r["meta"]["expver"] for r in bal}}
    for name in stores:
        b = [r[name] for r in bal]
        rep[f"balance_{name}"] = {"months": len(b), "days": sum(x["days"] for x in b),
                                  "cell_days": sum(x["cell_days"] for x in b),
                                  "max_abs_mm": max(x["max_abs_mm"] for x in b),
                                  "gt_0p01mm": sum(x["gt_0p01mm"] for x in b),
                                  "gt_0p1mm": sum(x["gt_0p1mm"] for x in b),
                                  "gt_1mm": sum(x["gt_1mm"] for x in b),
                                  "sum_diff_mm": sum(x["sum_diff_mm"] for x in b),
                                  "sum_total_mm": sum(x["sum_total_mm"] for x in b)}
        print(name, rep[f"balance_{name}"], flush=True)
    meta = json.load(open(EXTREME_META))
    sets = {}
    for name, store in stores.items():
        sets[name] = eval_sets(store)
        print(f"{name}: Q99 {sets[name]['Q99_MM']:.7f}, heavy hours "
              f"{ {k: len(v) for k, v in sets[name]['extreme_idxs'].items()} } ({time.time() - t0:.0f} s)", flush=True)
    rep["eval_sets"] = {
        "saved": {"Q90_MM": meta["Q90_MM"], "Q99_MM": meta["Q99_MM"],
                  "heavy_hours": {k: len(v) for k, v in meta["extreme_idxs"].items()}},
        **{name: {"Q90_MM": s["Q90_MM"], "Q99_MM": s["Q99_MM"],
                  "heavy_hours": {k: len(v) for k, v in s["extreme_idxs"].items()},
                  "same_hours_as_saved": {k: s["extreme_idxs"][k] == sorted(meta["extreme_idxs"][k])
                                          for k in SPLITS},
                  "added_vs_saved": {k: sorted(set(s["extreme_idxs"][k]) - set(meta["extreme_idxs"][k]))
                                     for k in SPLITS},
                  "removed_vs_saved": {k: sorted(set(meta["extreme_idxs"][k]) - set(s["extreme_idxs"][k]))
                                       for k in SPLITS}}
           for name, s in sets.items()}}
    rep["seconds"] = round(time.time() - t0)
    json.dump(rep, open(args.out, "w"), indent=1)
    short = {k: v for k, v in rep.items() if k not in ("raw_era5_land",)}
    print(json.dumps(short, indent=1)[:6000], flush=True)


if __name__ == "__main__":
    main()
