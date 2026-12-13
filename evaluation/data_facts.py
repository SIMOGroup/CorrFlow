"""The numbers of the paper's data section, recomputed from the dataset, and the 2025 evaluation hours.

Every value is computed on the land cells of the target grid (the cells where ERA5-Land has data), in mm/hr.

Writes to --out:
  annual_stats.csv     per year: hours, mean, pooled p99 and p99.9, wet fraction (> 0.1 mm/hr), the largest cell
                       value with its time and place, and the largest native 0.25 degree ERA5 value over land at that
                       hour (land: the ERA5-Land mask, nearest cell)
  annual_stats_notebook.csv   the same table from the notebook's functions (preprocessing/viz_utils.py), as a check
  facts.json           tau99, the share of land values at most 0.1 mm/hr, the record hour of 30 May 2024, the subsets
  sets/broad.json      the broad sample: month-stratified hours of each year group (seed 1234), as UTC times
  sets/heavy_2025.json the heavy-rain hours of 2025: spatial p99 of the target above tau99, as UTC times
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from paths import DATA, RAW_ERA5                                                # noqa: E402

TRAIN_YEARS = list(range(2017, 2024))
WET_MM = 0.1


def land_values(tp_log, land):
    """(hours, land cells) precipitation in mm/hr from the stored log1p values."""
    return np.expm1(tp_log[:, land].astype(np.float64))


def coarse_max_at(time, land_da, box):
    """Largest native ERA5 value (mm/hr) over land at one hour; land from the ERA5-Land mask, nearest cell."""
    year = pd.Timestamp(time).year
    ds = xr.open_dataset(RAW_ERA5.format(year=year))
    if "valid_time" in ds.dims:
        ds = ds.rename({"valid_time": "time"})
    lat_min, lat_max, lon_min, lon_max = box
    tp = (ds["tp"].sel(time=time) * 1000.0).clip(min=0.0)
    tp = tp.sel(latitude=slice(lat_max, lat_min), longitude=slice(lon_min, lon_max))
    land_c = land_da.interp(latitude=tp.latitude, longitude=tp.longitude, method="nearest")
    value = float(tp.where(land_c > 0).max())
    ds.close()
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--broad", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "hours", "sample_idxs.json"),
                    help="indices of the broad sample (time positions of the dataset)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "sets"), exist_ok=True)

    ds = xr.open_dataset(args.data, engine="zarr", chunks=None)
    times = pd.to_datetime(ds["time"].values)
    years = times.year.values
    land = ~np.isnan(ds["tp"].isel(time=0).values)
    lat, lon = ds["latitude"].values, ds["longitude"].values
    land_da = xr.DataArray(land.astype(np.float32), coords={"latitude": lat, "longitude": lon},
                           dims=("latitude", "longitude"))
    box = (5.8, 25.0, 102.0, 118.0)
    print(f"{args.data}: {len(times):,} hours, {land.sum():,} land cells of {land.size:,}", flush=True)

    rows, train_vals, dry_count, total_count, year_max = [], [], 0, 0, {}
    for year in np.unique(years):
        idx = np.flatnonzero(years == year)
        x = land_values(ds["tp"].isel(time=slice(idx[0], idx[-1] + 1)).values, land)
        k = int(np.argmax(x))
        t, c = divmod(k, x.shape[1])
        li, lj = np.argwhere(land)[c]
        t_max = times[idx[0] + t]
        rows.append({
            "year": int(year), "hours": len(idx), "mean": x.mean(), "p99": np.quantile(x, 0.99),
            "p999": np.quantile(x, 0.999), "wet_fraction": (x > WET_MM).mean(),
            "wet_fraction_all_cells": (x > WET_MM).sum() / (len(idx) * land.size),
            "max": x.max(), "max_time": str(t_max)[:16], "max_lat": float(lat[li]), "max_lon": float(lon[lj]),
            "coarse_max": coarse_max_at(t_max, land_da, box),
        })
        rows[-1]["ratio"] = rows[-1]["max"] / rows[-1]["coarse_max"]
        year_max[int(year)] = x.max()
        dry_count += int((x <= WET_MM).sum())
        total_count += x.size
        if year in TRAIN_YEARS:
            train_vals.append(x.astype(np.float32))
        print(f"  {year}: mean {x.mean():.4f}  p99 {rows[-1]['p99']:.3f}  max {x.max():.2f} at {t_max}", flush=True)
        del x
    annual = pd.DataFrame(rows)
    annual.to_csv(os.path.join(args.out, "annual_stats.csv"), index=False, float_format="%.6g")

    train = np.concatenate([v.ravel() for v in train_vals])
    del train_vals
    tau99 = float(np.quantile(train.astype(np.float64), 0.99))
    train_dry = float((train <= WET_MM).mean())
    del train

    i2025 = np.flatnonzero(years == 2025)
    x25 = land_values(ds["tp"].isel(time=slice(i2025[0], i2025[-1] + 1)).values, land)
    spatial_p99 = np.quantile(x25, 0.99, axis=1)
    heavy = i2025[spatial_p99 > tau99]
    del x25

    broad = json.load(open(args.broad))
    broad_times = {k: [str(times[i])[:19] for i in v] for k, v in broad["sample_idxs"].items()}
    excl = (times >= "2024-07-01") & (times < "2024-11-18")
    val_in_excluded = int(sum(excl[i] for i in broad["sample_idxs"]["val"]))

    rec_t = pd.Timestamp("2024-05-30T15:00")
    rec = land_values(ds["tp"].sel(time=[rec_t]).values, land).max()

    facts = {
        "data": args.data,
        "land_cells": int(land.sum()), "grid": list(land.shape), "hours": len(times),
        "tau99_train_mm": tau99,
        "share_land_values_at_most_0.1mm": {"all_years": dry_count / total_count, "train_years": train_dry},
        "smallest_annual_max_mm": float(min(year_max.values())),
        "record_2024_05_30_15utc_mm": float(rec),
        "heavy_2025": {"hours": len(heavy), "of": len(i2025), "share": len(heavy) / len(i2025)},
        "broad": {k: len(v) for k, v in broad["sample_idxs"].items()},
        "broad_val_hours_in_excluded_period": val_in_excluded,
        "broad_source": args.broad, "broad_seed": broad["seed"],
    }
    json.dump(facts, open(os.path.join(args.out, "facts.json"), "w"), indent=2)
    json.dump({"rule": "month-stratified random sample, seed 1234 (the original definition, data/hours/sample_idxs.json)", "source": args.broad,
               "times_utc": broad_times}, open(os.path.join(args.out, "sets", "broad.json"), "w"), indent=1)
    json.dump({"rule": f"2025 hours whose spatial p99 over land exceeds tau99 = {tau99:.4f} mm/hr "
                       "(p99 of all land values 2017-2023)", "tau99_mm": tau99,
               "times_utc": [str(times[i])[:19] for i in heavy]},
              open(os.path.join(args.out, "sets", "heavy_2025.json"), "w"), indent=1)
    print(json.dumps(facts, indent=2), flush=True)

    sys.path.insert(0, os.path.join(HERE, "..", "preprocessing"))
    import viz_utils
    print(f"notebook functions on {viz_utils.PROCESSED_OUTPUT}", flush=True)
    nb = viz_utils.compute_annual_stats()
    ext = viz_utils.find_extreme_events()
    nb.to_csv(os.path.join(args.out, "annual_stats_notebook.csv"), index=False)
    ext.to_csv(os.path.join(args.out, "extreme_events_notebook.csv"), index=False)
    print(nb.to_string(index=False))
    print(ext.to_string(index=False))


if __name__ == "__main__":
    main()
