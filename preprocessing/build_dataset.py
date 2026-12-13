"""Builds the dataset (ERA5 tp input, ERA5-Land tp target) from the raw files of download.py. CPU only.

The steps of the earlier preprocessing notebook (release v1.0) with two corrections (3 Dec 2026, found by check_data.py):
  1. ERA5-Land hourly amounts by the clock: the accumulation restarts at 00 UTC, so the 01 UTC value is the first
     hour's amount and every other hour is the difference from the previous hour (00 UTC: the previous day's last
     hour). The notebook detected the restart by a drop below -1e-5 m and missed it when the first hour was wetter
     than the previous day's total.
  2. ERA5 is cropped with a margin of one coarse cell before the bilinear interpolation, so every fine cell lies
     inside the coarse grid. The notebook's crop (6.0-25.0 N) left the rows at 5.9 and 6.0 N outside, with input 0.
Unchanged: log1p(mm) on each native grid, bilinear interpolation of the ERA5 log1p field (scipy
RegularGridInterpolator), the ERA5-Land grid and land mask, one zarr store, z-score statistics over 2017-2023 land
cells. With --old, every year is then compared with a previous store: which cells differ and where.

    python build_dataset.py --out $CORRFLOW_DATA/vietnam_tp_v2 [--old $CORRFLOW_DATA/vietnam_train_tp_only]
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator

RAW_INPUT_TP = os.environ.get("CORRFLOW_DATA", "/path/to/data") + "/vietnam/input_tp"
RAW_OUTPUT_DIR = os.environ.get("CORRFLOW_DATA", "/path/to/data") + "/vietnam/output"
LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 5.8, 25.0, 102.0, 118.0
INPUT_MARGIN = 0.25
YEARS = list(range(2017, 2026))
TRAIN_YEARS = list(range(2017, 2024))


def clean_ds(ds):
    """Rename valid_time to time, drop expver/number, clear attributes (as the earlier preprocessing notebook (release v1.0))."""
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


def crop_target(ds):
    """The ERA5-Land domain, which defines the fine grid (as the earlier preprocessing notebook (release v1.0))."""
    return ds.sel(latitude=slice(LAT_MAX, LAT_MIN), longitude=slice(LON_MIN, LON_MAX))


def crop_input(ds):
    """ERA5 over the domain plus one coarse cell on every side, so the fine grid lies inside it."""
    return ds.sel(latitude=slice(LAT_MAX + INPUT_MARGIN, LAT_MIN - INPUT_MARGIN),
                  longitude=slice(LON_MIN - INPUT_MARGIN, LON_MAX + INPUT_MARGIN))


def era5_land_tp_to_hourly(tp_da):
    """Accumulated ERA5-Land tp (m) to hourly log1p(mm). tp_da[0] is the last hour of the previous month; the
    result starts at tp_da.time[1]. 01 UTC: the value itself; other hours: the difference from the previous hour."""
    tp_diff = tp_da.diff(dim="time")
    first_hour = tp_diff["time"].dt.hour == 1
    tp_hourly = xr.where(first_hour, tp_da.isel(time=slice(1, None)), tp_diff)
    tp_hourly = (tp_hourly * 1000.0).clip(min=0.0)
    return np.log1p(tp_hourly).transpose("time", "latitude", "longitude")


def era5_tp_to_log1p_mm(tp_da):
    """ERA5 hourly tp (m, already hourly) to log1p(mm) (as the earlier preprocessing notebook (release v1.0))."""
    return np.log1p((tp_da * 1000.0).clip(min=0.0)).astype("float32")


def bilinear_to_fine(da_coarse, fine_lat, fine_lon, land):
    """Bilinear interpolation of each hour to the fine grid (as the earlier preprocessing notebook (release v1.0)), ocean set to NaN. Every fine
    cell must lie inside the coarse grid."""
    c_lat, c_lon = da_coarse["latitude"].values, da_coarse["longitude"].values
    flip = c_lat[0] > c_lat[-1]
    lat_asc = c_lat[::-1] if flip else c_lat
    fine_desc = fine_lat[0] > fine_lat[-1]
    fine_lat_asc = fine_lat[::-1] if fine_desc else fine_lat
    if not (lat_asc[0] <= fine_lat_asc[0] and fine_lat_asc[-1] <= lat_asc[-1]
            and c_lon[0] <= fine_lon[0] and fine_lon[-1] <= c_lon[-1]):
        raise ValueError("the fine grid is not inside the coarse grid")
    pts = np.array(np.meshgrid(fine_lat_asc, fine_lon, indexing="ij")).reshape(2, -1).T
    values = da_coarse.values
    out = np.empty((values.shape[0], len(fine_lat), len(fine_lon)), dtype=np.float32)
    for t in range(values.shape[0]):
        vals = values[t][::-1] if flip else values[t]
        interp = RegularGridInterpolator((lat_asc, c_lon), np.nan_to_num(vals, nan=0.0), method="linear",
                                         bounds_error=True)
        o = interp(pts).reshape(len(fine_lat_asc), len(fine_lon))
        if fine_desc:
            o = o[::-1]
        out[t] = np.where(land, np.clip(o, 0.0, None), np.nan).astype(np.float32)
    return xr.DataArray(out, dims=["time", "latitude", "longitude"],
                        coords={"time": da_coarse["time"].values, "latitude": fine_lat, "longitude": fine_lon})


def target_path(out, year):
    return os.path.join(out, "processed", "output", f"era5_land_tp_vietnam_{year}.nc")


def input_path(out, year):
    return os.path.join(out, "processed", "input", f"era5_input_tp_{year}.nc")


def build_target(args):
    out, year = args
    monthly = []
    for month in range(1, 13):
        py, pm = (year - 1, 12) if month == 1 else (year, month - 1)
        with xr.open_dataset(os.path.join(RAW_OUTPUT_DIR, f"era5_land_tp_{py}_{pm:02d}.nc")) as a, \
             xr.open_dataset(os.path.join(RAW_OUTPUT_DIR, f"era5_land_tp_{year}_{month:02d}.nc")) as b:
            ext = crop_target(xr.concat([clean_ds(a).isel(time=[-1]), clean_ds(b)], dim="time"))
            monthly.append(era5_land_tp_to_hourly(ext["tp"]).load())
    tp = xr.concat(monthly, dim="time")
    assert str(tp["time"].values[0])[:10] == f"{year}-01-01", tp["time"].values[0]
    assert tp.sizes["time"] == (8784 if year % 4 == 0 else 8760), tp.sizes["time"]
    xr.Dataset({"tp": tp}).astype("float32").to_netcdf(target_path(out, year))
    return year, int(tp.sizes["time"]), float(np.expm1(tp.max()))


def build_input(args):
    out, year, fine_lat, fine_lon, land = args
    with xr.open_dataset(os.path.join(RAW_INPUT_TP, f"era5_sl_tp_{year}.nc")) as ds:
        tp_log = era5_tp_to_log1p_mm(crop_input(clean_ds(ds))["tp"]).load()
    da = bilinear_to_fine(tp_log, fine_lat, fine_lon, land)
    enc = {"tp_coarse": {"zlib": True, "complevel": 1, "dtype": "float32",
                         "chunksizes": (24, len(fine_lat), len(fine_lon))}}
    xr.Dataset({"tp_coarse": da}).to_netcdf(input_path(out, year), encoding=enc)
    return year, int(da.sizes["time"])


def compare_year(args):
    """Cells that differ from the previous store, for one year."""
    old_zarr, new_zarr, year, edge_rows = args
    zo = xr.open_zarr(old_zarr, consolidated=True, chunks=None)
    zn = xr.open_zarr(new_zarr, consolidated=True, chunks=None)
    assert np.array_equal(zo["latitude"].values, zn["latitude"].values)
    assert np.array_equal(zo["longitude"].values, zn["longitude"].values)
    idx = np.flatnonzero(zo["time"].dt.year.values == year)
    assert np.array_equal(zo["time"].values[idx], zn["time"].values[idx])
    land = ~np.isnan(zo["tp"].isel(time=0).values)
    edge = np.zeros(land.shape, bool)
    edge[edge_rows, :] = True
    r = dict(year=year, tp_cells_changed=0, tp_changed_not_01utc=0, tp_lower_than_before=0, tp_max_increase_mm=0.0,
             tp_added_mm=0.0, tc_changed_edge=0, tc_changed_elsewhere=0, nan_pattern_changed=0)
    hours = zo["time"].dt.hour.values
    for s in range(0, len(idx), 720):
        sl = slice(int(idx[s]), int(idx[min(s + 720, len(idx)) - 1]) + 1)
        h = hours[sl]
        for v in ("tp", "tp_coarse"):
            a, b = zo[v].isel(time=sl).values, zn[v].isel(time=sl).values
            r["nan_pattern_changed"] += int((np.isnan(a) != np.isnan(b)).sum())
            ch = (a != b) & ~(np.isnan(a) & np.isnan(b))
            if v == "tp":
                r["tp_cells_changed"] += int(ch.sum())
                r["tp_changed_not_01utc"] += int(ch[h != 1].sum())
                r["tp_lower_than_before"] += int((ch & (b < a)).sum())
                inc = np.where(ch, np.expm1(b.astype(np.float64)) - np.expm1(a.astype(np.float64)), 0.0)
                r["tp_max_increase_mm"] = max(r["tp_max_increase_mm"], float(np.nanmax(inc)))
                r["tp_added_mm"] += float(np.nansum(inc))
            else:
                r["tc_changed_edge"] += int((ch & edge).sum())
                r["tc_changed_elsewhere"] += int((ch & ~edge).sum())
    return r


def land_stats(zarr_path):
    """Mean and standard deviation (ddof 0) of each variable over the land cells of the training years, two passes."""
    z = xr.open_zarr(zarr_path, consolidated=True, chunks=None)
    idx = np.flatnonzero(np.isin(z["time"].dt.year.values, TRAIN_YEARS))
    out = {}
    for v in ("tp_coarse", "tp"):
        s, n = 0.0, 0
        for k in range(0, len(idx), 2000):
            x = z[v].isel(time=slice(int(idx[k]), int(idx[min(k + 2000, len(idx)) - 1]) + 1)).values.astype(np.float64)
            s += float(np.nansum(x)); n += int(np.isfinite(x).sum())
        mean = s / n
        ss = 0.0
        for k in range(0, len(idx), 2000):
            x = z[v].isel(time=slice(int(idx[k]), int(idx[min(k + 2000, len(idx)) - 1]) + 1)).values.astype(np.float64)
            ss += float(np.nansum((x - mean) ** 2))
        out[v] = {"mean": mean, "std": max((ss / n) ** 0.5, 1e-6), "n": n}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--old", default=None, help="a previous store to compare with (optional)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()
    zarr_path = os.path.join(args.out, "vietnam_data.zarr")
    stats_path = os.path.join(args.out, "stats.json")
    if os.path.exists(zarr_path):
        raise SystemExit(f"{zarr_path} exists; remove it first")
    for d in ("input", "output"):
        os.makedirs(os.path.join(args.out, "processed", d), exist_ok=True)
    ctx = mp.get_context("spawn")

    with ctx.Pool(args.workers) as pool:
        for year, n, peak in pool.imap_unordered(build_target, [(args.out, y) for y in YEARS]):
            print(f"target {year}: {n} hours, max {peak:.2f} mm/hr  ({time.time() - t0:.0f} s)", flush=True)
    with xr.open_dataset(target_path(args.out, YEARS[0])) as ds:
        land = ~np.isnan(ds["tp"].isel(time=0).values)
        fine_lat, fine_lon = ds["latitude"].values, ds["longitude"].values
    print(f"fine grid {land.shape}, {int(land.sum())} land cells, lat {fine_lat[0]}..{fine_lat[-1]}, "
          f"lon {fine_lon[0]}..{fine_lon[-1]}", flush=True)
    with ctx.Pool(args.workers) as pool:
        for year, n in pool.imap_unordered(build_input, [(args.out, y, fine_lat, fine_lon, land) for y in YEARS]):
            print(f"input {year}: {n} hours  ({time.time() - t0:.0f} s)", flush=True)

    for i, year in enumerate(YEARS):
        with xr.open_dataset(input_path(args.out, year)) as a, xr.open_dataset(target_path(args.out, year)) as b:
            ds_in, ds_out = a.load(), b.load()
        assert np.array_equal(ds_in["time"].values, ds_out["time"].values)
        ds_year = xr.merge([ds_in, ds_out[["tp"]]])
        n_lat, n_lon = ds_year.sizes["latitude"], ds_year.sizes["longitude"]
        enc = {v: {"compressor": None, "dtype": "float32", "chunks": (1, n_lat, n_lon)} for v in ds_year.data_vars}
        if i == 0:
            ds_year.to_zarr(zarr_path, mode="w", encoding=enc, consolidated=True)
        else:
            ds_year.to_zarr(zarr_path, mode="a", append_dim="time", consolidated=True)
        print(f"zarr {year}: {ds_year.sizes['time']} hours appended  ({time.time() - t0:.0f} s)", flush=True)
    import zarr
    zarr.consolidate_metadata(zarr_path)

    st = land_stats(zarr_path)
    json.dump({"input": {"tp_coarse": {"mean": st["tp_coarse"]["mean"], "std": st["tp_coarse"]["std"]}},
               "output": {"tp": {"mean": st["tp"]["mean"], "std": st["tp"]["std"]}}},
              open(stats_path, "w"), indent=2)
    print(f"stats (2017-2023 land cells): {json.dumps(st)}", flush=True)

    if not args.old:
        print(f"done in {time.time() - t0:.0f} s (no --old store, no comparison)", flush=True)
        return
    edge_rows = [int(i) for i in np.flatnonzero(fine_lat < LAT_MIN + 0.25)]
    with ctx.Pool(args.workers) as pool:
        comp = sorted(pool.map(compare_year, [(os.path.join(args.old, "vietnam_data.zarr"), zarr_path, y, edge_rows)
                                              for y in YEARS]), key=lambda r: r["year"])
    old_stats = json.load(open(os.path.join(args.old, "stats.json")))
    total = {k: sum(r[k] for r in comp) for k in comp[0] if k not in ("year", "tp_max_increase_mm")}
    total["tp_max_increase_mm"] = max(r["tp_max_increase_mm"] for r in comp)
    report = {"out": args.out, "old": args.old, "edge_rows": edge_rows,
              "edge_lats": [float(fine_lat[i]) for i in edge_rows], "total": total, "by_year": comp,
              "stats_new": st, "stats_old": old_stats, "seconds": round(time.time() - t0)}
    json.dump(report, open(os.path.join(args.out, "build_report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "by_year"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
