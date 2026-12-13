"""Basin-scale daily rainfall: basin weights, daily basin series and the reference data.

Basins: HydroBASINS (level 5 main, level 6 finer), kept when at least COVERAGE of a basin's area lies on land cells
of the target grid. A basin's rainfall is the area-weighted mean over the cells it overlaps, each product on its own
grid: weight = the overlap of basin and cell, in degree^2 times cos(latitude) (cell areas shrink with latitude).
Days are UTC days; the hour ending at T counts for the day of T - 1 h (as Table 1), and only days with all 24 hours
are used. Each ensemble member is aggregated on its own.

    python basins.py --out <dir>     reference data: weights and coverage of every basin, daily basin rainfall of
                                     ERA5-Land (2017-2025), CHIRPS, GSMaP and IMERG (2024-2025), each basin's P95
                                     and P99 of daily ERA5-Land rainfall 2017-2023 (the twCRPS thresholds), and the
                                     day-alignment check of CHIRPS (lags -1, 0, +1 day against ERA5-Land and GSMaP)
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import shapely
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from independent import reference_hour                                          # noqa: E402
from paths import DATA, SATELLITES                                               # noqa: E402

HYDROBASINS = os.environ.get("CORRFLOW_DATA", "/path/to/data") + "/hydrobasins/hybas_lev{level:02d}_domain.geojson"
CHIRPS = os.path.join(SATELLITES, "chirps")
COVERAGE = 0.95
KM_PER_DEG = 111.32
TRAIN_YEARS = (2017, 2023)


def load_basins(level):
    g = json.load(open(HYDROBASINS.format(level=level)))
    ids = np.array([f["properties"]["HYBAS_ID"] for f in g["features"]], dtype=np.int64)
    polys = [shapely.geometry.shape(f["geometry"]) for f in g["features"]]
    sub_area = np.array([f["properties"]["SUB_AREA"] for f in g["features"]], dtype=float)
    return ids, polys, sub_area


def cell_boxes(lat, lon):
    """Shapely boxes of the grid cells (centres lat, lon; regular spacing), flattened row by row, with their centres
    and cos(latitude)."""
    dlat, dlon = abs(lat[1] - lat[0]) / 2, abs(lon[1] - lon[0]) / 2
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    boxes = shapely.box(lo - dlon, la - dlat, lo + dlon, la + dlat).ravel()
    return boxes, np.cos(np.radians(la)).ravel(), la.ravel(), lo.ravel(), max(dlat, dlon)


def overlap_weights(poly, grid, valid):
    """Weights of the valid cells a polygon overlaps: overlap area (deg^2) x cos(latitude)."""
    boxes, coslat, la, lo, half = grid
    x0, y0, x1, y1 = poly.bounds
    near = np.flatnonzero(valid & (lo >= x0 - half) & (lo <= x1 + half) & (la >= y0 - half) & (la <= y1 + half))
    tree_hits = near[shapely.intersects(boxes[near], poly)]
    w = shapely.area(shapely.intersection(boxes[tree_hits], poly)) * coslat[tree_hits]
    keep = w > 0
    return tree_hits[keep], w[keep]


def polygon_area_km2(poly):
    """Area of a lon/lat polygon in km^2, summed over 0.05 deg latitude strips (cos(latitude) at each strip)."""
    lo0, la0, lo1, la1 = poly.bounds
    edges = np.arange(np.floor(la0 * 20) / 20, la1 + 0.05, 0.05)
    strips = shapely.box(lo0 - 1, edges[:-1], lo1 + 1, edges[1:])
    a = shapely.area(shapely.intersection(strips, poly))
    return float(np.sum(a * np.cos(np.radians(0.5 * (edges[:-1] + edges[1:]))))) * KM_PER_DEG ** 2


def basin_weights(level, lat, lon, valid):
    """Per basin: cell indices and weights on a grid, the covered share of its area, its area in km^2."""
    ids, polys, sub_area = load_basins(level)
    grid = cell_boxes(lat, lon)
    out = []
    for i, poly in enumerate(polys):
        idx, w = overlap_weights(poly, grid, valid.ravel())
        area = polygon_area_km2(poly)
        out.append({"id": int(ids[i]), "idx": idx, "w": w, "area_km2": area, "sub_area_km2": float(sub_area[i]),
                    "coverage": float(w.sum() * KM_PER_DEG ** 2 / area)})
    return out


def basin_means(fields, basins):
    """(n, cells) fields -> (n, basins) area-weighted means; NaN where a basin's cells have no value."""
    return np.stack([(fields[:, b["idx"]] * b["w"]).sum(1) / b["w"].sum() for b in basins], axis=1)


def daily_from_hourly(times, hourly):
    """Sum hourly fields (n, ...) into UTC days (the hour ending at T counts for the day of T - 1 h); complete days
    only. Returns (days, (n_days, ...))."""
    day = (np.asarray(times, dtype="datetime64[h]") - np.timedelta64(1, "h")).astype("datetime64[D]")
    days, start, count = np.unique(day, return_index=True, return_counts=True)
    keep = count == 24
    out = np.stack([hourly[s:s + 24].sum(0) for s in start[keep]])
    return days[keep], out


def lag_corr(a, b, lag):
    """Correlation of log1p(a[d]) with log1p(b[d + lag]) pooled over days and basins, with NaN pairs dropped."""
    if lag > 0:
        a, b = a[:-lag], b[lag:]
    elif lag < 0:
        a, b = a[-lag:], b[:lag]
    x, y = np.log1p(a.ravel()), np.log1p(b.ravel())
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--levels", type=int, nargs="+", default=[5, 6])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ds = xr.open_dataset(DATA, engine="zarr", chunks=None)
    times = ds["time"].values
    lat, lon = ds["latitude"].values, ds["longitude"].values
    land = ~np.isnan(ds["tp"].isel(time=0).values)
    z0 = np.load(sorted(glob.glob(os.path.join(CHIRPS, "*.npz")))[0])
    clat, clon = z0["lat"], z0["lon"]
    chirps_valid = z0["precip"][0] >= 0

    print("ERA5-Land hourly -> daily, 2017-2025", flush=True)
    daily = []
    for y in range(2017, 2026):
        sel = np.flatnonzero(times.astype("datetime64[Y]") == np.datetime64(str(y), "Y"))
        sel = np.arange(max(sel[0] - 24, 0), min(sel[-1] + 25, len(times)))
        x = np.nan_to_num(np.expm1(ds["tp"].isel(time=sel).values), nan=0.0).reshape(len(sel), -1)
        d, v = daily_from_hourly(times[sel], x)
        k = d.astype("datetime64[Y]") == np.datetime64(str(y), "Y")
        daily.append((d[k], v[k]))
        print(f"  {y}: {k.sum()} complete days", flush=True)
    e5l_days = np.concatenate([d for d, _ in daily])
    e5l_daily = np.concatenate([v for _, v in daily])
    del daily

    print("satellites, 2024-2025", flush=True)
    sat_t = times[(times >= np.datetime64("2024-01-01T01")) & (times <= np.datetime64("2025-12-31T23"))]
    sat = {}
    for p in ("gsmap", "imerg"):
        hourly = np.empty((len(sat_t), land.size), np.float32)
        for i, t in enumerate(sat_t):
            r = reference_hour(p, t)
            hourly[i] = np.nan if r is None else r.ravel()
        sat[p] = daily_from_hourly(sat_t, hourly)
        print(f"  {p}: {len(sat[p][0])} complete days", flush=True)
    files = sorted(glob.glob(os.path.join(CHIRPS, "*.npz")))
    ch_days = np.array([np.datetime64(f"{os.path.basename(f)[:4]}-{os.path.basename(f)[4:6]}-{os.path.basename(f)[6:8]}")
                        for f in files])
    ch = np.stack([np.where(np.load(f)["precip"][0] >= 0, np.load(f)["precip"][0], np.nan).ravel() for f in files])

    summary = {"coverage_rule": COVERAGE, "levels": {}}
    for level in args.levels:
        bw = basin_weights(level, lat, lon, land)
        kept = [b for b in bw if b["coverage"] >= COVERAGE]
        cw = basin_weights(level, clat, clon, chirps_valid)
        cw = {b["id"]: b for b in cw}
        ck = [cw[b["id"]] for b in kept]
        e5 = basin_means(e5l_daily, kept)
        train = (e5l_days >= np.datetime64(f"{TRAIN_YEARS[0]}-01-01")) & \
                (e5l_days <= np.datetime64(f"{TRAIN_YEARS[1]}-12-31"))
        p95, p99 = np.quantile(e5[train], 0.95, axis=0), np.quantile(e5[train], 0.99, axis=0)
        series = {"era5land": (e5l_days, e5), "chirps": (ch_days, basin_means(ch, ck)),
                  **{p: (sat[p][0], basin_means(sat[p][1], kept)) for p in sat}}
        common = series["chirps"][0]
        for name in ("era5land", "gsmap", "imerg"):
            common = np.intersect1d(common, series[name][0])
        common = common[(common >= np.datetime64("2024-01-01")) & (common <= np.datetime64("2025-12-31"))]
        al = {name: series[name][1][np.searchsorted(series[name][0], common)] for name in series}
        alignment = {f"chirps_vs_{ref}": {lag: round(lag_corr(al["chirps"], al[ref], lag), 4) for lag in (-1, 0, 1)}
                     for ref in ("era5land", "gsmap", "imerg")}
        alignment["gsmap_vs_era5land"] = {lag: round(lag_corr(al["gsmap"], al["era5land"], lag), 4)
                                          for lag in (-1, 0, 1)}
        ratio = np.array([b["area_km2"] / b["sub_area_km2"] for b in bw])
        summary["levels"][level] = {
            "basins": len(bw), "kept": len(kept),
            "area_check_polygon_vs_SUB_AREA": {"median": float(np.median(ratio)), "min": float(ratio.min()),
                                               "max": float(ratio.max())},
            "chirps_coverage_of_kept": {"min": float(min(b["coverage"] for b in ck))},
            "days_compared": len(common), "alignment_corr_by_lag_days": alignment,
            "chirps_best_lag": {k: max(v, key=v.get) for k, v in alignment.items()}}
        np.savez_compressed(
            os.path.join(args.out, f"basins_L{level}.npz"),
            ids=np.array([b["id"] for b in kept]), area_km2=np.array([b["area_km2"] for b in kept]),
            coverage=np.array([b["coverage"] for b in kept]), p95=p95, p99=p99,
            grid_idx=np.array([b["idx"] for b in kept], dtype=object), grid_w=np.array([b["w"] for b in kept], dtype=object),
            chirps_idx=np.array([b["idx"] for b in ck], dtype=object), chirps_w=np.array([b["w"] for b in ck], dtype=object),
            **{f"{n}_days": series[n][0].astype("datetime64[D]").astype(str) for n in series},
            **{f"{n}_daily": series[n][1] for n in series})
        print(json.dumps(summary["levels"][level], indent=1, default=str), flush=True)
    json.dump(summary, open(os.path.join(args.out, "basins_summary.json"), "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
