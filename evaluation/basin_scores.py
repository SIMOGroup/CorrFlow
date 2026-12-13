"""Basin-scale scores of 2025: daily basin rainfall of every method against ERA5-Land (the
training and evaluation reference) and against IMERG and GSMaP (external satellite-gauge references; IMERG Final run
only, so to September 2025), and, for the appendix, 5-day (pentad) totals against CHIRPS.

Basins: HydroBASINS level 5, at least 95% of the area on the land grid and at least 1,000 km^2
(38 basins), with the weights and reference series of basins.py. Each ensemble member is aggregated on its own:
hourly member k -> daily member k (UTC day; the hour ending at T counts for the day of T - 1 h; complete days only)
-> basin member k. Scores over every day (never days chosen by the observed rain), per basin and as the mean over
basins:
    MAE of the ensemble mean; CRPS; twCRPS at the basin's P95 and P99 of daily ERA5-Land rainfall 2017-2023 (the same
    thresholds for every method); spread, RMSE of the ensemble mean and the spread-skill ratio sqrt((K+1)/K) spread/RMSE.
Against IMERG and GSMaP, on the days where the reference has all 24 hours. Against CHIRPS, on its calendar pentads (days 1-5, 6-10, 11-15, 16-20, 21-25, 26-end; complete pentads only), because
CHIRPS splits each pentad into days with a weather model (Funk et al. 2015); the twCRPS thresholds are then the
basins' P95 and P99 of pentad ERA5-Land totals 2017-2023.

With --shuffle-members SEED, the member labels are permuted at every hour before the hourly members are added into
daily members (one permutation per hour for the whole field and every method, numpy default_rng([SEED, hour index])):
a check of how much the daily ensembles depend on member k reusing the same noise field in every hour.

    python basin_scores.py --basins <basins_L5.npz> --method corrflow_s0=preds:<folder> ... --out <dir>
"""
import argparse
import csv
import os
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scores import crps_ensemble                                                # noqa: E402
from era5 import era5_bilinear_mm                                               # noqa: E402
from paths import DATA                                                          # noqa: E402

MIN_AREA_KM2 = 1000.0
TRAIN = (np.datetime64("2017-01-01"), np.datetime64("2023-12-31"))


def pentad_keys(days):
    """Calendar pentad of each day: (year, month, 0..5)."""
    d = days.astype("datetime64[D]")
    month = d.astype("datetime64[M]")
    dom = (d - month).astype(int)
    return [(str(m), min(x // 5, 5)) for m, x in zip(month, dom)]


def to_pentads(days, values):
    """Sum daily values (days, ...) into complete calendar pentads. Returns (keys, (pentads, ...))."""
    keys = pentad_keys(days)
    out, kept = [], []
    for key in dict.fromkeys(keys):
        sel = [i for i, k in enumerate(keys) if k == key]
        month = np.datetime64(key[0], "M")
        start = month.astype("datetime64[D]") + 5 * key[1]
        end = (month + 1).astype("datetime64[D]") if key[1] == 5 else start + 5
        if len(sel) == int((end - start).astype(int)):
            out.append(values[sel].sum(0))
            kept.append(key)
    return kept, np.stack(out)


def scores(members, obs, t95, t99):
    """members (n, K, B), obs (n, B) -> per-basin scores over the n periods."""
    n, k, nb = members.shape
    mean = members.mean(1)
    res = {"mae": np.abs(mean - obs).mean(0), "rmse": np.sqrt(((mean - obs) ** 2).mean(0)),
           "bias": (mean - obs).mean(0)}
    e = np.moveaxis(members, 1, 0).reshape(k, -1)
    o = obs.reshape(-1)
    res["crps"] = crps_ensemble(e, o)[0].reshape(n, nb).mean(0)
    for name, t in (("twcrps_p95", t95), ("twcrps_p99", t99)):
        tt = np.broadcast_to(t, (n, nb)).reshape(-1)
        res[name] = crps_ensemble(np.maximum(e, tt), np.maximum(o, tt))[0].reshape(n, nb).mean(0)
    res["spread"] = np.sqrt(members.var(1, ddof=1).mean(0)) if k > 1 else np.zeros(nb)
    res["spread_skill"] = np.sqrt((k + 1) / k) * res["spread"] / res["rmse"] if k > 1 else np.zeros(nb)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basins", required=True, help="basins_L5.npz of basins.py")
    ap.add_argument("--method", action="append", required=True,
                    help="name=preds:<folder> (predict.py, whole year), bilinear_log or bilinear_mm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-days", type=int, default=None, help="first N days only (a check)")
    ap.add_argument("--shuffle-members", type=int, default=None, help="seed: permute member labels at every hour")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    z = np.load(args.basins, allow_pickle=True)
    keep = z["area_km2"] >= MIN_AREA_KM2
    ids, area = z["ids"][keep], z["area_km2"][keep]
    idx, w = list(z["grid_idx"][keep]), list(z["grid_w"][keep])
    e5_days = z["era5land_days"].astype("datetime64[D]")
    e5 = z["era5land_daily"][:, keep]
    ch_days = z["chirps_days"].astype("datetime64[D]")
    ch = z["chirps_daily"][:, keep]
    print(f"{keep.sum()} basins (area >= {MIN_AREA_KM2:.0f} km2, of {len(keep)} with >= 95% coverage)", flush=True)

    train = (e5_days >= TRAIN[0]) & (e5_days <= TRAIN[1])
    t95_d, t99_d = np.quantile(e5[train], 0.95, axis=0), np.quantile(e5[train], 0.99, axis=0)
    _, e5_pent_train = to_pentads(e5_days[train], e5[train])
    t95_p, t99_p = np.quantile(e5_pent_train, 0.95, axis=0), np.quantile(e5_pent_train, 0.99, axis=0)

    ds = xr.open_dataset(DATA, engine="zarr", chunks=None)
    times = ds["time"].values.astype("datetime64[h]")
    land = ~np.isnan(ds["tp"].isel(time=0).values)
    hour_day = (times - np.timedelta64(1, "h")).astype("datetime64[D]")
    days = e5_days[(e5_days >= np.datetime64("2025-01-01")) & (e5_days <= np.datetime64("2025-12-31"))]
    if args.limit_days:
        days = days[:args.limit_days]
    obs_d = e5[np.searchsorted(e5_days, days)]

    def basin_means(field):
        """(..., H*W) -> (..., B)."""
        return np.stack([(field[..., i] * wi).sum(-1) / wi.sum() for i, wi in zip(idx, w)], axis=-1)

    rows, per_basin = [], []
    for spec in args.method:
        name, src = spec.split("=", 1)
        daily = []
        for d in days:
            zis = np.flatnonzero(hour_day == d)
            acc = None
            for zi in zis:
                if src.startswith("preds:"):
                    x = np.load(os.path.join(src[6:], "2025", f"{zi}.npz"))["mm"]
                elif src == "bilinear_log":
                    x = np.clip(np.expm1(ds["tp_coarse"].isel(time=int(zi)).values), 0, None)[None]
                elif src == "bilinear_mm":
                    x = era5_bilinear_mm(times[zi])[None]
                else:
                    raise ValueError(src)
                if args.shuffle_members is not None and x.shape[0] > 1:
                    x = x[np.random.default_rng([args.shuffle_members, int(zi)]).permutation(x.shape[0])]
                acc = x.astype(np.float64) if acc is None else acc + x
            daily.append(basin_means(np.where(land[None], acc, 0.0).reshape(acc.shape[0], -1)))
        members = np.stack(daily)                                               # (days, K, B)
        res = {"era5land_daily": scores(members, obs_d, t95_d, t99_d)}
        n_days = {"era5land_daily": len(days)}
        for ref in ("imerg", "gsmap"):
            r_days = z[f"{ref}_days"].astype("datetime64[D]")
            r_val = z[f"{ref}_daily"][:, keep]
            pos = np.searchsorted(r_days, days)
            ok = (pos < len(r_days)) & (r_days[np.minimum(pos, len(r_days) - 1)] == days)
            obs_r = np.full((len(days), keep.sum()), np.nan)
            obs_r[ok] = r_val[pos[ok]]
            use = np.isfinite(obs_r).all(1)
            res[f"{ref}_daily"] = scores(members[use], obs_r[use], t95_d, t99_d)
            n_days[f"{ref}_daily"] = int(use.sum())
        pkeys, m_p = to_pentads(days, members)
        ch_p_keys, ch_p = to_pentads(ch_days, ch)
        sel = [ch_p_keys.index(k) for k in pkeys]
        res["chirps_pentad"] = scores(m_p, ch_p[sel], t95_p, t99_p)
        np.savez_compressed(os.path.join(args.out, f"basin_members_{name}.npz"), days=days.astype(str),
                            members=members.astype(np.float32), ids=ids)
        n_days["chirps_pentad"] = len(pkeys)
        for ref, r in res.items():
            rows.append({"method": name, "reference": ref, "members": members.shape[1], "periods": n_days[ref],
                         **{k: f"{np.mean(v):.4f}" for k, v in r.items()}})
            for b in range(len(ids)):
                per_basin.append({"method": name, "reference": ref, "basin": int(ids[b]), "area_km2": f"{area[b]:.0f}",
                                  **{k: f"{v[b]:.4f}" for k, v in r.items()}})
        for row in rows[-len(res):]:
            print("  ".join(f"{k} {v}" for k, v in row.items()), flush=True)
    for fname, table in (("basin_scores.csv", rows), ("basin_scores_per_basin.csv", per_basin)):
        with open(os.path.join(args.out, fname), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(table[0]))
            wr.writeheader()
            wr.writerows(table)
    np.savez_compressed(os.path.join(args.out, "basin_thresholds.npz"), ids=ids, area_km2=area, p95_daily=t95_d,
                        p99_daily=t99_d, p95_pentad=t95_p, p99_pentad=t99_p)


if __name__ == "__main__":
    main()
