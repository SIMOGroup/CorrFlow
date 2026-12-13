"""Block-bootstrap intervals and paired differences for the basin and gauge results (CPU).

Basins (basin_scores.py outputs): daily basin members of every method against ERA5-Land, IMERG and GSMaP, and
calendar-pentad totals against CHIRPS. Per period, scores are averaged over the 38 basins: MAE of the ensemble mean,
bias, CRPS, twCRPS at each basin's P95 and P99 (basin_thresholds.npz), and the spread-skill ratio pooled over periods.
Resampled blocks: days (pentads for CHIRPS), --block-days days at a time.
Gauges (gauges.py outputs): every method at the 189 HII stations, hourly, and daily totals on station-days with all 24
hours valid. Per hour (or day), sums over valid stations: MAE, bias, CRPS, twCRPS at 1, tau99, 5 and 10 mm/hr (daily:
CRPS and MAE only). Resampled blocks: UTC days (the hour ending at T counts for the day of T - 1 h). Model comparisons
use the station-hours where every model and the gauge are valid; IMERG has its own (Final run) hours.
Every method is scored on the same resampled blocks, so differences are paired; a group is the mean of its seeds.
With --shuffle-members SEED, the daily gauge totals add hourly members whose labels are permuted at every hour
(default_rng([SEED, dataset hour index]), as basin_scores.py --shuffle-members); hourly scores do not change.

    python independent_bootstrap.py --basins <basin_scores dir> --basin-file <basins_L5.npz> \
        --gauges <gauges dir> --out <file.csv>
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scores import crps_ensemble, TWCRPS_THRESHOLDS                             # noqa: E402
from basin_scores import to_pentads, MIN_AREA_KM2                               # noqa: E402

RUNS = ["unet_s0", "corrdet_s0", "corrdet_s1", "corrflow_s0_euler1", "corrflow_s1_euler1", "corrdiff_s0_heun50",
        "corrdiff_s1_heun50", "bilinear_log", "bilinear_mm"]
GROUPS = {"corrdet": ["corrdet_s0", "corrdet_s1"], "corrflow": ["corrflow_s0_euler1", "corrflow_s1_euler1"],
          "corrdiff": ["corrdiff_s0_heun50", "corrdiff_s1_heun50"]}
COMPARE = [("corrflow", "corrdiff"), ("corrflow", "unet_s0"), ("corrdiff", "unet_s0"), ("corrflow", "corrdet"),
           ("corrflow", "bilinear_log"), ("corrdiff", "bilinear_log"), ("unet_s0", "bilinear_log"),
           ("corrflow_s0_euler1", "corrdiff_s0_heun50"), ("corrflow_s1_euler1", "corrdiff_s1_heun50")]


def period_sums(members, obs, thresholds):
    """members (n, K, B or S), obs (n, B or S), NaN where invalid -> per-period sums over valid units (dict of (n,))."""
    n, k, _ = members.shape
    ok = np.isfinite(obs) & np.isfinite(members).all(1)
    out = {q: np.zeros(n) for q in ["count", "abs", "err", "crps", "var", "se"] + [f"tw{i}" for i in
                                                                                 range(len(thresholds))]}
    for p in range(n):
        sel = ok[p]
        if not sel.any():
            continue
        e, o = members[p][:, sel], obs[p][sel]
        m = e.mean(0)
        out["count"][p] = sel.sum()
        out["abs"][p] = np.abs(m - o).sum()
        out["err"][p] = (m - o).sum()
        out["se"][p] = ((m - o) ** 2).sum()
        out["crps"][p] = crps_ensemble(e, o)[0].sum()
        out["var"][p] = e.var(0, ddof=1).sum() if k > 1 else 0.0
        for i, t in enumerate(thresholds):
            tt = np.broadcast_to(t[sel] if np.ndim(t) else t, o.shape)
            out[f"tw{i}"][p] = crps_ensemble(np.maximum(e, tt), np.maximum(o, tt))[0].sum()
    out["_k"] = k
    return out


def aggregate(s, w, names):
    tot = np.sum(s["count"] * w)
    res = {"MAE": np.sum(s["abs"] * w) / tot, "bias": np.sum(s["err"] * w) / tot, "CRPS": np.sum(s["crps"] * w) / tot}
    for i, name in enumerate(names):
        res[f"twCRPS_{name}"] = np.sum(s[f"tw{i}"] * w) / tot
    if s["_k"] > 1:
        res["spread_skill"] = np.sqrt((s["_k"] + 1) / s["_k"] * np.sum(s["var"] * w) / np.sum(s["se"] * w))
    return res


def bootstrap(sums, blocks, names, n_boot, label):
    """sums: run -> per-period sums; blocks: (n,) block index of each period -> CSV rows."""
    groups = {r: [r] for r in sums} | {g: rs for g, rs in GROUPS.items() if all(r in sums for r in rs)}

    def scores(w):
        out = {}
        for g, rs in groups.items():
            per = [aggregate(sums[r], w, names) for r in rs]
            out[g] = {m: np.mean([p[m] for p in per]) for m in per[0] if all(m in p for p in per)}
        return out

    ub, inv = np.unique(blocks, return_inverse=True)
    point = scores(np.ones(len(blocks)))
    rng = np.random.default_rng(2026)
    boots = [scores(np.bincount(rng.integers(0, len(ub), len(ub)), minlength=len(ub))[inv].astype(float))
             for _ in range(n_boot)]
    rows = []
    for g in groups:
        for m, v in point[g].items():
            lo, hi = np.nanpercentile([b[g][m] for b in boots], [2.5, 97.5])
            rows.append(f"{label},{m},{g},{v:.6g},{lo:.6g},{hi:.6g}")
    for a, b in COMPARE:
        if a in point and b in point:
            for m in point[a]:
                if m in point[b]:
                    d = [bt[a][m] - bt[b][m] for bt in boots]
                    lo, hi = np.nanpercentile(d, [2.5, 97.5])
                    rows.append(f"{label},{m},{a} - {b},{point[a][m] - point[b][m]:.6g},{lo:.6g},{hi:.6g}")
    print(f"{label}: {len(blocks)} periods in {len(ub)} blocks", flush=True)
    return rows


def basins(args):
    z = np.load(args.basin_file, allow_pickle=True)
    keep = z["area_km2"] >= MIN_AREA_KM2
    th = np.load(os.path.join(args.basins, "basin_thresholds.npz"))
    e5_days = z["era5land_days"].astype("datetime64[D]")
    rows = []
    mem = {r: np.load(os.path.join(args.basins, f"basin_members_{r}.npz")) for r in RUNS}
    days = mem[RUNS[0]]["days"].astype("datetime64[D]")
    for r in RUNS:
        assert np.array_equal(mem[r]["days"].astype("datetime64[D]"), days) and np.array_equal(mem[r]["ids"],
                                                                                                 th["ids"])
    refs = {"era5land": z["era5land_daily"][:, keep][np.searchsorted(e5_days, days)]}
    for ref in ("imerg", "gsmap"):
        r_days, r_val = z[f"{ref}_days"].astype("datetime64[D]"), z[f"{ref}_daily"][:, keep]
        pos = np.searchsorted(r_days, days)
        ok = (pos < len(r_days)) & (r_days[np.minimum(pos, len(r_days) - 1)] == days)
        obs = np.full((len(days), keep.sum()), np.nan)
        obs[ok] = r_val[pos[ok]]
        obs[~np.isfinite(obs).all(1)] = np.nan
        refs[ref] = obs
    tdaily = [th["p95_daily"], th["p99_daily"]]
    day_idx = (days - days[0]).astype(int)
    for ref, obs in refs.items():
        sums = {r: period_sums(mem[r]["members"].astype(np.float64), obs, tdaily) for r in RUNS}
        valid = sums[RUNS[0]]["count"] > 0
        sums = {r: {q: (v[valid] if isinstance(v, np.ndarray) else v) for q, v in s.items()} for r, s in sums.items()}
        rows += bootstrap(sums, day_idx[valid] // args.block_days, ["p95", "p99"], args.n_boot, f"basin_{ref}_daily")
    ch_days = z["chirps_days"].astype("datetime64[D]")
    ch_keys, ch_p = to_pentads(ch_days, z["chirps_daily"][:, keep])
    sums = {}
    for r in RUNS:
        keys, m_p = to_pentads(days, mem[r]["members"].astype(np.float64))
        sums[r] = period_sums(m_p, ch_p[[ch_keys.index(k) for k in keys]], [th["p95_pentad"], th["p99_pentad"]])
    rows += bootstrap(sums, np.arange(len(keys)), ["p95", "p99"], args.n_boot, "basin_chirps_pentad")
    return rows


def gauges(args):
    z = np.load(os.path.join(args.gauges, "gauge_series.npz"), allow_pickle=True)
    g = {k: z[k] for k in z.files}
    utc = np.array(g["utc"], dtype="datetime64[h]")
    day = ((utc - np.timedelta64(1, "h")).astype("datetime64[D]") - np.datetime64("2025-01-01")).astype(int)
    y = g["gauges"].astype(np.float64)
    models = RUNS
    common = np.isfinite(y) & np.all([np.isfinite(g[r]).all(1) for r in models], axis=0)
    names = [f"{t:g}" for t in TWCRPS_THRESHOLDS]
    rows = []
    for label, runs, mask in (("gauge_hourly", models + ["era5land", "gsmap"], common),
                              ("gauge_hourly_imerg", ["imerg"], np.isfinite(y))):
        sums = {r: period_sums(g[r].astype(np.float64), np.where(mask, y, np.nan), list(TWCRPS_THRESHOLDS))
                for r in runs}
        rows += bootstrap(sums, day // args.block_days, names, args.n_boot, label)
    if args.shuffle_members is not None:
        import xarray as xr
        from paths import DATA
        times = xr.open_dataset(DATA, engine="zarr", chunks=None)["time"].values.astype("datetime64[h]")
        zis = np.searchsorted(times, utc)
        assert np.array_equal(times[zis], utc)
        for r in models + ["era5land", "gsmap"]:
            if g[r].shape[1] > 1:
                g[r] = np.stack([g[r][h][np.random.default_rng([args.shuffle_members, int(zi)]).permutation(
                    g[r].shape[1])] for h, zi in enumerate(zis)])
    ud = np.unique(day)
    full = np.stack([np.isfinite(y[day == d]).all(0) & (np.sum(day == d) == 24) for d in ud])     # (days, S)
    yd = np.stack([y[day == d].sum(0) for d in ud])
    sums = {}
    for r in models + ["era5land", "gsmap"]:
        xd = np.stack([g[r][day == d].astype(np.float64).sum(0) for d in ud])                     # (days, K, S)
        sums[r] = period_sums(xd, np.where(full, yd, np.nan), [])
    rows += bootstrap(sums, np.arange(len(ud)) // args.block_days, [], args.n_boot, "gauge_daily")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basins", required=True, help="basin_scores.py output folder")
    ap.add_argument("--basin-file", required=True, help="basins_L5.npz of basins.py")
    ap.add_argument("--gauges", required=True, help="gauges.py output folder")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--block-days", type=int, default=1)
    ap.add_argument("--only", choices=["basins", "gauges"], default=None)
    ap.add_argument("--shuffle-members", type=int, default=None, help="seed: permute member labels at every hour")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = ["subset,metric,method,value,ci_low,ci_high"]
    if args.only != "gauges":
        rows += basins(args)
    if args.only != "basins":
        rows += gauges(args)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    open(args.out, "w").write("\n".join(rows) + "\n")
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
