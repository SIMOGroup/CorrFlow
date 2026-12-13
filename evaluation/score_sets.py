"""Score every method on a set of hours; one file of per-hour scores per method and split.

Hours (paths.hours): val = the 2024 validation hours, every --stride-th; test = 2025, the broad sample (tag
"sample") and the heavy-rain hours (tag "heavy"); steps = 300 hours of each, for the step curves; train = the broad
sample of the training years. 2025 is opened only with --allow-test, after every checkpoint and sampler setting is
fixed. Predictions of 2025 are read from <folder>/2025/ (paths.FOLDER).

Methods ("name=source"):
  preds:<folder>   predictions from predict.py: <folder>/<val or 2025>/<hour index>.npz with field "mm"
  bilinear_log     the ERA5-Bilinear baseline: expm1 of the model input (log1p ERA5, bilinear on the target grid)
  bilinear_mm      ERA5 bilinearly interpolated in mm/hr (era5.py)
  era5land         ERA5-Land itself (useful with --reference imerg | gsmap)
--reference imerg | gsmap scores against the satellite products instead of ERA5-Land (independent.py); the
output files get the suffix _vs_imerg / _vs_gsmap.

    python score_sets.py --split val --method corrflow_s0=preds:<OUT>/predictions/corrflow_s0_euler1
"""
import argparse
import os
import sys
import time

import numpy as np
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scores import (hour_scores, stack, INTENSITY_EDGES, RELIABILITY_THRESHOLDS,  # noqa: E402
                    COVERAGE_LEVELS, CONTINGENCY_THRESHOLDS, FSS_SIZES, VARIOGRAM_LAGS,
                    VARIOGRAM_P, TWCRPS_THRESHOLDS)
from era5 import era5_bilinear_mm                                                   # noqa: E402
from independent import reference_hour                                              # noqa: E402
from paths import DATA, FOLDER, OUT, hours                                          # noqa: E402


def load_member(source, split, zi, ds, time_):
    """(members, H, W) precipitation in mm/hr of one method at one hour."""
    if source.startswith("preds:"):
        x = np.load(os.path.join(source.split(":", 1)[1], FOLDER.get(split, split), f"{zi}.npz"))["mm"]
    elif source == "bilinear_log":
        x = np.clip(np.expm1(ds["tp_coarse"].isel(time=int(zi)).values), 0, None)
    elif source == "bilinear_mm":
        x = era5_bilinear_mm(time_)
    elif source == "era5land":
        x = np.expm1(ds["tp"].isel(time=int(zi)).values)
    else:
        raise ValueError(source)
    x = np.asarray(x, dtype=np.float32)
    return x[None] if x.ndim == 2 else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test", "steps"], required=True)
    ap.add_argument("--method", action="append", required=True, help="name=source")
    ap.add_argument("--stride", type=int, default=24, help="val: every n-th validation hour (as predict.py)")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="first N hours only (smoke test)")
    ap.add_argument("--reference", choices=["era5land", "imerg", "gsmap"], default="era5land",
                    help="what the methods are scored against (imerg: Final run hours only)")
    ap.add_argument("--out", default=os.path.join(OUT, "scores"))
    args = ap.parse_args()
    if args.split in ("test", "steps") and not args.allow_test:
        sys.exit("2025 stays closed until every checkpoint and sampler setting is fixed; then add --allow-test.")

    ds = xr.open_dataset(DATA, engine="zarr", chunks=None)
    zis, tags = hours(args.split, ds["time"].values, args.stride)
    if args.limit:
        zis, tags = zis[:args.limit], {k: v[:args.limit] for k, v in tags.items()}
    times = ds["time"].values[zis]
    land = ~np.isnan(ds["tp"].isel(time=0).values)
    methods = dict(m.split("=", 1) for m in args.method)
    for name, src in methods.items():
        if src.startswith("preds:"):
            missing = [z for z in zis if not os.path.exists(os.path.join(src[6:], FOLDER.get(args.split, args.split),
                                                                         f"{z}.npz"))]
            if missing:
                sys.exit(f"{name}: {len(missing)} of {len(zis)} hours have no prediction (first: {missing[0]})")
    print(f"{args.split}: {len(zis)} hours, methods {list(methods)}, against {args.reference}", flush=True)

    recs = {name: [] for name in methods}
    kept = []
    rng = {name: np.random.default_rng(12345) for name in methods}   # rank tie-breaking
    t0 = time.time()
    for i, zi in enumerate(zis):
        obs = np.expm1(ds["tp"].isel(time=int(zi)).values)
        if args.reference != "era5land":
            ref = reference_hour(args.reference, times[i])
            if ref is None:                       # IMERG Late run hours are not used
                continue
            obs = np.where(land, ref, np.nan).astype(np.float32)
        kept.append(i)
        wet_by = np.clip(np.expm1(ds["tp_coarse"].isel(time=int(zi)).values), 0, None)
        for name, src in methods.items():
            recs[name].append(hour_scores(obs, load_member(src, args.split, zi, ds, times[i]), land, rng[name],
                                          wet_by=wet_by))
        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{len(zis)}  {(time.time() - t0) / (i + 1):.2f} s/hour", flush=True)

    kept = np.array(kept, dtype=int)
    print(f"scored {len(kept)} of {len(zis)} hours against {args.reference}")
    zis, times, tags = zis[kept], times[kept], {k: v[kept] for k, v in tags.items()}
    suffix = "" if args.reference == "era5land" else f"_vs_{args.reference}"
    os.makedirs(args.out, exist_ok=True)
    for name, src in methods.items():
        path = os.path.join(args.out, f"{args.split}_{name}{suffix}.npz")
        np.savez_compressed(path, zi=zis, time=times.astype("datetime64[s]").astype(np.int64),
                            source=src, reference=args.reference, data=DATA,
                            intensity_edges=INTENSITY_EDGES, reliability_thresholds=RELIABILITY_THRESHOLDS,
                            coverage_levels=COVERAGE_LEVELS, contingency_thresholds=CONTINGENCY_THRESHOLDS,
                            fss_sizes=FSS_SIZES, variogram_lags=VARIOGRAM_LAGS, variogram_p=VARIOGRAM_P,
                            twcrps_thresholds=TWCRPS_THRESHOLDS,
                            **{f"tag_{k}": v for k, v in tags.items()}, **stack(recs[name]))
        print(f"saved {path}")


if __name__ == "__main__":
    main()
