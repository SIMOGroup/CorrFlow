"""Check of HII's quality flags before the ground check (gauges.py): are the values flagged S (suspect) different from
the normal ones (N), above all in heavy rain, and do HII's missing-value codes (-999, 9999, 999999) occur?

Over the HII stations on our land grid (gauges.stations), all of 2025, and over the stations gauges.py keeps (at least
90% valid hours): per flag the number of values, the share above 0, the 95th and 99th percentiles of the values above
0, the maximum and the shares above tau99 and 10 mm/hr; S values by month and by station; any value below 0 or at least
999. Light enough for the login node.

    python check_gauge_flags.py --out <dir>
"""
import argparse
import io
import json
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gauges import HII, ZIPS, MIN_VALID, UTC_OFFSET_H, stations                 # noqa: E402
from paths import DATA, TAU99                                                   # noqa: E402


def records(codes):
    """Every 2025 record of the given stations: station, UTC time, value (mm), flag."""
    frames = []
    for z in ZIPS:
        zf = zipfile.ZipFile(os.path.join(HII, z))
        for n in zf.namelist():
            c = re.sub(r"\.csv$", "", n.split("/")[-1])
            if n.endswith(".csv") and c in codes:
                frames.append(pd.read_csv(io.BytesIO(zf.read(n)), dtype=str))
    d = pd.concat(frames, ignore_index=True)
    d["r"] = pd.to_numeric(d.rainfall_1h, errors="coerce")
    d["t"] = pd.to_datetime(d.measure_datetime) - pd.Timedelta(hours=UTC_OFFSET_H)
    d["flag"] = d.quality_flag.fillna("").str.strip()
    return d.drop_duplicates(["station_code", "t"])


def by_flag(d):
    out = {}
    for f, g in d.groupby("flag"):
        r = g.r.dropna()
        wet = r[r > 0]
        out[f or "(empty)"] = {
            "records": int(len(g)), "values": int(len(r)),
            "share_above_0": round(float((r > 0).mean()), 4) if len(r) else None,
            "p95_of_values_above_0": round(float(wet.quantile(0.95)), 2) if len(wet) else None,
            "p99_of_values_above_0": round(float(wet.quantile(0.99)), 2) if len(wet) else None,
            "max": round(float(r.max()), 2) if len(r) else None,
            "share_above_tau99": round(float((r >= TAU99).mean()), 5) if len(r) else None,
            "share_above_10": round(float((r >= 10).mean()), 5) if len(r) else None}
    return out


def summary(d):
    s = d[d.flag == "S"]
    heavy = d[d.r >= 10]
    return {
        "by_flag": by_flag(d),
        "missing_codes_or_out_of_range": {"below_0": int((d.r < 0).sum()), "at_least_999": int((d.r >= 999).sum()),
                                          "values": sorted(set(d.r[(d.r < 0) | (d.r >= 999)].round(1).tolist()))[:20]},
        "share_S_among_values_above_10": round(float((heavy.flag == "S").mean()), 4) if len(heavy) else None,
        "share_S_among_all_values": round(float((d.flag == "S").mean()), 4),
        "S_by_month": {str(k): int(v) for k, v in s.groupby(s.t.dt.month).size().items()},
        "stations_with_S": int(s.station_code.nunique()),
        "top_stations_by_S": {k: int(v) for k, v in s.station_code.value_counts().head(10).items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ds = xr.open_dataset(DATA, engine="zarr", chunks=None)
    lat, lon = ds["latitude"].values, ds["longitude"].values
    land = ~np.isnan(ds["tp"].isel(time=0).values)
    st = stations(lat, lon, land)
    d = records(set(st.code))
    d = d[(d.t >= "2025-01-01") & (d.t < "2026-01-01")]
    hours = 8760
    valid = d[d.r.notna() & (d.flag != "S")].groupby("station_code").size() / hours
    kept = set(valid[valid >= MIN_VALID].index)
    res = {"tau99": TAU99, "stations_on_land_grid_with_2025_records": int(d.station_code.nunique()),
           "stations_kept": len(kept), "all_stations": summary(d),
           "kept_stations": summary(d[d.station_code.isin(kept)])}
    json.dump(res, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
