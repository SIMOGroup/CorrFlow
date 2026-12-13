"""HydroBASINS basins touching the model domain, from Google Earth Engine (WWF/HydroSHEDS/v1/Basins/hybas_<level>,
the standard HydroBASINS v1c), saved as GeoJSON with their full outlines; also reports the dates CHIRPS daily covers.
Run in a Python environment with earthengine-api.

    python download_basins.py --levels 5 6 --out <folder>
"""
import argparse
import json
import os
import time

import ee

LAT_MIN, LAT_MAX, LON_MIN, LON_MAX = 5.8, 25.0, 102.0, 118.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=os.environ.get("EE_PROJECT"), help="Google Cloud project with Earth Engine")
    ap.add_argument("--levels", type=int, nargs="+", default=[5, 6])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ee.Initialize(project=args.project)
    region = ee.Geometry.Rectangle([LON_MIN, LAT_MIN, LON_MAX, LAT_MAX])
    meta = {"source": "Google Earth Engine", "project": args.project, "domain": [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX],
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "levels": {}}
    for lev in args.levels:
        asset = f"WWF/HydroSHEDS/v1/Basins/hybas_{lev}"
        fc = ee.FeatureCollection(asset).filterBounds(region)
        gj = fc.getInfo()
        path = os.path.join(args.out, f"hybas_lev{lev:02d}_domain.geojson")
        json.dump(gj, open(path, "w"))
        meta["levels"][lev] = {"asset": asset, "features": len(gj["features"]), "file": os.path.basename(path)}
        print(f"level {lev}: {len(gj['features'])} basins touching the domain -> {path}", flush=True)
    for col in ("UCSB-CHG/CHIRPS/DAILY", "UCSB-CHG/CHIRPS/V3/DAILY"):
        try:
            ic = ee.ImageCollection(col)
            first = ee.Date(ic.aggregate_min("system:time_start")).format("YYYY-MM-dd").getInfo()
            last = ee.Date(ic.aggregate_max("system:time_start")).format("YYYY-MM-dd").getInfo()
            meta[col] = {"first": first, "last": last}
            print(f"{col}: {first} to {last}", flush=True)
        except Exception as exc:
            meta[col] = {"error": str(exc)[:200]}
            print(f"{col}: not available ({str(exc)[:120]})", flush=True)
    json.dump(meta, open(os.path.join(args.out, "download_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
