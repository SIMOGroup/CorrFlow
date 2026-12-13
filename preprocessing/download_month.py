"""Download one ERA5-Land month of total precipitation from the Copernicus CDS, with the request of download.py,
into a given folder (used to fetch the final production of a month first downloaded as preliminary ERA5T).

    python download_month.py --year 2025 --month 12 --out $CORRFLOW_DATA/vietnam/output_final
"""
import argparse
import os
import zipfile

import cdsapi

from download import DAYS, ERA5_LAND_AREA, HOURS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--month", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    target = os.path.join(args.out, f"era5_land_tp_{args.year}_{args.month:02d}.nc")
    if os.path.exists(target):
        raise SystemExit(f"{target} exists")
    cdsapi.Client().retrieve("reanalysis-era5-land", {
        "variable": "total_precipitation",
        "year": str(args.year),
        "month": f"{args.month:02d}",
        "day": DAYS,
        "time": HOURS,
        "area": ERA5_LAND_AREA,
        "data_format": "netcdf",
    }, target)
    if zipfile.is_zipfile(target):
        with zipfile.ZipFile(target) as z:
            names = z.namelist()
            if len(names) != 1:
                raise SystemExit(f"{target}: expected one file in the archive, got {names}")
            os.replace(target, target[:-3] + ".zip")
            with z.open(names[0]) as src, open(target, "wb") as dst:
                dst.write(src.read())
    print(f"saved {target}")


if __name__ == "__main__":
    main()
