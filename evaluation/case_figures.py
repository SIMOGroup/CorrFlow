"""The three 2025 case maps and the case table, from the saved predictions (CPU).

Each map has six panels at one hour: (a) the native 0.25 deg ERA5 input, (b) ERA5-Land, (c) Bilinear (ERA5 in mm/hr,
era5.era5_bilinear_mm, as in the scores), (d) the U-Net, (e) the CorrDiff (Heun 50) and (f) the CorrFlow (one Euler
step) ensemble means, seed 0, on one rain scale. The star marks the case's ERA5-Land peak and the red box the +-1.5 deg
area of the near-peak spread. Design as the study-area figure (study_area_figure.py): its extent, GSHHG coastlines with
the small islands, borders, gridlines, three cities and the two island names (checked to cover no island).
Case table (tab_case_scores.csv), per case and method, over the land cells: MAE of the ensemble mean, CRPS (the paper's
estimator), the peak of the ensemble mean, the target peak, and the near-peak spread (member standard deviation, ddof 0,
averaged over the land cells within +-1.5 deg of the star). Seed 1 is in the table as well.

    python case_figures.py --gshhg GSHHS_f_L1.shp --out <dir>
"""
import argparse
import csv
import os
import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors                    # noqa: E402
import matplotlib.patches as mpatches                  # noqa: E402
import matplotlib.patheffects as pe                    # noqa: E402
import matplotlib.pyplot as plt                        # noqa: E402
import matplotlib.ticker as mticker                    # noqa: E402
import numpy as np                                     # noqa: E402
import xarray as xr                                    # noqa: E402
from cartopy.mpl.feature_artist import FeatureArtist   # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from era5 import era5_bilinear_mm                      # noqa: E402
from paths import DATA, OUT, RAW_ERA5                  # noqa: E402
from scores import crps_ensemble                       # noqa: E402

PRED = os.path.join(OUT, "predictions")
CASES = {  # name: (hour, ERA5-Land peak (lat, lon), file name); the three cases of the paper
    "case1": ("2025-04-28T02:00", (21.5, 104.6), "fig_case_2025apr"),
    "case2": ("2025-08-25T18:00", (18.4, 104.9), "fig_case_2025aug"),
    "case3": ("2025-11-06T13:00", (13.7, 109.1), "fig_case_2025nov"),
}
METHODS = {"Bilinear": None, "U-Net": "unet_s0", "CorrDiff": "corrdiff_s0_heun50", "CorrFlow": "corrflow_s0_euler1",
           "CorrDiff seed 1": "corrdiff_s1_heun50", "CorrFlow seed 1": "corrflow_s1_euler1"}
RAIN_BOUNDS = [0.1, 0.5, 1., 2., 5., 10., 20., 40., 80., 150.]
PC = ccrs.PlateCarree()
EXT = [102.05, 118.05, 5.85, 25.05]                       # cell edges of the 0.1 deg grid
SEA, LAND, RED = "#e7ecef", "#f5f4f0", "#b2182b"
HALO = [pe.withStroke(linewidth=1.5, foreground="white")]


def era5_native(time):
    """The 0.25 deg ERA5 field of the hour ending at time (mm/hr), cropped to the domain with a margin."""
    t = np.datetime64(time, "h")
    ds = xr.open_dataset(RAW_ERA5.format(year=str(t.astype("datetime64[Y]"))))
    if "valid_time" in ds.dims:
        ds = ds.rename({"valid_time": "time"})
    f = ds.sel(time=t)
    tp = np.clip(f["tp"].values * 1000.0, 0.0, None)
    la, lo = f["latitude"].values, f["longitude"].values
    ds.close()
    a, b = (la >= 5.0) & (la <= 26.0), (lo >= 100.0) & (lo <= 120.0)
    return tp[np.ix_(a, b)].astype(np.float32), la[a], lo[b]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gshhg", required=True, help="GSHHS_f_L1.shp (coastlines with the small islands)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from gshhg import land as gshhg_land, covered
    coast = gshhg_land(args.gshhg, EXT)
    print(f"GSHHG: {len(coast)} land polygons in the domain")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "axes.edgecolor": "#333333"})
    cols = plt.get_cmap("BuPu")(np.linspace(0.22, 1.0, len(RAIN_BOUNDS) - 1))
    cmap = mcolors.ListedColormap(cols)
    cmap.set_under((0, 0, 0, 0))
    cmap.set_bad((0, 0, 0, 0))
    cmap.set_over("#2a0a2e")
    norm = mcolors.BoundaryNorm(RAIN_BOUNDS, cmap.N)

    ds = xr.open_dataset(DATA, engine="zarr", chunks=None)
    times = ds["time"].values.astype("datetime64[h]")
    lat, lon = ds["latitude"].values, ds["longitude"].values
    lon2, lat2 = np.meshgrid(lon, lat)
    land = ~np.isnan(ds["tp"].isel(time=0).values)

    def base(ax, left, bottom):
        ax.set_extent(EXT, crs=PC)
        ax.set_facecolor(SEA)
        ax.add_geometries(coast, crs=PC, facecolor=LAND, edgecolor="none", zorder=0.5)
        ax.add_geometries(coast, crs=PC, facecolor="none", edgecolor="#3d3d3d", linewidth=0.35, zorder=4)
        ax.add_feature(cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", "10m"),
                       facecolor="none", edgecolor="#555555", linewidth=0.45, linestyle=(0, (3, 1.6)), zorder=4)
        for a in ax.get_children():
            if isinstance(a, FeatureArtist):
                a.set_rasterized(True)
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#888888", alpha=0.35, linestyle=(0, (4, 3)),
                          zorder=5)
        gl.top_labels = gl.right_labels = False
        gl.left_labels, gl.bottom_labels = left, bottom
        gl.xlocator = mticker.FixedLocator([104, 108, 112, 116])
        gl.ylocator = mticker.FixedLocator([8, 12, 16, 20, 24])
        gl.xlabel_style = gl.ylabel_style = {"size": 5.8, "color": "#333333"}

    def text(ax, lo, la, s, **kw):
        kw = {"fontsize": 5.8, "color": "#222222", "ha": "left", "va": "center", **kw}
        return ax.text(lo, la, s, transform=PC, zorder=12, path_effects=HALO, **kw)

    rows = []
    for cname, (when, (plat, plon), fname) in CASES.items():
        zi = int(np.flatnonzero(times == np.datetime64(when, "h"))[0])
        truth = np.where(land, np.expm1(ds["tp"].isel(time=zi).values), np.nan)
        ens = {m: (np.where(land, era5_bilinear_mm(ds["time"].values[zi]), np.nan)[None] if f is None else
                   np.load(os.path.join(PRED, f, "2025", f"{zi}.npz"))["mm"]) for m, f in METHODS.items()}
        mean = {m: e.mean(0) for m, e in ens.items()}
        near = (np.abs(lat2 - plat) <= 1.5) & (np.abs(lon2 - plon) <= 1.5) & land
        tpk = float(np.nanmax(truth))
        for m, e in ens.items():
            crps = crps_ensemble(e[:, land].astype(np.float64), truth[land].astype(np.float64))[0].mean()
            rows.append({"case": cname, "time": when, "method": m,
                         "MAE": f"{np.mean(np.abs(mean[m][land] - truth[land])):.4f}", "CRPS": f"{crps:.4f}",
                         "peak_pred": f"{np.nanmax(mean[m]):.1f}", "peak_target": f"{tpk:.1f}",
                         "spread_near_peak": f"{np.mean(e.std(0)[near]):.4f}" if e.shape[0] > 1 else ""})
        era5_c, ela, elo = era5_native(when)
        elo2, ela2 = np.meshgrid(elo, ela)
        fig = plt.figure(figsize=(6.5, 5.75))
        labels = []
        gs = fig.add_gridspec(2, 3, left=0.06, right=0.995, top=0.955, bottom=0.135, wspace=0.05, hspace=0.12)
        panels = [("ERA5 input", elo2, ela2, era5_c), ("ERA5-Land", lon2, lat2, truth),
                  ("Bilinear", lon2, lat2, mean["Bilinear"]), ("U-Net", lon2, lat2, mean["U-Net"]),
                  ("CorrDiff mean", lon2, lat2, mean["CorrDiff"]), ("CorrFlow mean", lon2, lat2, mean["CorrFlow"])]
        for k, (title, x, y, data) in enumerate(panels):
            r, c = divmod(k, 3)
            ax = fig.add_subplot(gs[r, c], projection=PC)
            base(ax, left=(c == 0), bottom=(r == 1))
            im = ax.pcolormesh(x, y, data, transform=PC, shading="auto", cmap=cmap, norm=norm, rasterized=True,
                               zorder=1)
            ax.add_patch(mpatches.Rectangle((plon - 1.5, plat - 1.5), 3.0, 3.0, transform=PC, facecolor="none",
                                            edgecolor=RED, linewidth=0.7, zorder=10))
            ax.plot(plon, plat, "*", ms=5.5, mfc=RED, mec="white", mew=0.45, transform=PC, zorder=11)
            ax.text(0, 1.015, f"({'abcdef'[k]}) {title}", transform=ax.transAxes, fontsize=7, fontweight="bold",
                    ha="left", va="bottom")
            ax.text(0.04, 0.035, f"peak {np.nanmax(data):.1f} mm hr$^{{-1}}$", transform=ax.transAxes, fontsize=6,
                    color="#222222", zorder=12, path_effects=HALO)
            for la, lo, name, (tx, ty) in [(21.03, 105.85, "Hanoi", (106.3, 21.03)),
                                           (16.05, 108.22, "Da Nang", (108.45, 16.05)),
                                           (10.82, 106.63, "Ho Chi Minh City", (106.83, 10.87))]:
                ax.plot(lo, la, "o", ms=2.3, color="#1a1a1a", mec="white", mew=0.35, transform=PC, zorder=12)
                text(ax, tx, ty, name)
            for la, s in [(16.9, "Hoang Sa\n(Paracel Is.)"), (12.5, "Truong Sa\n(Spratly Is.)")]:
                labels.append(text(ax, 115.2, la, s, fontsize=5.2, color="#555555", ha="center"))
        cax = fig.add_axes([0.3, 0.07, 0.45, 0.017])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", extend="max", ticks=RAIN_BOUNDS)
        cb.ax.set_xticklabels([f"{v:g}" for v in RAIN_BOUNDS])
        cb.ax.tick_params(labelsize=6, length=2, width=0.5)
        cb.outline.set_linewidth(0.5)
        cb.set_label("Rainfall (mm hr$^{-1}$)", fontsize=6.8, labelpad=2)
        for ext in ("pdf", "png"):
            if ext == "pdf":
                print(f"  {fname}: islands under the island labels (must be 0):", covered(fig, labels, coast))
            fig.savefig(os.path.join(args.out, f"{fname}.{ext}"), dpi=400)
        plt.close(fig)
        print(f"  {cname} {when}: target peak {tpk:.1f} mm/hr; wrote {fname}.pdf")
    with open(os.path.join(args.out, "tab_case_scores.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("  " + "  ".join(f"{k} {v}" for k, v in r.items()))


if __name__ == "__main__":
    main()
