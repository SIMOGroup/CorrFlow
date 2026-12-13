"""Basin figure of the revised paper (CPU): where CorrFlow's daily basin rainfall scores differ from CorrDiff's and the
U-Net's, against ERA5-Land and against GSMaP, and daily basin rainfall through case 3.

(a)-(d) the 38 basins of the basin analysis (HydroBASINS level 5), colored by the per-basin daily CRPS difference in
mm/day (two-seed means; negative: CorrFlow lower), CorrFlow - CorrDiff and CorrFlow - U-Net, against ERA5-Land (top)
and GSMaP (bottom), on the common 364 days of 2025; one diverging scale per reference, centered at 0. From
basin_scores_per_basin.csv of basin_scores.py.
(e) daily rainfall of the basin that contains the case-3 star (13.7 N, 109.1 E), 30 October - 13 November 2025:
ERA5-Land, GSMaP, ERA5 bilinear (mm/hr), the U-Net and the CorrFlow and CorrDiff ensemble means (seed 0; means do not
depend on how members are joined over hours). IMERG Final ends in September 2025 and is not shown.
Map design as the study-area figure (GSHHG coastlines with the small islands, borders, island names checked).

    python basin_figure.py --basin-scores <basin_scores dir> --basin-file <basins_L5.npz> --geojson <hybas_lev05> \
        --gshhg GSHHS_f_L1.shp --out <stem>
"""
import argparse
import csv
import json
import os
import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors                    # noqa: E402
import matplotlib.patheffects as pe                    # noqa: E402
import matplotlib.pyplot as plt                        # noqa: E402
import matplotlib.ticker as mticker                    # noqa: E402
import numpy as np                                     # noqa: E402
from cartopy.mpl.feature_artist import FeatureArtist   # noqa: E402
from shapely.geometry import Point, shape              # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from basin_scores import MIN_AREA_KM2                  # noqa: E402

PC = ccrs.PlateCarree()
EXT = [102.05, 118.05, 5.85, 25.05]
SEA, LAND = "#e7ecef", "#f5f4f0"
HALO = [pe.withStroke(linewidth=1.5, foreground="white")]
CASE3 = (13.7, 109.1)
EVENT = (np.datetime64("2025-10-30"), np.datetime64("2025-11-13"), np.datetime64("2025-11-06"))
SEEDS = {"CorrFlow": ["corrflow_s0_euler1", "corrflow_s1_euler1"],
         "CorrDiff": ["corrdiff_s0_heun50", "corrdiff_s1_heun50"], "U-Net": ["unet_s0"]}
C_FLOW, C_DIFF, INK2 = "#2a78d6", "#eb6834", "#52514e"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def per_basin_crps(path, reference):
    rows = [r for r in csv.DictReader(open(path)) if r["reference"] == reference]
    out = {}
    for name, runs in SEEDS.items():
        v = {}
        for r in rows:
            if r["method"] in runs:
                v.setdefault(int(r["basin"]), []).append(float(r["crps"]))
        assert all(len(x) == len(runs) for x in v.values()), name
        out[name] = {b: float(np.mean(x)) for b, x in v.items()}
    return out


CASE_STYLES = {  # outline of the case-3 basin: list of (edgecolor, linewidth, linestyle) drawn in order; hatch
    "black": ([("#111111", 1.1, "-")], None),
    "halo": ([("white", 2.6, "-"), ("#111111", 1.0, "-")], None),
    "purple": ([("white", 2.4, "-"), ("#6a3d9a", 1.2, "-")], None),
    "gold": ([("#111111", 2.2, "-"), ("#f2b701", 1.1, "-")], None),
    "dashed": ([("white", 2.4, "-"), ("#111111", 1.0, (0, (3, 1.5)))], None),
    "hatch": ([("#111111", 0.9, "-")], "////"),
}


def draw_case_basin(ax, geom, style, label=False):
    """Outline (and optional hatch) of the case-3 basin; with label, a 'Case-3 basin' note in the sea."""
    lines, hatch = CASE_STYLES[style]
    if hatch:
        ax.add_geometries([geom], crs=PC, facecolor="none", edgecolor="#222222", linewidth=0, hatch=hatch,
                          zorder=2.5)
    for k, (col, lw, ls) in enumerate(lines):
        ax.add_geometries([geom], crs=PC, facecolor="none", edgecolor=col, linewidth=lw, linestyle=ls,
                          zorder=3 + 0.01 * k)
    if label:
        pts = np.array(geom.exterior.coords if geom.geom_type == "Polygon" else
                       max(geom.geoms, key=lambda g: g.area).exterior.coords)
        band = pts[(pts[:, 1] > 14.8) & (pts[:, 1] < 15.6)]
        tip = band[np.argmax(band[:, 0])]
        ax.annotate("Case-3 basin", xy=(tip[0], tip[1]), xytext=(111.3, 17.6), xycoords=PC._as_mpl_transform(ax),
                    textcoords=PC._as_mpl_transform(ax), fontsize=5.8, color="#111111", ha="center", zorder=12,
                    path_effects=HALO, arrowprops=dict(arrowstyle="-", color="#111111", lw=0.6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--basin-scores", required=True)
    ap.add_argument("--basin-file", required=True)
    ap.add_argument("--geojson", required=True)
    ap.add_argument("--gshhg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--case-style", default="black", choices=sorted(CASE_STYLES))
    ap.add_argument("--case-label", action="store_true", help="label the case-3 basin in panel (a)")
    args = ap.parse_args()
    from gshhg import land as gshhg_land, covered
    coast = gshhg_land(args.gshhg, EXT)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "axes.edgecolor": "#333333"})
    th = np.load(os.path.join(args.basin_scores, "basin_thresholds.npz"))
    ids = [int(i) for i in th["ids"]]
    feats = {int(f["properties"]["HYBAS_ID"]): shape(f["geometry"])
             for f in json.load(open(args.geojson))["features"]}
    geoms = [feats[i] for i in ids]
    case_basin = [i for i, g in zip(ids, geoms) if g.contains(Point(CASE3[1], CASE3[0]))]
    assert len(case_basin) == 1, case_basin
    case_basin = case_basin[0]
    print(f"case-3 basin {case_basin}")

    crps = {ref: per_basin_crps(os.path.join(args.basin_scores, "basin_scores_per_basin.csv"), f"{ref}_daily")
            for ref in ("era5land", "gsmap")}
    fig = plt.figure(figsize=(6.5, 8.4))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.62], left=0.075, right=0.86, top=0.965, bottom=0.06,
                          wspace=0.06, hspace=0.16)
    labels = []
    for r, (ref, rname) in enumerate((("era5land", "ERA5-Land"), ("gsmap", "GSMaP"))):
        diffs = {k: {b: crps[ref]["CorrFlow"][b] - crps[ref][k][b] for b in ids} for k in ("CorrDiff", "U-Net")}
        lim = max(abs(v) for d in diffs.values() for v in d.values())
        norm = mcolors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
        cmap = plt.get_cmap("RdBu_r")
        for c, k in enumerate(("CorrDiff", "U-Net")):
            ax = fig.add_subplot(gs[r, c], projection=PC)
            ax.set_extent(EXT, crs=PC)
            ax.set_facecolor(SEA)
            ax.add_geometries(coast, crs=PC, facecolor=LAND, edgecolor="none", zorder=0.5)
            ax.add_geometries(coast, crs=PC, facecolor="none", edgecolor="#3d3d3d", linewidth=0.35, zorder=4)
            ax.add_feature(cfeature.NaturalEarthFeature("cultural", "admin_0_boundary_lines_land", "10m"),
                           facecolor="none", edgecolor="#555555", linewidth=0.45, linestyle=(0, (3, 1.6)), zorder=4)
            for a in ax.get_children():
                if isinstance(a, FeatureArtist):
                    a.set_rasterized(True)
            for b, g in zip(ids, geoms):
                ax.add_geometries([g], crs=PC, facecolor=cmap(norm(diffs[k][b])), edgecolor="#333333",
                                  linewidth=0.35, zorder=2)
            draw_case_basin(ax, feats[case_basin], args.case_style, label=args.case_label and r == 0 and c == 0)
            ax.plot(CASE3[1], CASE3[0], "*", ms=5.5, mfc="#b2182b", mec="white", mew=0.45, transform=PC, zorder=11)
            gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#888888", alpha=0.35, linestyle=(0, (4, 3)),
                              zorder=5)
            gl.top_labels = gl.right_labels = False
            gl.left_labels, gl.bottom_labels = c == 0, r == 1
            gl.xlocator = mticker.FixedLocator([104, 108, 112, 116])
            gl.ylocator = mticker.FixedLocator([8, 12, 16, 20, 24])
            gl.xlabel_style = gl.ylabel_style = {"size": 5.8, "color": "#333333"}
            for la, s in [(16.9, "Hoang Sa\n(Paracel Is.)"), (12.5, "Truong Sa\n(Spratly Is.)")]:
                labels.append(ax.text(115.2, la, s, transform=PC, fontsize=5.2, color="#555555", ha="center",
                                      va="center", zorder=12, path_effects=HALO))
            n_better = sum(v < 0 for v in diffs[k].values())
            ax.text(0, 1.015, f"({'abcd'[2 * r + c]}) CorrFlow $-$ {k}, vs {rname}", transform=ax.transAxes,
                    fontsize=7, fontweight="bold", ha="left", va="bottom")
            ax.text(0.04, 0.035, f"CorrFlow lower in {n_better} of {len(ids)} basins", transform=ax.transAxes,
                    fontsize=6, color="#222222", zorder=12, path_effects=HALO)
            print(f"  {ref} CorrFlow - {k}: lower in {n_better}/{len(ids)} basins; range "
                  f"{min(diffs[k].values()):+.4f} to {max(diffs[k].values()):+.4f} mm/day")
        pos = fig.axes[-1].get_position()
        cax = fig.add_axes([0.875, pos.y0 + 0.02, 0.013, pos.height - 0.04])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        cb.set_label(f"CRPS difference vs {rname} (mm day$^{{-1}}$)", fontsize=6.3)
        cb.ax.tick_params(labelsize=5.8, length=2, width=0.5)
        cb.outline.set_linewidth(0.5)

    z = np.load(args.basin_file, allow_pickle=True)
    keep = z["area_km2"] >= MIN_AREA_KM2
    b_idx = list(z["ids"][keep]).index(case_basin)
    days = np.arange(EVENT[0], EVENT[1] + np.timedelta64(1, "D"))
    ser = {}
    for ref, key in (("ERA5-Land", "era5land"), ("GSMaP", "gsmap")):
        d = z[f"{key}_days"].astype("datetime64[D]")
        ser[ref] = z[f"{key}_daily"][:, keep][np.searchsorted(d, days), b_idx]
        assert np.array_equal(d[np.searchsorted(d, days)], days), ref
    for name, f in (("Bilinear", "bilinear_mm"), ("U-Net", "unet_s0"), ("CorrDiff mean", "corrdiff_s0_heun50"),
                    ("CorrFlow mean", "corrflow_s0_euler1")):
        m = np.load(os.path.join(args.basin_scores, f"basin_members_{f}.npz"))
        d = m["days"].astype("datetime64[D]")
        assert int(m["ids"][b_idx]) == case_basin
        ser[name] = m["members"][np.searchsorted(d, days), :, b_idx].mean(1)
    ax = fig.add_subplot(gs[2, :])
    style = {"ERA5-Land": dict(color="#111111", lw=1.6), "GSMaP": dict(color=INK2, lw=1.1, ls="--"),
             "Bilinear": dict(color="#9a9893", lw=1.0, ls=":"), "U-Net": dict(color=INK2, lw=1.0, ls="-."),
             "CorrDiff mean": dict(color=C_DIFF, lw=1.2), "CorrFlow mean": dict(color=C_FLOW, lw=1.2)}
    x = np.arange(len(days))
    for name, st in style.items():
        ax.plot(x, ser[name], marker="o", ms=2.2, label=name, **st)
    ax.axvline(int((EVENT[2] - EVENT[0]).astype(int)), color="#b2182b", lw=0.8, ls=(0, (2, 2)))
    ax.set_xticks(x[::2])
    ax.set_xticklabels([f"{int(str(d)[8:10])} {MONTHS[int(str(d)[5:7]) - 1]}" for d in days[::2]], fontsize=5.8)
    ax.set_ylabel("Basin rainfall (mm day$^{-1}$)")
    ax.grid(True, axis="y", color="#d9d8d4", lw=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=2, fontsize=6, frameon=False, loc="upper right")
    ax.set_title(f"(e) Daily rainfall of the case-3 basin (HYBAS {case_basin}, "
                 f"{z['area_km2'][keep][b_idx]:,.0f} km$^2$), 2025", loc="left", fontsize=7,
                 fontweight="bold")
    for name in style:
        print(f"  {name:<14s} " + " ".join(f"{v:5.1f}" for v in ser[name]))
    print("islands under the island labels (must be 0):", covered(fig, labels, coast))
    fig.savefig(args.out + ".pdf", dpi=400)
    fig.savefig(args.out + ".png", dpi=300)
    print(f"wrote {args.out}.pdf")


if __name__ == "__main__":
    main()
