"""Results figures and the performance-cost table of the revised paper, from saved scores and predictions (CPU).

    python results_figures.py --out <dir> --figures calibration tradeoff costtable spectra

calibration  Rank histograms (ranks 0-16, one y scale; all land cells; wet cells, where the ERA5 input is at least
             0.1 mm/hr) and reliability at 1, tau99 and 10 mm/hr (neighboring probabilities joined until each point has
             at least 100 cells) with the number of cells per forecast probability, on the 1,999 broad-sample hours of
             2025 (not selected by the target): CorrFlow (one Euler step) and CorrDiff (Heun 50), seed 0, one legend.
             From scores/test_<method>.npz (job 69384); checked against bootstrap_70034/main_sample_era5land.csv.
tradeoff     Spread-skill ratio and CRPS against network evaluations per member, two-seed means with the seed range:
             CorrFlow Euler 1/5/10/25/100 and Heun 5/10, CorrDiff Heun 10/25/50/100, on the 300 random and the 300
             heavy-rain hours of the step sweep (bootstrap_70034/steps_{sample,heavy}.csv).
costtable    LaTeX rows of the performance-cost table: latency from timing_69945/timing.csv (one job, every setting),
             scores of the 300 random step-sweep hours (two-seed means, bootstrap_70034/steps_sample.csv).
spectra_saved  The spectra figure redrawn from figures_70038/psd_broad2025.npz.
spectra      Radial power spectra of ERA5-Land, Bilinear (ERA5 in mm/hr), the U-Net, CorrDet, CorrDiff and CorrFlow
             (seed 0; members' spectra averaged) on the 1,999 broad-sample hours, from the saved predictions.
controlled   The controlled experiment (synthetic_eval_69725/summary.csv): share of the known spread recovered,
             80% coverage and CRPS against Euler steps for CorrFlow, with the ideal sampler as a reference line and
             CorrDiff-50 as a separate point, on wet cells (the pre-registered reading) and on all land cells (lighter).

Every drawn number that also exists in a bootstrap table is recomputed here with bootstrap.aggregate and checked against
that table (the run stops on a mismatch). Colors: reference categorical palette, slots 1-3; marker shape and line style
carry identity as well.
"""
import argparse
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                          # noqa: E402
import matplotlib.ticker as mticker                                      # noqa: E402
import numpy as np                                                       # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bootstrap import aggregate                                          # noqa: E402
from paths import DATA, OUT                                              # noqa: E402

SCORES = os.path.join(OUT, "scores")
BOOT = os.path.join(OUT, "bootstrap_70034")
TIMING = os.path.join(OUT, "timing_69945", "timing.csv")
PRED = os.path.join(OUT, "predictions")
SYNTH = os.path.join(OUT, "synthetic_eval_69725", "summary.csv")
C_FLOW, C_DIFF, C_DET = "#2a78d6", "#eb6834", "#1baf7a"                  # palette slots 1-3
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({
    "pdf.fonttype": 42, "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.8,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.dpi": 300,
})
TEXTWIDTH = 6.5                                                          # inches (468 pt, elsarticle 3p)


def table(name, subset):
    """{(metric, method): (value, seed_min, seed_max)} of one bootstrap table and subset."""
    rows = csv.DictReader(open(os.path.join(BOOT, name)))
    return {(r["metric"], r["method"]): (float(r["value"]), float(r["seed_min"] or "nan"),
                                         float(r["seed_max"] or "nan"))
            for r in rows if r["subset"] == subset}


def scores(method):
    z = dict(np.load(os.path.join(SCORES, f"test_{method}.npz")))
    z["_k"] = z["rank_all"].shape[1] - 1
    return z


def check(name, mine, theirs, tol=1e-5):            # tables keep 6 significant digits
    if abs(mine - theirs) > tol * max(1.0, abs(theirs)):
        raise SystemExit(f"MISMATCH {name}: figure {mine!r} vs table {theirs!r}")
    print(f"  ok {name}: {mine:.6g}")


def panel_title(ax, s, title):                       # "(a) Title" in bold, as in the other figures
    ax.set_title(f"({s}) {title}", loc="left", fontweight="bold")


MIN_CELLS = 100


def pooled(p, n, hits):
    """Reliability points; neighboring probabilities are joined until each point has at least MIN_CELLS cells.

    A joined point sits at the cell-weighted mean probability. Points with too few cells even after joining (a short
    run at the end of the range) are joined to the previous point."""
    groups, cur = [], []
    for k in range(len(p)):
        cur.append(k)
        if n[cur].sum() >= MIN_CELLS:
            groups.append(cur)
            cur = []
    if cur:
        if groups:
            groups[-1] += cur
        else:
            groups.append(cur)
    pp = np.array([np.sum(p[g] * n[g]) / max(n[g].sum(), 1) for g in groups])
    ff = np.array([hits[g].sum() / max(n[g].sum(), 1) for g in groups])
    return pp, ff


SHOW = (("corrdiff_s0_heun50", "CorrDiff (50 Heun steps)", C_DIFF, "o"),
        ("corrflow_s0_euler1", "CorrFlow (one Euler step)", C_FLOW, "s"))


def calibration(out):
    tab = table("main_sample_era5land.csv", "sample")
    runs = {m: scores(m) for m in ("corrdiff_s0_heun50", "corrdiff_s1_heun50", "corrflow_s0_euler1",
                                   "corrflow_s1_euler1")}
    w = {m: z["tag_sample"].astype(float) for m, z in runs.items()}
    print("calibration: checks against main_sample_era5land.csv")
    agg = {m: aggregate(z, w[m]) for m, z in runs.items()}
    for m in runs:
        for key in ("delta_rank", "delta_rank_wet", "coverage_50_wet", "coverage_80_wet", "coverage_90_wet",
                    "spread_skill"):
            check(f"{m} {key}", agg[m][key], tab[(key, m)][0])
    print(f"  broad-sample hours: {int(runs['corrflow_s0_euler1']['tag_sample'].sum())}")

    fig = plt.figure(figsize=(TEXTWIDTH, 5.1))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.25], hspace=0.55, wspace=0.42, left=0.08, right=0.99, top=0.9,
                          bottom=0.08)
    top = gs[0, :].subgridspec(1, 2, wspace=0.25)
    axr = []
    for j, (key, title) in enumerate((("rank_all", "Rank, all land cells"), ("rank_wet", "Rank, wet cells"))):
        ax = fig.add_subplot(top[0, j])
        ranks = np.arange(17)
        for i, (m, lab, col, _) in enumerate(SHOW):
            cnt = (runs[m][key] * w[m][:, None]).sum(0)
            ax.bar(ranks + (i - 0.5) * 0.42, cnt / cnt.sum(), width=0.40, color=col, edgecolor="white",
                   linewidth=0.3, label=lab)
            print(f"  {m} {key}: lowest rank {cnt[0] / cnt.sum():.3f}, highest {cnt[-1] / cnt.sum():.3f}")
        ax.axhline(1 / 17, color=INK2, lw=0.8, ls="--", label="Flat (calibrated)")
        ax.set_xticks([0, 4, 8, 12, 16])
        ax.set_xlabel("Rank of ERA5-Land among 16 members")
        ax.set_ylabel("Frequency")
        ax.yaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        panel_title(ax, "ab"[j], title)
        axr.append(ax)
    top_r = max(a.get_ylim()[1] for a in axr)
    for a in axr:
        a.set_ylim(0, top_r)
    thr = runs["corrflow_s0_euler1"]["reliability_thresholds"]
    axns = []
    for j, ti in enumerate((1, 2, 3)):
        sub = gs[1, j].subgridspec(2, 1, height_ratios=[3, 1], hspace=0.08)
        ax, axn = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
        for i, (m, lab, col, mk) in enumerate(SHOW):
            rel = (runs[m]["reliability"] * w[m][:, None, None, None]).sum(0)[ti]
            n, hits = rel[:, 0], rel[:, 1]
            p = np.arange(17) / 16
            pp, ff = pooled(p, n, hits)
            ax.plot(pp, ff, color=col, marker=mk, ms=3, lw=1.0)
            axn.bar(p + (i - 0.5) * 0.026, n, width=0.025, color=col, edgecolor="none")
            print(f"  reliability {thr[ti]:.2f} mm/hr {m}: share at p=0 {n[0] / n.sum():.4f}, "
                  f"p=1 {n[-1] / n.sum():.5f}, bins with < {MIN_CELLS} cells {int((n < MIN_CELLS).sum())}, "
                  f"points drawn {len(pp)}: " + ", ".join(f"{a:.2f}:{b:.2f}" for a, b in zip(pp, ff)))
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel("ERA5-Land frequency")
        ax.set_xticklabels([])
        ax.yaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        axn.set_yscale("log")
        axn.set_xlim(-0.03, 1.03)
        axn.set_xlabel("Forecast probability")
        axn.set_ylabel("Cell-hours", fontsize=6.5)
        axns.append(axn)
        panel_title(ax, "cde"[j], f"Reliability, {thr[ti]:.3g} mm hr$^{{-1}}$")
    top_y = 10 ** np.ceil(np.log10(max(a.get_ylim()[1] for a in axns)))
    for a in axns:
        a.set_ylim(10, top_y)
        a.yaxis.set_major_locator(mticker.FixedLocator([1e3, 1e5, 1e7]))
        a.yaxis.set_minor_locator(mticker.NullLocator())
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"calibration.{ext}"))
    plt.close(fig)
    print(f"  wrote {out}/calibration.pdf")


STEPS = {  # group in the bootstrap tables: (label, network evaluations per member)
    "flow_euler": [("cf1", 1), ("cf5", 5), ("cf10", 10), ("cf25", 25), ("cf100", 100)],
    "flow_heun": [("cfh5", 9), ("cfh10", 19)],
    "diff": [("cd10", 19), ("cd25", 49), ("cd50", 99), ("cd100", 199)],
}


def tradeoff(out):
    tabs = {"sample": (table("steps_sample.csv", "sample"), "300 random hours"),
            "heavy": (table("steps_heavy.csv", "heavy"), "300 heavy-rain hours")}
    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 4.5), sharex=True)
    fig.subplots_adjust(left=0.115, right=0.99, top=0.9, bottom=0.11, hspace=0.18, wspace=0.32)
    style = {"flow_euler": dict(color=C_FLOW, marker="s", ls="-", label="CorrFlow, Euler"),
             "flow_heun": dict(color=C_FLOW, marker="^", ls="none", mfc="white", label="CorrFlow, Heun"),
             "diff": dict(color=C_DIFF, marker="o", ls="-", label="CorrDiff, Heun")}
    print("tradeoff: two-seed means (bars: seed range)")
    for j, sub in enumerate(("sample", "heavy")):
        tab, title = tabs[sub]
        for i, (metric, ylab) in enumerate((("spread_skill", "Spread-skill ratio"),
                                            ("CRPS", "CRPS (mm hr$^{-1}$)"))):
            ax = axes[i, j]
            if metric == "spread_skill":
                ax.axhline(1, color=INK2, lw=0.8, ls=":")
            for key, pts in STEPS.items():
                x = np.array([n for _, n in pts], float)
                v = np.array([tab[(metric, g)] for g, _ in pts])
                ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], lw=1.1, ms=3.6, capsize=1.5,
                            elinewidth=0.7, **style[key])
                if i == 0:
                    print(f"  [{sub}] {key}: " + ", ".join(
                        f"nfe {n}: SSR {tab[('spread_skill', g)][0]:.3f} CRPS {tab[('CRPS', g)][0]:.4f} "
                        f"MAE {tab[('MAE', g)][0]:.4f}" for g, n in pts))
                if i == 0 and key in ("flow_euler", "diff"):
                    for xx, yy, (g, _) in zip(x, v[:, 0], pts):
                        ax.annotate(g.lstrip("cfdh"), (xx, yy), textcoords="offset points",
                                    xytext=(0, -10 if key == "flow_euler" else 5), ha="center", fontsize=6,
                                    color=INK2)
            ax.set_xscale("log")
            ax.set_xticks([1, 3, 10, 30, 100, 200])
            ax.set_xticklabels(["1", "3", "10", "30", "100", "200"])
            ax.set_ylabel(ylab)
            ax.yaxis.grid(True, color=GRID, lw=0.5)
            ax.set_axisbelow(True)
            if i == 1:
                ax.set_xlabel("Network evaluations per member (labels: steps)")
            panel_title(ax, "abcd"[2 * i + j], title)
    axes[0, 0].set_ylim(0, 1.2)
    axes[0, 1].set_ylim(0, 1.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"tradeoff.{ext}"))
    plt.close(fig)
    print(f"  wrote {out}/tradeoff.pdf")


def costtable(out):
    tim = {r["config"]: r for r in csv.DictReader(open(TIMING))}
    tab = table("steps_sample.csv", "sample")
    base = float(tim["corrflow_euler1_k16"]["mean_s"])
    rows = [("U-Net", "--", "--", "unet", None), ("CorrDet", "--", "--", "corrdet", None),
            ("CorrFlow", "Euler", "1", "corrflow_euler1_k1", None)]
    rows += [("CorrFlow", "Euler", str(n), f"corrflow_euler{n}_k16", f"cf{n}") for n in (1, 5, 10, 25, 100)]
    rows += [("CorrFlow", "Heun", str(n), f"corrflow_heun{n}_k16", f"cfh{n}") for n in (5, 10)]
    rows += [("CorrDiff", "Heun", str(n), f"corrdiff_heun{n}_k1", None) for n in (25, 50)]
    rows += [("CorrDiff", "Heun", str(n), f"corrdiff_heun{n}_k16", f"cd{n}") for n in (10, 25, 50, 100)]
    lines = []
    for model, solver, steps, cfg, g in rows:
        t = tim[cfg]
        mean, sd = float(t["mean_s"]), float(t["sd_s"])
        ratio = f"{mean / base:.1f}" if t["members"] == "16" else "--"
        if g:
            perf = (f"{tab[('MAE', g)][0]:.4f} & {tab[('CRPS', g)][0]:.4f} & {tab[('bias', g)][0]:+.4f}"
                    .replace("+", "$+$").replace("-0.", "$-$0.")
                    + f" & {tab[('spread_skill', g)][0]:.2f} & {tab[('coverage_80_wet', g)][0]:.2f}")
        else:
            perf = "-- & -- & -- & -- & --"
        lines.append(f"    {model:<9s} & {solver:<5s} & {steps:>3s} & {t['nfe_per_member']:>3s} & "
                     f"{t['members']:>2s} & {mean:.3f} ({sd:.3f}) & {ratio} & {perf} \\\\")
    s = "\n".join(lines)
    open(os.path.join(out, "costtable_rows.tex"), "w").write(s + "\n")
    print("costtable rows:\n" + s)
    cd50 = float(tim["corrdiff_heun50_k16"]["mean_s"])
    print(f"  timing hours: {tim['corrflow_euler1_k16']['hours']}; CorrDiff-50 / CorrFlow-1 {cd50 / base:.2f}; "
          f"CorrDiff-50 / CorrFlow-5 {cd50 / float(tim['corrflow_euler5_k16']['mean_s']):.2f}")


def az_psd_ref(field, dx_km=11.1):
    """The radial spectrum written plainly (reference for the faster RadialPSD)."""
    H, W = field.shape
    fill = float(np.nanmean(field))
    f = np.where(np.isnan(field), fill, field)
    f = f - float(f.mean())
    win = np.hanning(H)[:, None] * np.hanning(W)[None, :]
    f = f * win
    F = np.fft.fftshift(np.fft.fft2(f))
    psd = np.abs(F) ** 2 / float(np.sum(win ** 2))
    fx = np.fft.fftshift(np.fft.fftfreq(W, d=dx_km))
    fy = np.fft.fftshift(np.fft.fftfreq(H, d=dx_km))
    FX, FY = np.meshgrid(fx, fy)
    Rr = np.sqrt(FX ** 2 + FY ** 2)
    mf = min(np.abs(fx).max(), np.abs(fy).max())
    bins = np.linspace(0, mf, min(H, W) // 2)
    psd_r = np.array([psd[(Rr >= bins[i]) & (Rr < bins[i + 1])].mean()
                      if ((Rr >= bins[i]) & (Rr < bins[i + 1])).any() else 0.0 for i in range(len(bins) - 1)])
    return 0.5 * (bins[:-1] + bins[1:]), psd_r


class RadialPSD:
    """Same result as az_psd_ref, with the radial bins computed once."""

    def __init__(self, H, W, dx_km=11.1):
        fx = np.fft.fftshift(np.fft.fftfreq(W, d=dx_km))
        fy = np.fft.fftshift(np.fft.fftfreq(H, d=dx_km))
        FX, FY = np.meshgrid(fx, fy)
        Rr = np.sqrt(FX ** 2 + FY ** 2)
        mf = min(np.abs(fx).max(), np.abs(fy).max())
        bins = np.linspace(0, mf, min(H, W) // 2)
        idx = np.digitize(Rr, bins) - 1                       # bins[i] <= R < bins[i + 1]
        self.nb = len(bins) - 1
        self.valid = (idx >= 0) & (idx < self.nb)
        self.idx = idx[self.valid]
        self.count = np.bincount(self.idx, minlength=self.nb)
        self.win = np.hanning(H)[:, None] * np.hanning(W)[None, :]
        self.norm = float(np.sum(self.win ** 2))
        self.freq = 0.5 * (bins[:-1] + bins[1:])

    def __call__(self, field):
        fill = float(np.nanmean(field))
        f = np.where(np.isnan(field), fill, field)
        f = (f - float(f.mean())) * self.win
        psd = np.abs(np.fft.fftshift(np.fft.fft2(f))) ** 2 / self.norm
        tot = np.bincount(self.idx, weights=psd[self.valid], minlength=self.nb)
        return np.where(self.count > 0, tot / np.maximum(self.count, 1), 0.0)


SPECTRA = {"U-Net": "unet_s0", "CorrDet": "corrdet_s0", "CorrDiff": "corrdiff_s0_heun50",
           "CorrFlow": "corrflow_s0_euler1"}


def spectra(out):
    import xarray as xr
    from era5 import era5_bilinear_mm
    from paths import hours
    ds = xr.open_dataset(DATA, engine="zarr", chunks=None)
    land = ~np.isnan(ds["tp"].isel(time=0).values)
    H, W = land.shape
    psd = RadialPSD(H, W)
    zis, tags = hours("test", ds["time"].values)
    zis = zis[tags["sample"]]
    times = ds["time"].values[zis]
    names = ["ERA5-Land", "Bilinear"] + list(SPECTRA)
    acc = {n: np.zeros(psd.nb) for n in names}
    for j, (zi, t) in enumerate(zip(zis, times)):
        fields = {"ERA5-Land": np.where(land, np.expm1(ds["tp"].isel(time=int(zi)).values), np.nan),
                  "Bilinear": np.where(land, era5_bilinear_mm(t), np.nan)}
        members = {n: np.load(os.path.join(PRED, f, "2025", f"{zi}.npz"))["mm"] for n, f in SPECTRA.items()}
        if j == 0:                                            # the faster binning equals the plain one
            for n, f in list(fields.items()) + [(n, m[0]) for n, m in members.items()]:
                assert np.allclose(psd(f), az_psd_ref(f)[1], rtol=1e-10, atol=0), n
                assert np.array_equal(np.isnan(f), ~land), n
            print("spectra: RadialPSD equals the plain spectrum on every field type; every field has the land mask")
        for n, f in fields.items():
            acc[n] += psd(f)
        for n, m in members.items():
            acc[n] += np.mean([psd(x) for x in m], axis=0)
        if (j + 1) % 500 == 0:
            print(f"  {j + 1}/{len(zis)} hours", flush=True)
    mean = {n: acc[n] / len(zis) for n in names}
    np.savez(os.path.join(out, "psd_broad2025.npz"), freq=psd.freq, n_hours=len(zis),
             **{n.replace("-", "_"): v for n, v in mean.items()})
    f = psd.freq
    hi = f > f.max() / 2                                      # wavelengths of about 22-44 km
    mid = (f > f.max() / 8) & (f <= f.max() / 2)              # about 44-180 km
    for n in names[1:]:
        r = mean[n] / mean["ERA5-Land"]
        print(f"  {n:<9s} power / ERA5-Land: 44-180 km {np.mean(r[mid]):.3f}, 22-44 km {np.mean(r[hi]):.3f}, "
              f"smallest bin {r[-1]:.3f}, lowest {r.min():.3f}")
    draw_spectra(out, f, mean, "spectra", "#f8dc75")
    print(f"  ({len(zis)} hours)")


def spectra_saved(out):
    """The spectra figure redrawn from the spectra that spectra() saved (job 70038), without recomputing them."""
    z = np.load(os.path.join(OUT, "figures_70038", "psd_broad2025.npz"))
    names = ["ERA5-Land", "Bilinear"] + list(SPECTRA)
    mean = {n: z[n.replace("-", "_")] for n in names}
    print(f"spectra_saved: figures_70038/psd_broad2025.npz, {int(z['n_hours'])} hours")
    draw_spectra(out, z["freq"], mean, "spectra", "#f8dc75")


def draw_spectra(out, f, mean, name, band):
    """ERA5-Land as a wide band under the model curves (and the same band at 1 in the ratio panel)."""
    style = {"Bilinear": dict(color="#9a9893", lw=1.2, ls="--"), "U-Net": dict(color=INK2, lw=1.2, ls="-."),
             "CorrDet": dict(color=C_DET, lw=1.2, ls="-"), "CorrDiff": dict(color=C_DIFF, lw=1.2, ls="-"),
             "CorrFlow": dict(color=C_FLOW, lw=1.2, ls="-")}
    ref = dict(color=band, lw=5, solid_capstyle="butt", zorder=1)
    fig, (ax, axr) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.9), gridspec_kw={"width_ratios": [1, 1.7]})
    fig.subplots_adjust(left=0.09, right=0.99, top=0.8, bottom=0.16, wspace=0.28)
    wl = 1 / f
    ax.loglog(wl, mean["ERA5-Land"], label="ERA5-Land", **ref)
    axr.semilogx(wl, np.ones_like(wl), **ref)
    for n, st in style.items():
        ax.loglog(wl, mean[n], label=n, zorder=2, **st)
        axr.semilogx(wl, mean[n] / mean["ERA5-Land"], zorder=2, **st)
    for a in (ax, axr):
        a.invert_xaxis()
        a.set_xlabel("Wavelength (km)")
        a.grid(True, which="major", color=GRID, lw=0.5)
        a.set_axisbelow(True)
    ax.set_ylabel("Power spectral density")
    axr.set_ylabel("Ratio to ERA5-Land")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0))
    panel_title(ax, "a", "Radial power spectrum")
    panel_title(axr, "b", "Power relative to ERA5-Land")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  wrote {out}/{name}.pdf")


CD_X = 400                                                               # x position of the CorrDiff point


def controlled(out):
    rows = {(r["method"], r["pixels"]): r for r in csv.DictReader(open(SYNTH))}
    steps = [1, 5, 10, 25, 100]
    fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.35))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.8, bottom=0.2, wspace=0.38)
    panels = (("spread_ratio", "Spread recovered (fraction)"), ("coverage_80", "80% interval coverage"),
              ("crps", "CRPS (normalized space)"))
    print("controlled: wet cells (all land cells)")
    for j, (key, ylab) in enumerate(panels):
        ax = axes[j]
        for pix, alpha, lw in (("land", 0.4, 0.9), ("wet", 1.0, 1.3)):
            y = [float(rows[(f"corrflow_euler{n}", pix)][key]) for n in steps]
            ax.plot(steps, y, color=C_FLOW, marker="s", ms=3.4, lw=lw, alpha=alpha,
                    label="CorrFlow, Euler (" + ("wet cells" if pix == "wet" else "all land cells") + ")")
            ax.axhline(float(rows[("ideal", pix)][key]), color=INK, ls="--", lw=0.9 if pix == "wet" else 0.6,
                       alpha=alpha, label="Ideal ensemble" if pix == "wet" else None, zorder=1)
            ax.plot([CD_X], [float(rows[("corrdiff", pix)][key])], color=C_DIFF, marker="o", ms=4.2, ls="none",
                    alpha=alpha, label="CorrDiff, 50 Heun steps" if pix == "wet" else None, zorder=3)
        print(f"  {key}: " + ", ".join(f"{n} steps {float(rows[(f'corrflow_euler{n}', 'wet')][key]):.3f} "
                                       f"({float(rows[(f'corrflow_euler{n}', 'land')][key]):.3f})" for n in steps)
              + f"; ideal {float(rows[('ideal', 'wet')][key]):.3f}, "
              f"CorrDiff {float(rows[('corrdiff', 'wet')][key]):.3f}")
        ax.set_xscale("log")
        ax.set_xticks(steps + [CD_X])
        ax.set_xticklabels([str(n) for n in steps] + ["CorrDiff"])
        ax.axvline(np.sqrt(100 * CD_X), color=GRID, lw=0.6)
        ax.set_xlabel("Euler steps of CorrFlow")
        ax.set_ylabel(ylab)
        ax.yaxis.grid(True, color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        panel_title(ax, "abc"[j], ylab.split(" (")[0])
    axes[0].set_ylim(0, 1.08)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), fontsize=6.3)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"controlled.{ext}"))
    plt.close(fig)
    print(f"  wrote {out}/controlled.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--figures", nargs="+", choices=["calibration", "tradeoff", "costtable", "spectra", "spectra_saved",
                                                    "controlled"],
                    default=["calibration", "tradeoff", "costtable"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for f in args.figures:
        globals()[f](args.out)


if __name__ == "__main__":
    main()
