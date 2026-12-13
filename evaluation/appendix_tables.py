"""LaTeX rows of the appendix tables, from the bootstrap tables, the score files and the case table (CPU, light).

Every value is read from a file; nothing is typed by hand. Written to --out, one .tex file per table:
    per_seed      MAE, CRPS, RMSE, twCRPS at tau99 (x 1e3) and spread-skill ratio of every training run, broad sample
                  and heavy-rain hours, against ERA5-Land (main_{sample,heavy}_era5land.csv)
    twcrps        twCRPS (x 1e3) at 1, tau99, 5 and 10 mm/hr, broad sample and heavy-rain hours (two-seed means)
    sq_class      contribution of each ERA5-Land class to the MSE (x 1e3; class squared error over all points, so the
                  classes add up to the MSE), broad sample, two-seed means of the per-run values (scores/test_*.npz)
    chirps        pentad basin totals against CHIRPS: MAE, CRPS, bias, twCRPS at the basins' P99 (independent.csv)
    shuffle       paired differences of daily scores, original and shuffled member aggregation (two independent.csv)
    cases         the three hourly cases (tab_case_scores.csv)
    block5        paired differences of CorrFlow with 1-day and 5-day block intervals (x 1e3), broad and heavy-rain
                  (main_{sample,heavy}_era5land.csv and *_block5.csv)
    basin_seed    daily basin CRPS and twCRPS at the basins' P99 (x 1e3) of every training run against ERA5-Land and GSMaP
                  (independent.csv, original aggregation)
    brier         Brier score (x 1e3) at 1, tau99 and 10 mm/hr, broad sample, two-seed means
    auc           ROC area from the continuous output and from the exceedance probability at 1, tau99 and 10 mm/hr,
                  two-seed means (continuous_auc.csv of continuous_auc.py), only with --auc

    python appendix_tables.py --boot <bootstrap dir> --independent <independent.csv> \
        --shuffled <independent.csv of the shuffled run> --scores <scores dir> --cases <tab_case_scores.csv> --out <dir>
"""
import argparse
import csv
import os

import numpy as np

ROWS = [("Bilinear", "bilinear_mm"), ("U-Net", "unet_s0"), ("CorrDet", "corrdet"), ("CorrDiff", "corrdiff"),
        ("CorrFlow", "corrflow")]
RUNS = [("U-Net, seed 0", "unet_s0"), ("CorrDet, seed 0", "corrdet_s0"), ("CorrDet, seed 1", "corrdet_s1"),
        ("CorrDiff, seed 0", "corrdiff_s0_heun50"), ("CorrDiff, seed 1", "corrdiff_s1_heun50"),
        ("CorrFlow, seed 0", "corrflow_s0_euler1"), ("CorrFlow, seed 1", "corrflow_s1_euler1")]
GROUPS = {"unet_s0": ["unet_s0"], "bilinear_mm": ["bilinear_mm"], "corrdet": ["corrdet_s0", "corrdet_s1"],
          "corrdiff": ["corrdiff_s0_heun50", "corrdiff_s1_heun50"],
          "corrflow": ["corrflow_s0_euler1", "corrflow_s1_euler1"]}
TAU = "3.31271"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def load(path, key=("subset", "metric", "method")):
    return {tuple(r[k] for k in key): tuple(float(r[k]) for k in ("value", "ci_low", "ci_high"))
            for r in csv.DictReader(open(path))}


def tex(s):
    return s.replace("-", "$-$").replace("+", "$+$")


def main():
    ap = argparse.ArgumentParser()
    for a in ("--boot", "--independent", "--shuffled", "--scores", "--cases", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--auc", default=None, help="continuous_auc.csv (continuous_auc.py)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    B = {}
    for sub in ("sample", "heavy"):
        B.update(load(os.path.join(args.boot, f"main_{sub}_era5land.csv")))
    files = {}

    lines = []
    for name, m in RUNS:
        v = []
        for sub in ("sample", "heavy"):
            v += [f"{B[(sub, 'MAE', m)][0]:.4f}", f"{B[(sub, 'CRPS', m)][0]:.4f}", f"{B[(sub, 'RMSE', m)][0]:.4f}",
                  f"{1e3 * B[(sub, f'twCRPS_{TAU}', m)][0]:.2f}",
                  "--" if m.startswith(("unet", "corrdet")) else f"{B[(sub, 'spread_skill', m)][0]:.2f}"]
        lines.append(f"    {name:<17s} & " + " & ".join(v) + " \\\\")
    files["per_seed"] = lines

    lines = []
    for sub, title in (("sample", "Broad sample"), ("heavy", "Heavy rain")):
        lines.append(f"    \\multicolumn{{5}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for name, m in ROWS:
            lines.append(f"    {name:<10s} & " + " & ".join(
                f"{1e3 * B[(sub, f'twCRPS_{t}', m)][0]:.2f}" for t in ("1", TAU, "5", "10")) + " \\\\")
        if sub == "sample":
            lines.append("    \\midrule")
    files["twcrps"] = lines

    lines = []
    for name, g in ROWS:
        contrib, totals = [], []
        for run in GROUPS[g]:
            z = np.load(os.path.join(args.scores, f"test_{run}.npz"))
            t = z["tag_sample"].astype(bool)
            se, n = z["int_sq_err"][t].sum(0), z["int_count"][t].sum(0)
            contrib.append(se / n.sum())
            totals.append(se.sum() / n.sum())
        c, tot = np.mean(contrib, axis=0), float(np.mean(totals))
        rmse = B[("sample", "RMSE", g)][0]
        print(f"  sq_class {g}: MSE {tot:.6f}, RMSE^2 from the bootstrap table {rmse ** 2:.6f} (two-seed mean of RMSE)")
        lines.append(f"    {name:<10s} & " + " & ".join(f"{1e3 * x:.3f}" for x in c) + f" & {1e3 * tot:.3f} \\\\")
    files["sq_class"] = lines

    I = load(args.independent)
    S = load(args.shuffled)
    lines = []
    for name, m in [("ERA5-Land", "era5land")] + ROWS:
        if ("basin_chirps_pentad", "MAE", m) not in I:
            continue
        r = [I[("basin_chirps_pentad", k, m)][0] for k in ("MAE", "CRPS", "bias", "twCRPS_p99")]
        lines.append(f"    {name:<10s} & {r[0]:.2f} & {r[1]:.2f} & {tex(f'{r[2]:+.2f}')} & {r[3]:.3f} \\\\")
    files["chirps"] = lines

    def d(t, scale, dec):
        return tex(f"{scale * t[0]:+.{dec}f}") + " {\\footnotesize[" + tex(
            f"{scale * t[1]:+.{dec}f}, {scale * t[2]:+.{dec}f}") + "]}"

    lines = []
    for ref, label in (("basin_era5land_daily", "ERA5-Land, daily"), ("basin_imerg_daily", "IMERG, daily"),
                       ("basin_gsmap_daily", "GSMaP, daily"), ("basin_chirps_pentad", "CHIRPS, pentads"),
                       ("gauge_daily", "Gauges, daily")):
        for k, klab, scale, dec in (("CRPS", "CRPS", 1, 4), ("twCRPS_p99", "twCRPS$_{99}$ ($\\times10^3$)", 1e3, 2)):
            if (ref, k, "corrflow - corrdiff") not in I:
                continue
            v = []
            for b in ("corrdiff", "unet_s0"):
                v += [d(I[(ref, k, f"corrflow - {b}")], scale, dec), d(S[(ref, k, f"corrflow - {b}")], scale, dec)]
            lines.append(f"    {label} & {klab} & " + " & ".join(v) + " \\\\")
    files["shuffle"] = lines

    rows = list(csv.DictReader(open(args.cases)))
    lines = []
    for case in dict.fromkeys(r["case"] for r in rows):
        rr = [r for r in rows if r["case"] == case]
        t = f"{int(rr[0]['time'][8:10])} {MONTHS[int(rr[0]['time'][5:7]) - 1]} 2025, {rr[0]['time'][11:16]}"
        lines.append(f"    \\multicolumn{{5}}{{l}}{{\\textit{{Case {case[-1]}, {t} UTC, ERA5-Land peak "
                     f"{float(rr[0]['peak_target']):.1f}~mm~hr$^{{-1}}$}}}} \\\\")
        for r in rr:
            sp = f"{float(r['spread_near_peak']):.3f}" if r["spread_near_peak"] else "--"
            meth = {"CorrDiff": "CorrDiff, seed 0", "CorrFlow": "CorrFlow, seed 0"}.get(
                r["method"], r["method"].replace(" seed", ", seed"))
            lines.append(f"    {meth:<16s} & {float(r['MAE']):.4f} & {float(r['CRPS']):.4f} & "
                         f"{float(r['peak_pred']):.1f} & {sp} \\\\")
    files["cases"] = lines

    B5 = {}
    for sub in ("sample", "heavy"):
        B5.update(load(os.path.join(args.boot, f"main_{sub}_era5land_block5.csv")))

    def iv(t):
        return "[" + tex(f"{1e3 * t[1]:+.2f}, {1e3 * t[2]:+.2f}") + "]"

    lines = []
    for comp, clab in (("corrflow - corrdiff", "CorrDiff"), ("corrflow - corrdet", "CorrDet"),
                       ("corrflow - unet_s0", "U-Net")):
        for k, klab in (("MAE", "MAE"), ("CRPS", "CRPS"), ("CRPS_fair", "Fair CRPS"), (f"twCRPS_{TAU}", "twCRPS$_{\\tau_{99}}$"),
                        ("RMSE", "RMSE")):
            v = []
            for sub in ("sample", "heavy"):
                a, b = B[(sub, k, comp)], B5[(sub, k, comp)]
                assert abs(a[0] - b[0]) < 1e-9
                v += [tex(f"{1e3 * a[0]:+.2f}"), iv(a), iv(b)]
            lines.append(f"    {clab} & {klab} & " + " & ".join(v) + " \\\\")
        lines.append("    \\addlinespace")
    files["block5"] = lines[:-1]

    lines = []
    for name, m in ROWS:
        lines.append(f"    {name:<10s} & " + " & ".join(
            f"{1e3 * B[('sample', f'Brier_{t}', m)][0]:.3f}" for t in ("1", TAU, "10")) + " \\\\")
    files["brier"] = lines

    lines = []
    for name, run in RUNS:
        v = []
        for ref in ("era5land", "gsmap"):
            v += [f"{I[(f'basin_{ref}_daily', 'CRPS', run)][0]:.4f}",
                  f"{1e3 * I[(f'basin_{ref}_daily', 'twCRPS_p99', run)][0]:.3f}"]
        lines.append(f"    {name:<17s} & " + " & ".join(v) + " \\\\")
    files["basin_seed"] = lines

    if args.auc:
        A = {(r["method"], r["threshold"]): (float(r["auc_continuous"]), float(r["auc_probability"]))
             for r in csv.DictReader(open(args.auc))}
        lines = []
        for name, g in ROWS:
            v = []
            for k in (0, 1):
                for t in ("1", TAU, "10"):
                    v.append(f"{np.mean([A[(run, t)][k] for run in GROUPS[g]]):.4f}")
            lines.append(f"    {name:<10s} & " + " & ".join(v) + " \\\\")
        files["auc"] = lines

    for name, ls in files.items():
        open(os.path.join(args.out, f"{name}.tex"), "w").write("\n".join(ls) + "\n")
        print(f"{name}.tex:\n" + "\n".join(ls))


if __name__ == "__main__":
    main()
