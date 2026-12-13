"""LaTeX rows of the results tables and a fact sheet of the numbers quoted in the text, from the bootstrap tables (CPU).

Every value is read from a bootstrap file (bootstrap.py, independent_bootstrap.py); nothing is typed by hand. Methods:
Bilinear (ERA5 in mm/hr, bilinear_mm), the U-Net (seed 0) and the two-seed means of CorrDet, CorrDiff (Heun 50) and
CorrFlow (one Euler step). Written to --out: one .tex file of table rows per table and facts.txt.

    python paper_tables.py --boot <bootstrap_2025 dir> --independent <independent_bootstrap dir> --out <dir>
"""
import argparse
import csv
import os

ROWS = [("Bilinear", "bilinear_mm"), ("U-Net", "unet_s0"), ("CorrDet", "corrdet"), ("CorrDiff", "corrdiff"),
        ("CorrFlow", "corrflow")]
TAU = "3.31271"


def load(path):
    out = {}
    for r in csv.DictReader(open(path)):
        out[(r["subset"], r["metric"], r["method"])] = tuple(float(r[k]) for k in ("value", "ci_low", "ci_high"))
    return out


def num(v, d=4, sign=False):
    s = f"{v:+.{d}f}" if sign else f"{v:.{d}f}"
    return s.replace("+", "$+$").replace("-", "$-$")


def ci(t, d=4):
    return "{\\footnotesize[" + f"{t[1]:.{d}f}, {t[2]:.{d}f}".replace("-", "$-$") + "]}"


def diff(t, d=4):
    return f"{num(t[0], d, True)} [{num(t[1], d, True)}, {num(t[2], d, True)}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", required=True)
    ap.add_argument("--independent", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    B = {}
    for sub in ("sample", "heavy"):
        for ref in ("era5land", "imerg", "gsmap"):
            B.update({(ref,) + k: v for k, v in load(os.path.join(args.boot, f"main_{sub}_{ref}.csv")).items()})
        B.update({("steps",) + k: v for k, v in load(os.path.join(args.boot, f"steps_{sub}.csv")).items()})
    g = lambda ref, sub, m, meth: B[(ref, sub, m, meth)]
    files, facts = {}, []

    lines = []
    for name, m in ROWS:
        v = [g("era5land", s, k, m) for s in ("sample", "heavy") for k in ("MAE", "CRPS")]
        lines.append(f"    {name:<10s} & " + " & ".join(num(x[0]) for x in v) + " \\\\")
        lines.append(f"    {'':<10s} & " + " & ".join(ci(x) for x in v) + " \\\\[3pt]")
    files["main_scores"] = lines

    lines = []
    for name, m in ROWS:
        v = []
        for s in ("sample", "heavy"):
            v += [num(g("era5land", s, "RMSE", m)[0]), num(g("era5land", s, "bias", m)[0], sign=True),
                  num(1e3 * g("era5land", s, f"twCRPS_{TAU}", m)[0], 2),
                  num(1e3 * g("era5land", s, "twCRPS_10", m)[0], 2)]
        lines.append(f"    {name:<10s} & " + " & ".join(v) + " \\\\")
    files["extra_scores"] = lines

    lines = []
    cls = ["0.1-1", f"1-{TAU}", f"{TAU}-10", "10-inf"]
    lines.append("    \\textit{Share of cells (\\%)} & " + " & ".join(
        f"\\textit{{{100 * g('era5land', 'heavy', f'frac_int_{c}', 'corrflow')[0]:.{2 if c == '10-inf' else 1}f}}}"
        for c in cls) + " & \\\\")
    lines.append("    \\midrule")
    for name, m in ROWS:
        v = [num(g("era5land", "heavy", f"MAE_int_{c}", m)[0], 3) for c in cls]
        v.append(num(g("era5land", "heavy", "bias_int_10-inf", m)[0], 3, True))
        lines.append(f"    {name:<10s} & " + " & ".join(v) + " \\\\")
    files["classes"] = lines

    lines = []
    for sub, title in (("sample", "Broad sample"), ("heavy", "Heavy rain")):
        lines.append(f"    \\multicolumn{{11}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for name, m in ROWS:
            rest = [f"{g('era5land', sub, f'AUC_{t}', m)[0]:.3f}" for t in ("1", TAU, "10")]
            rest += [f"{g('era5land', sub, 'FSS_10_n1', m)[0]:.3f}",
                     f"{g('era5land', sub, 'vgram_ratio_lag1', m)[0]:.2f}"]
            if m in ("corrdiff", "corrflow"):
                ens = [f"{g('era5land', sub, 'spread_skill', m)[0]:.2f}"] + [
                    f"{100 * g('era5land', sub, k, m)[0]:.0f}" for k in
                    ("coverage_50_wet", "coverage_80_wet", "coverage_90_wet", "coverage_80")]
            else:
                ens = ["\\multicolumn{5}{c}{}"]
            lines.append(f"    {name:<10s} & " + " & ".join(ens + rest) + " \\\\")
        if sub == "sample":
            lines.append("    \\midrule")
    files["ensemble"] = lines

    lines = []
    for name, m in [("ERA5-Land", "era5land")] + ROWS:
        if ("imerg", "sample", "MAE", m) not in B:
            print(f"WARNING: {m} not in the satellite tables, row left out")
            continue
        v = []
        for ref in ("imerg", "gsmap"):
            for s in ("sample", "heavy"):
                v += [f"{g(ref, s, 'MAE', m)[0]:.3f}", f"{g(ref, s, 'CRPS', m)[0]:.3f}"]
        lines.append(f"    {name:<10s} & " + " & ".join(v) + " \\\\")
    files["satellite"] = lines

    I = load(os.path.join(args.independent, "independent.csv"))
    lines = []
    for name, m in ROWS:
        v = [f"{I[('basin_era5land_daily', 'MAE', m)][0]:.3f}", f"{I[('basin_era5land_daily', 'CRPS', m)][0]:.3f}",
             f"{I[('basin_era5land_daily', 'twCRPS_p99', m)][0]:.4f}",
             num(I[("basin_era5land_daily", "bias", m)][0], 3, True)]
        for ref in ("imerg", "gsmap"):
            v += [f"{I[(f'basin_{ref}_daily', 'MAE', m)][0]:.2f}", f"{I[(f'basin_{ref}_daily', 'CRPS', m)][0]:.2f}"]
        lines.append(f"    {name:<10s} & " + " & ".join(v) + " \\\\")
    files["basins"] = lines

    lines = []
    for name, m in [("ERA5-Land", "era5land"), ("GSMaP", "gsmap")] + ROWS:
        h = [I[("gauge_hourly", k, m)][0] for k in ("MAE", "CRPS", f"twCRPS_{TAU}", "twCRPS_10")]
        dly = [I[("gauge_daily", k, m)][0] for k in ("MAE", "CRPS")]
        lines.append(f"    {name:<10s} & " + " & ".join(f"{x:.3f}" for x in h) + " & " +
                     " & ".join(f"{x:.2f}" for x in dly) + " \\\\")
    lines.append(f"    IMERG      & " + " & ".join(f"{I[('gauge_hourly_imerg', k, 'imerg')][0]:.3f}" for k in
                                                 ("MAE", "CRPS", f"twCRPS_{TAU}", "twCRPS_10")) + " & -- & -- \\\\")
    files["gauges"] = lines

    for sub in ("sample", "heavy"):
        for ref in ("era5land", "imerg", "gsmap"):
            for a, b in (("corrflow", "corrdiff"), ("corrflow", "corrdet"), ("corrdet", "unet_s0"),
                         ("corrflow", "unet_s0"), ("corrdiff", "unet_s0"),
                         ("corrflow_s0_euler1", "corrdiff_s0_heun50"), ("corrflow_s1_euler1", "corrdiff_s1_heun50")):
                for k in ("MAE", "CRPS", "CRPS_fair", f"twCRPS_{TAU}", "twCRPS_10", "spread_skill"):
                    key = (ref, sub, k, f"{a} - {b}")
                    if key in B:
                        facts.append(f"{ref:9s} {sub:7s} {k:15s} {a} - {b}: {diff(B[key], 5)}")
    for sub in ("sample", "heavy"):
        for a, b in (("cf5", "cf1"), ("cf5", "cd50"), ("cf1", "cd50"), ("cf100", "cf25"), ("cf100", "cd50"),
                     ("cf25", "cd50"), ("cf10", "cf5")):
            for k in ("MAE", "CRPS", f"twCRPS_{TAU}", "spread_skill", "coverage_80_wet"):
                key = ("steps", sub, k, f"{a} - {b}")
                if key in B:
                    facts.append(f"steps     {sub:7s} {k:15s} {a} - {b}: {diff(B[key], 5)}")
    for k, v in sorted(I.items()):
        if " - " in k[2]:
            facts.append(f"indep     {k[0]:22s} {k[1]:13s} {k[2]}: {diff(v, 5)}")
    for name, lines in files.items():
        open(os.path.join(args.out, f"{name}.tex"), "w").write("\n".join(lines) + "\n")
    open(os.path.join(args.out, "facts.txt"), "w").write("\n".join(facts) + "\n")
    print(f"wrote {len(files)} tables and {len(facts)} facts to {args.out}")


if __name__ == "__main__":
    main()
