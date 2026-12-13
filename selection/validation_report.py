"""The one choice and the checks made on the 2024 validation hours before 2025 is opened.

1. CorrDiff's main sampler: Heun 50 stays unless Heun 100 or CorrDiff's published sampler has a validation CRPS
   lower by more than 1% (mean over the validation hours of both seeds).
2. CRPS of every 1 M checkpoint and of best/ of every corrector run: reported, it does not change the choice.
3. Precision: every model in bfloat16 against float32 on the first 24 validation hours; bfloat16 stays unless a
   model's CRPS changes by more than 1%.

Reads the score files of evaluation/score_sets.py (<scores>/val_<name>.npz, one per prediction folder of
evaluation/predict.py: <name>_bf16 in bfloat16, <name> in float32) and, for 3, the predictions. Writes report.json and
report.md to --out. (The first run, job 69141 at dev 906a28d, named them <name> and <name>_fp32.)

    python selection/validation_report.py --predictions <dir> --scores <dir> --out <dir>
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

RUNS = os.environ.get("CORRFLOW_RUNS", "/path/to/runs")
CORRECTORS = {"corrflow": "euler1", "corrdiff": "heun50", "corrdet": ""}
PRECISION = ["unet_s0", "corrdet_s0", "corrflow_s0_euler1", "corrdiff_s0_heun50"]
LIMIT = 0.01


def load(scores, name):
    return dict(np.load(os.path.join(scores, f"val_{name}.npz"), allow_pickle=True))


def summary(z, keep=None):
    m = np.ones(len(z["zi"]), bool) if keep is None else np.isin(z["zi"], keep)
    return {"hours": int(m.sum()), "crps": float(z["crps"][m].mean()), "mae": float(z["mae"][m].mean()),
            "spread": float(np.sqrt(z["ens_var"][m].mean()))}


def val_loss_at(run, samples):
    with open(os.path.join(RUNS, run, "val_history.csv")) as fh:
        for row in csv.DictReader(fh):
            if int(row["samples"]) == samples:
                return float(row["val_loss"])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    report, md = {}, ["# Validation report", ""]

    rows, means = [], {}
    for setting in ("heun50", "heun100", "published18"):
        per_seed = [summary(load(args.scores, f"corrdiff_s{s}_{setting}_bf16")) for s in (0, 1)]
        means[setting] = float(np.mean([p["crps"] for p in per_seed]))
        rows.append({"setting": setting, "crps_s0": per_seed[0]["crps"], "crps_s1": per_seed[1]["crps"],
                     "crps_mean": means[setting], "change_vs_heun50": means[setting] / means["heun50"] - 1})
    better = [r for r in rows[1:] if r["change_vs_heun50"] < -LIMIT]
    choice = min(better, key=lambda r: r["crps_mean"])["setting"] if better else "heun50"
    report["corrdiff_sampler"] = {"rows": rows, "choice": choice, "rule": f"lower CRPS than heun50 by more than "
                                  f"{LIMIT:.0%}, mean of both seeds"}
    md += ["## 1. CorrDiff's main sampler", "", "| Setting | CRPS s0 | CRPS s1 | Mean | vs Heun 50 |", "|---|---|---|---|---|"]
    md += [f"| {r['setting']} | {r['crps_s0']:.5f} | {r['crps_s1']:.5f} | {r['crps_mean']:.5f} | "
           f"{r['change_vs_heun50']:+.2%} |" for r in rows]
    md += ["", f"**Choice: {choice}**", ""]

    report["checkpoints"] = {}
    md += ["## 2. CRPS of the 1 M checkpoints (reported only)", ""]
    for kind, setting in CORRECTORS.items():
        for seed in (0, 1):
            run = f"{kind}_s{seed}"
            base = f"{run}_{setting}" if setting else run
            bf = "_bf16"
            best = os.path.basename(glob.glob(os.path.join(RUNS, run, "best", "*.ema.*.pt"))[0]).split(".")[-2]
            rows = []
            for f in sorted(glob.glob(os.path.join(args.scores, f"val_{base}_*{bf}.npz"))):
                n = re.fullmatch(rf"val_{re.escape(base)}_(\d+){bf}\.npz", os.path.basename(f))
                if n:
                    s = int(n.group(1))
                    rows.append({"samples": s, **summary(load(args.scores, f"{base}_{s}{bf}")),
                                 "val_loss": val_loss_at(run, s), "best": False})
            rows.append({"samples": int(best), **summary(load(args.scores, base + bf)),
                         "val_loss": val_loss_at(run, int(best)), "best": True})
            rows.sort(key=lambda r: r["samples"])
            low = min(rows, key=lambda r: r["crps"])
            report["checkpoints"][run] = {"rows": rows, "lowest_crps_at": low["samples"]}
            md += [f"**{run}** (best/ at {int(best) / 1e6:.2f} M; lowest CRPS at {low['samples'] / 1e6:.2f} M)", "",
                   "| Samples | Val loss | CRPS | MAE | Spread |", "|---|---|---|---|---|"]
            md += [f"| {r['samples'] / 1e6:.2f} M{' (best/)' if r['best'] else ''} | "
                   f"{r['val_loss'] if r['val_loss'] is None else format(r['val_loss'], '.6f')} | {r['crps']:.5f} | "
                   f"{r['mae']:.5f} | {r['spread']:.5f} |" for r in rows]
            md += [""]

    rows = []
    for name in PRECISION:
        z32 = load(args.scores, name)
        keep = z32["zi"]
        a, b = summary(load(args.scores, f"{name}_bf16"), keep), summary(z32)
        diffs = []
        for zi in keep:
            x = np.load(os.path.join(args.predictions, f"{name}_bf16", "val", f"{zi}.npz"))["mm"]
            y = np.load(os.path.join(args.predictions, name, "val", f"{zi}.npz"))["mm"]
            diffs.append(np.abs(x - y)[:, ~np.isnan(x[0])])
        d = np.concatenate([v.ravel() for v in diffs])
        rows.append({"model": name, "hours": len(keep), "crps_bf16": a["crps"], "crps_fp32": b["crps"],
                     "crps_change": a["crps"] / b["crps"] - 1, "mae_bf16": a["mae"], "spread_bf16": a["spread"],
                     "mean_abs_field_diff": float(d.mean()), "p99_abs_field_diff": float(np.quantile(d, 0.99)),
                     "max_abs_field_diff": float(d.max())})
    keep_bf16 = all(abs(r["crps_change"]) <= LIMIT for r in rows)
    report["precision"] = {"rows": rows, "keep_bfloat16": keep_bf16,
                           "rule": f"bfloat16 stays unless a model's CRPS changes by more than {LIMIT:.0%}"}
    md += ["## 3. bfloat16 against float32", "",
           "| Model | Hours | CRPS bf16 | CRPS fp32 | Change | MAE | Spread | Mean abs diff | p99 abs diff | Max |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {r['model']} | {r['hours']} | {r['crps_bf16']:.5f} | {r['crps_fp32']:.5f} | {r['crps_change']:+.3%} | "
           f"{r['mae_bf16']:.5f} | {r['spread_bf16']:.5f} | {r['mean_abs_field_diff']:.2e} | "
           f"{r['p99_abs_field_diff']:.2e} | {r['max_abs_field_diff']:.2e} |" for r in rows]
    md += ["", f"**bfloat16 {'stays' if keep_bf16 else 'is replaced by float32'}** (fields in mm/hr)", ""]

    os.makedirs(args.out, exist_ok=True)
    json.dump(report, open(os.path.join(args.out, "report.json"), "w"), indent=2)
    open(os.path.join(args.out, "report.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
