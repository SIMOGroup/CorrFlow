"""Controlled experiment: how much of a known spread does each sampler recover?

On the 300 random 2025 hours of the step sweep (paths.hours("steps"), tag "sample"), the target residual is
synthetic, R* = s(mu) * eps* (training/synthetic_residual.py), so its conditional distribution is known: Gaussian,
mean 0, standard deviation s(mu) at every pixel. Each method draws K members of the residual in the normalised space:

    ideal           K fresh draws s(mu) * eps_k from the true distribution (the reference),
    corrflow_eulerN CorrFlow trained on the synthetic residual, N Euler steps from t = 0 (N = 1, 5, 10, 25, and
                    100 to show where more steps stop adding spread),
    corrdiff        CorrDiff trained on the synthetic residual, its main sampler (Heun 50).

The networks, noise and precision are those of the main evaluation (sampling.py: float32, member k from seed k), and
the synthetic residual is the one in the training runs' config. Scores over land pixels, and over wet land pixels
(the U-Net's rain >= 0.1 mm/hr): spread_ratio = spread / RMS of the true s (1 = the full spread), spread-skill ratio,
80% central-interval coverage, CRPS (paper estimator and fair). The ideal sampler shows the values a perfect K-member
ensemble gets.

    python synthetic_eval.py --allow-test --flow-run <$CORRFLOW_RUNS/synthetic_corrflow_s0> \
        --diff-run <$CORRFLOW_RUNS/synthetic_corrdiff_s0> --out <dir>
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sampling import Sampler                                                    # noqa: E402
from predict import best_file                                                   # noqa: E402
from scores import crps_ensemble                                                # noqa: E402
from paths import hours as hour_set                                             # noqa: E402
from models import run_config                                                   # noqa: E402
from losses import unet_output                                                  # noqa: E402
from dataset import dataset_from_config                                         # noqa: E402
from synthetic_residual import from_config as synthetic_from_config             # noqa: E402

KEYS = ("cells", "s2", "var", "se", "cover", "crps", "crps_fair")


def scores(r_true, ens, s, sel):
    """Sums over the selected pixels for one hour: true variance, member variance, squared error of the
    member mean, cells inside the 80% interval, CRPS."""
    o, e, sv = r_true[sel].astype(np.float64), ens[:, sel].astype(np.float64), s[sel].astype(np.float64)
    k = e.shape[0]
    lo, hi = np.quantile(e, [0.1, 0.9], axis=0)
    crps, crps_fair = crps_ensemble(e, o)
    return {"cells": o.size, "s2": np.sum(sv ** 2), "var": np.sum(e.var(axis=0, ddof=1)) if k > 1 else 0.0,
            "se": np.sum((e.mean(axis=0) - o) ** 2), "cover": np.sum((o >= lo) & (o <= hi)),
            "crps": np.sum(crps), "crps_fair": np.sum(crps_fair)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--flow-run", required=True, help="run folder of CorrFlow trained on the synthetic residual")
    ap.add_argument("--diff-run", required=True, help="run folder of CorrDiff trained on the synthetic residual")
    ap.add_argument("--members", type=int, default=16)
    ap.add_argument("--hours", type=int, default=0, help="0 = all 300 step-sweep hours; N = the first N, for a check")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if not args.allow_test:
        sys.exit("2025 stays closed until every checkpoint and sampler setting is fixed; then add --allow-test.")
    device = torch.device(args.device)
    K = args.members

    flow_ckpt, diff_ckpt = best_file(args.flow_run), best_file(args.diff_run)
    cfg_flow, cfg_diff = run_config(flow_ckpt), run_config(diff_ckpt)
    for key in ("scale", "floor", "corr_cells"):
        if cfg_flow.synthetic[key] != cfg_diff.synthetic[key]:
            raise ValueError(f"the two runs were trained on different synthetic residuals ({key})")
    if cfg_flow.training.io.regression_checkpoint_path != cfg_diff.training.io.regression_checkpoint_path:
        raise ValueError("the two runs were trained on different U-Nets")
    syn = synthetic_from_config(cfg_flow)
    dataset = dataset_from_config(cfg_flow.dataset, {"time_range": None})
    flows = {n: Sampler(flow_ckpt, dataset, device, "euler", n, K, cfg_flow) for n in (1, 5, 10, 25, 100)}
    diff = Sampler(diff_ckpt, dataset, device, None, None, K, cfg_diff)

    zis, tags = hour_set("steps", np.array(dataset.time(), dtype="datetime64[s]"))
    hours = zis[tags["sample"]]
    if args.hours:
        hours = hours[:args.hours]
    land = dataset.land_mask[0].numpy().astype(bool)
    wet_log = np.log1p(0.1)

    methods = ["ideal"] + [f"corrflow_euler{n}" for n in flows] + ["corrdiff"]
    per_hour = {m: {r: {k: [] for k in KEYS + ("zi",)} for r in ("land", "wet")} for m in methods}
    for h, zi in enumerate(hours):
        _, x, _ = dataset[int(zi)]
        img_lr = torch.from_numpy(x)[None].to(device)
        with torch.no_grad(), torch.autocast(**flows[1].amp):
            mu = unet_output(flows[1].unet, img_lr)
        mu = mu.float()
        g_true = torch.Generator(device=device).manual_seed(10_000_000 + int(zi))
        g_ideal = torch.Generator(device=device).manual_seed(20_000_000 + int(zi))
        r_true = syn(mu, g_true)[0, 0].cpu().numpy()
        s = syn.spread(mu)[0, 0].cpu().numpy()
        rain = syn.rain(mu)[0, 0].cpu().numpy()
        with torch.no_grad():
            members = {"ideal": syn(mu.expand(K, -1, -1, -1), g_ideal)}
            for n, f in flows.items():
                members[f"corrflow_euler{n}"] = f.residual(img_lr, mu)
            members["corrdiff"] = diff.residual(img_lr, mu)
        for m in methods:
            ens = members[m][:, 0].cpu().numpy()
            for region, sel in (("land", land), ("wet", land & (rain >= wet_log))):
                if sel.any():
                    for k, v in scores(r_true, ens, s, sel).items():
                        per_hour[m][region][k].append(v)
                    per_hour[m][region]["zi"].append(int(zi))
        if h % 100 == 0:
            print(f"{h + 1}/{len(hours)} hours", flush=True)

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for m in methods:
        for region in ("land", "wet"):
            a = {k: np.array(v, dtype=np.int64 if k == "zi" else np.float64) for k, v in per_hour[m][region].items()}
            np.savez(os.path.join(args.out, f"{m}_{region}.npz"), **a)
            n = a["cells"].sum()
            spread, true_s, rmse = np.sqrt(a["var"].sum() / n), np.sqrt(a["s2"].sum() / n), np.sqrt(a["se"].sum() / n)
            rows.append({"method": m, "pixels": region, "hours": len(a["cells"]), "members": K,
                         "spread_ratio": f"{spread / true_s:.4f}", "spread": f"{spread:.5f}", "true_s": f"{true_s:.5f}",
                         "rmse": f"{rmse:.5f}", "spread_skill": f"{spread * np.sqrt((K + 1) / K) / rmse:.4f}",
                         "coverage_80": f"{a['cover'].sum() / n:.4f}", "crps": f"{a['crps'].sum() / n:.5f}",
                         "crps_fair": f"{a['crps_fair'].sum() / n:.5f}"})
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("  ".join(f"{k} {v}" for k, v in r.items()))
    json.dump(vars(args) | {"hours_used": len(hours), "flow_checkpoint": flow_ckpt, "diff_checkpoint": diff_ckpt,
                            "synthetic": OmegaConf.to_container(cfg_flow.synthetic), "precision": diff.precision},
              open(os.path.join(args.out, "args.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
