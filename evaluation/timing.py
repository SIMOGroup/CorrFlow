"""Inference cost of every configuration in one job on one GPU: mean, spread and range of the time per hour.

The timed call is the one that makes the predictions (sampling.Sampler: the U-Net pass and the corrector, with the
precision and CUDA settings of every run), bracketed by torch.cuda.synchronize(); reading the input and writing the
output are left out. All configurations run on the same hours, for every hour in a shuffled order, so a change in
the load of the node affects all of them alike; each is warmed up first (cuDNN autotuning, lazy initialization).
The hours are validation hours: the cost does not depend on which hours they are, and 2025 stays closed.

Configurations: U-Net; CorrDet; CorrFlow Euler 1 step with 1 and 16 members, Euler 5, 10, 25, 100 and Heun 5, 10 steps
with 16 members; CorrDiff Heun 10, 25, 50, 100 steps with 16 members, 25 and 50 steps with 1 member, and CorrDiff's
published sampler with 16 members. Network evaluations per member: Euler N steps N; Heun N steps 2N - 1; plus one
U-Net pass per hour.

    python timing.py --hours 100 --out <dir>
"""
import argparse
import csv
import json
import os
import platform
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sampling import Sampler                                                    # noqa: E402
from paths import OUT, hours                                                    # noqa: E402
from predict import best_file                                                   # noqa: E402
from models import run_config                                                   # noqa: E402
from dataset import dataset_from_config                                         # noqa: E402

RUNS = os.environ.get("CORRFLOW_RUNS", "/path/to/runs")
CONFIGS = ([("unet", None, None, 1), ("corrdet", None, None, 1), ("corrflow", "euler", 1, 1)]
           + [("corrflow", "euler", n, 16) for n in (1, 5, 10, 25, 100)] + [("corrflow", "heun", n, 16) for n in (5, 10)]
           + [("corrdiff", "heun", n, 16) for n in (10, 25, 50, 100)] + [("corrdiff", "heun", n, 1) for n in (25, 50)]
           + [("corrdiff", "published", 18, 16)])


def nfe(solver, steps):
    """Network evaluations per member of the corrector."""
    if solver is None:
        return 1
    return steps if solver == "euler" else 2 * steps - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0, help="which seed's runs (the cost does not depend on it)")
    ap.add_argument("--only", default=None, help="comma-separated labels, e.g. corrflow_euler1_k16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=os.path.join(OUT, "timing"))
    args = ap.parse_args()
    device = torch.device(args.device)

    first = best_file(f"{RUNS}/unet_s0")
    dataset = dataset_from_config(run_config(first).dataset, {"time_range": None})
    samplers = []
    for kind, solver, steps, k in CONFIGS:
        label = f"{kind}" + (f"_{solver}{steps}_k{k}" if solver else "")
        if args.only and label not in args.only.split(","):
            continue
        run = f"{RUNS}/{kind}_s0" if kind == "unet" else f"{RUNS}/{kind}_s{args.seed}"
        samplers.append((label, Sampler(best_file(run), dataset, device, solver, steps, k)))
    idx, _ = hours("val", np.array(dataset.time(), dtype="datetime64[s]"), stride=1)
    idx = idx[np.linspace(0, len(idx) - 1, args.hours).round().astype(int)]
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)

    def img(zi):
        return torch.from_numpy(dataset[int(zi)][1])[None].to(device)

    x0 = img(idx[0])
    for _, s in samplers:
        for _ in range(args.warmup):
            s(x0)
    sync()
    times = {label: [] for label, _ in samplers}
    rng = np.random.default_rng(31)
    t_start = time.time()
    for n, zi in enumerate(idx):
        x = img(zi)
        for j in rng.permutation(len(samplers)):
            label, s = samplers[j]
            sync()
            t0 = time.perf_counter()
            s(x)
            sync()
            times[label].append(time.perf_counter() - t0)
        if n == 0 or (n + 1) % 20 == 0:
            print(f"{n + 1}/{len(idx)} hours  {(time.time() - t_start) / 60:.1f} min", flush=True)

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for label, s in samplers:
        a = np.array(times[label])
        rows.append({"config": label, "kind": s.kind, "solver": s.solver or "", "steps": s.steps or "",
                     "members": s.members, "nfe_per_member": nfe(s.solver, s.steps), "precision": s.precision,
                     "hours": len(a), "mean_s": f"{a.mean():.5f}", "sd_s": f"{a.std(ddof=1):.5f}",
                     "median_s": f"{np.median(a):.5f}", "p05_s": f"{np.quantile(a, 0.05):.5f}",
                     "p95_s": f"{np.quantile(a, 0.95):.5f}", "min_s": f"{a.min():.5f}", "max_s": f"{a.max():.5f}"})
        print(f"{label:<28} mean {a.mean():.4f} s  sd {a.std(ddof=1):.4f}  median {np.median(a):.4f}  "
              f"[{a.min():.4f}, {a.max():.4f}]  {s.precision}", flush=True)
    with open(os.path.join(args.out, "timing.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    np.savez_compressed(os.path.join(args.out, "timing_per_hour.npz"), hours=idx,
                        **{k: np.array(v) for k, v in times.items()})
    env = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "torch": torch.__version__,
           "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
           "cudnn_benchmark": torch.backends.cudnn.benchmark, "tf32": torch.backends.cuda.matmul.allow_tf32,
           "host": platform.node(), "hours": len(idx), "warmup_calls_per_config": args.warmup,
           "configs": {label: s.describe() for label, s in samplers}}
    json.dump(env, open(os.path.join(args.out, "timing_env.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
