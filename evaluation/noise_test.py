"""Noise test: does the trained CorrFlow velocity cancel the source noise at the start, as Proposition 1 says?

On 200 random 2024 validation hours (outside 1 July - 17 November, seed 2026), with the 16
noise fields of the predictions (member k from seed k) and over land cells, in the normalized space (paper,
noise test):
    beta      slope of the velocity at t = 0 on the noise (-1: exact cancellation, 0: noise ignored),
    gamma(t)  share of the noise spread kept in the output when the update starts at t, the state built as in training,
              r_t = (1 - t) Z + t R, output r_t + (1 - t) v(r_t, t, Y), divided by 1 - t,
    G(t)      change of the output per unit change of the state, for a fixed Gaussian field delta (seed 999), eps 0.01,
at t = 0, 0.01, 0.1 and 0.5. R is the target minus the U-Net output. Networks, noise, precision (float32) and CUDA
settings are those of the predictions (sampling.Sampler). Means over hours with 95% day-block bootstrap intervals.

    python noise_test.py --run <$CORRFLOW_RUNS/corrflow_s0> --run <$CORRFLOW_RUNS/corrflow_s1> --out <dir>
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sampling import Sampler                                                    # noqa: E402
from predict import best_file                                                   # noqa: E402
from paths import hours as hour_set                                             # noqa: E402
from models import run_config                                                   # noqa: E402
from losses import unet_output                                                  # noqa: E402
from dataset import dataset_from_config                                         # noqa: E402

K = 16
T_GRID = (0.0, 0.01, 0.1, 0.5)
EPS = 0.01


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="CorrFlow run folder ($CORRFLOW_RUNS/corrflow_s<seed>)")
    ap.add_argument("--hours", type=int, default=200)
    ap.add_argument("--device", default="cuda", help="cpu only for a smoke test")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    summary, info = [], {"hours": args.hours, "members": K, "t_grid": T_GRID, "eps": EPS, "runs": {}}

    for run in args.run:
        name = os.path.basename(os.path.normpath(run))
        ckpt = best_file(run)
        cfg = run_config(ckpt)
        dataset = dataset_from_config(cfg.dataset, {"time_range": None})
        s = Sampler(ckpt, dataset, device, "euler", 1, K, cfg)
        if s.kind != "corrflow":
            raise ValueError(f"{run} is not a CorrFlow run")
        times = np.array(dataset.time(), dtype="datetime64[s]")
        zis, _ = hour_set("val", times, stride=1)
        idx = np.sort(np.random.default_rng(2026).choice(zis, size=min(args.hours, len(zis)), replace=False))
        days = times[idx].astype("datetime64[D]")
        land = torch.from_numpy(dataset.land_mask[0].numpy().astype(bool)).to(device)
        from modulus.utils.generative import StackedRandomGenerator
        noise = StackedRandomGenerator(device, torch.arange(K)).randn([K, 1, *s.shape], device=device).float()
        g = torch.Generator(device=device).manual_seed(999)
        delta = torch.randn((1, 1, *s.shape), generator=g, device=device)
        rms = lambda x: x[..., land].pow(2).mean().sqrt().item()
        mvar = lambda x: x[:, 0][:, land].var(0, unbiased=True).mean().item()
        var0 = mvar(noise)
        info["runs"][name] = {"checkpoint": ckpt, "precision": s.precision, "first_hour": str(times[idx[0]]),
                              "days": int(len(np.unique(days)))}
        print(f"{name}: {ckpt}, {len(idx)} hours on {len(np.unique(days))} days, {s.precision}", flush=True)

        rec = {"beta": [], "gamma": [], "gain": []}
        t0 = time.time()
        with torch.no_grad():
            for i, zi in enumerate(idx):
                y, x, _ = dataset[int(zi)]
                img_lr = torch.from_numpy(x)[None].to(device)
                with torch.autocast(**s.amp):
                    mu = unet_output(s.unet, img_lr)
                mu = mu.float()
                r1 = (torch.from_numpy(y)[None].to(device) - mu).expand(K, -1, -1, -1)
                cond = (torch.cat([mu, img_lr], dim=1) if s.hr_mean else img_lr).expand(K, -1, -1, -1)

                def v_at(r, t):
                    with torch.autocast(**s.amp):
                        return s.net(r, torch.full((K,), t, device=device), cond).float()

                gam, gain = [], []
                for t in T_GRID:
                    rt = (1 - t) * noise + t * r1
                    v = v_at(rt, t)
                    e = rt + (1 - t) * v
                    e_p = (rt + EPS * delta) + (1 - t) * v_at(rt + EPS * delta, t)
                    gam.append(np.sqrt(mvar(e) / var0) / (1 - t))
                    gain.append(rms(e_p - e) / (EPS * rms(delta)))
                    if t == 0.0:
                        dv, dz = v - v.mean(0), noise - noise.mean(0)
                        rec["beta"].append((dv * dz)[..., land].sum().item() / dz[..., land].pow(2).sum().item())
                rec["gamma"].append(gam)
                rec["gain"].append(gain)
                if i == 0 or (i + 1) % 50 == 0:
                    print(f"  {i + 1}/{len(idx)} hours  beta {rec['beta'][-1]:+.4f}  gamma(0) {gam[0]:.4f}  "
                          f"{(time.time() - t0) / (i + 1):.2f} s/hour", flush=True)

        arr = {q: np.array(v) for q, v in rec.items()}
        np.savez_compressed(os.path.join(args.out, f"noise_{name}.npz"), checkpoint=ckpt, hours=idx,
                            time=times[idx].astype(np.int64), t_grid=np.array(T_GRID), eps=EPS, members=K, **arr)
        ud, inv = np.unique(days, return_inverse=True)
        draws = np.random.default_rng(7).integers(0, len(ud), size=(2000, len(ud)))
        cnt = np.stack([np.bincount(d, minlength=len(ud)) for d in draws])[:, inv]
        for q, a in arr.items():
            cols = [("", a)] if a.ndim == 1 else [(f"@{t:g}", a[:, j]) for j, t in enumerate(T_GRID)]
            for suffix, col in cols:
                boot = (cnt * col).sum(1) / cnt.sum(1)
                summary.append({"model": name, "quantity": q + suffix, "mean": f"{col.mean():.6g}",
                                "ci_low": f"{np.quantile(boot, 0.025):.6g}",
                                "ci_high": f"{np.quantile(boot, 0.975):.6g}", "hours": len(col), "days": len(ud)})
        print(f"{name} done in {(time.time() - t0) / 60:.1f} min: beta {arr['beta'].mean():+.4f}, gamma "
              + ", ".join(f"{t:g}: {arr['gamma'][:, j].mean():.4f}" for j, t in enumerate(T_GRID))
              + ", G " + ", ".join(f"{t:g}: {arr['gain'][:, j].mean():.4f}" for j, t in enumerate(T_GRID)), flush=True)

    with open(os.path.join(args.out, "noise_summary.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(summary[0]))
        wr.writeheader()
        wr.writerows(summary)
    json.dump(info, open(os.path.join(args.out, "args.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
