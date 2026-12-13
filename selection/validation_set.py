"""Validation set and validation loss of every model, for choosing checkpoints.

The set is built once and is the same for every checkpoint and run: the 2024 hours outside the excluded period
(conf/vietnam_selection.yaml: 1 July to 17 November 2024, when ERA5 and ERA5-Land come from different ERA5 runs;
5,424 of 8,784 hours), with the residual and condition from one fixed U-Net. Each model is scored with its own loss
(training/losses.py) on fixed inputs: CorrFlow at t_points flow times t_k = (k + 0.5) / K, CorrDiff at `levels` noise
levels (the same quantiles of ln sigma), with noise from a generator reset to noise_seed for every checkpoint, so
checkpoints differ only by their weights. Losses are compared between checkpoints of one model, never across models.
The noise is drawn batch by batch, so batch_size also decides which noise each hour gets; it is part of the fixed
setup and stays the same for every checkpoint.
"""
import os
import sys

import numpy as np
import torch
from scipy.stats import norm

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "training")))
from losses import (P_MEAN, P_STD, unet_output, unet_error, edm_weight, corrdiff_error, corrflow_error,  # noqa: E402
                    corrdet_error)
from dataset import dataset_from_config                                                            # noqa: E402


def validation_dataset(cfg):
    """The validation dataset of a selection config: the dataset section updated by the validation section."""
    return dataset_from_config(cfg.dataset, cfg.validation)


def load_hours(dataset, hour_stride=1, exclude_period=None, batch_size=32, num_workers=4):
    """Read the kept validation hours once: target and input in the normalized space, on the CPU.

    exclude_period: (start, end), ISO dates; hours with start <= valid time < end are left out.
    Uses its own random generator, so reading never changes the training's random numbers.
    """
    idx = list(range(0, len(dataset), hour_stride))
    if exclude_period:
        start, end = (np.datetime64(x) for x in exclude_period)
        times = np.array(dataset.time(), dtype="datetime64[s]")[idx]
        idx = [h for h, t in zip(idx, times) if not (start <= t < end)]
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(dataset, idx), batch_size=batch_size, shuffle=False,
        num_workers=num_workers, generator=torch.Generator().manual_seed(0),
    )
    targets, inputs = [], []
    for img_clean, img_lr, *_ in loader:
        targets.append(img_clean.float())
        inputs.append(img_lr.float())
    return {"target": torch.cat(targets), "input": torch.cat(inputs), "hours": idx}


@torch.no_grad()
def residuals(hours, unet, device, hr_mean_conditioning, amp_dtype, enable_amp, batch_size=32,
              synthetic=None, synthetic_seed=2024):
    """The residual and condition each corrector sees, from one U-Net, on the loaded hours (CPU tensors).

    residual = target - U-Net output, or with synthetic (controlled experiment) a synthetic residual drawn with a
    generator seeded with synthetic_seed; cond = [U-Net output, input] (or the input alone).
    """
    unet.eval()
    gen = torch.Generator(device=device).manual_seed(synthetic_seed) if synthetic else None
    res, conds = [], []
    for s in range(0, hours["input"].shape[0], batch_size):
        img_clean = hours["target"][s:s + batch_size].to(device)
        img_lr = hours["input"][s:s + batch_size].to(device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=enable_amp):
            mu = unet_output(unet, img_lr)
        mu = mu.to(img_clean.dtype)
        res.append((synthetic(mu, gen) if synthetic else img_clean - mu).cpu())
        conds.append((torch.cat([mu, img_lr], dim=1) if hr_mean_conditioning else img_lr).cpu())
    return {"residual": torch.cat(res), "cond": torch.cat(conds), "hours": hours["hours"]}


def corrdiff_sigmas(levels=4):
    """CorrDiff's fixed noise levels: the (k + 0.5) / K quantiles of ln(sigma) ~ N(P_MEAN, P_STD^2)."""
    q = (np.arange(levels) + 0.5) / levels
    return np.exp(P_MEAN + P_STD * norm.ppf(q))


def _land_sum(err, land_mask):
    """Sum of a per-cell error over land cells, and the number of values summed."""
    mask = land_mask.to(err.device)
    return (err.float() * mask).sum().item(), mask.sum().item() * err.shape[0] * err.shape[1]


@torch.no_grad()
def score(kind, net, data, land_mask, device, amp_dtype, enable_amp, sel, per_point=False):
    """Validation loss of one network: the same call in training (EMA and raw weights) and in selection.

    data: for the U-Net, the loaded hours (load_hours); for a corrector, the residuals of the frozen U-Net
    (residuals). sel: the selection block of conf/vietnam_selection.yaml. Returns the loss, or with per_point
    (loss, loss at each flow time or noise level), the list empty for the U-Net and CorrDet.
    """
    net.eval()
    amp = dict(device_type="cuda", dtype=amp_dtype, enabled=enable_amp)
    bs = int(sel.batch_size)
    gen = torch.Generator(device=device).manual_seed(int(sel.noise_seed))
    if kind in ("unet", "corrdet"):
        a_key, b_key = ("target", "input") if kind == "unet" else ("residual", "cond")
        total, count = 0.0, 0.0
        for s in range(0, data[a_key].shape[0], bs):
            a, b = data[a_key][s:s + bs].to(device), data[b_key][s:s + bs].to(device)
            with torch.autocast(**amp):
                err = unet_error(net, a, b) if kind == "unet" else corrdet_error(net, a, b)
            se, cnt = _land_sum(err, land_mask)
            total, count = total + se, count + cnt
        loss, points = total / count, []
    elif kind == "corrflow":
        residual, cond = data["residual"], data["cond"]
        k_points = int(sel.t_points)
        total, count, points = 0.0, 0.0, []
        for t_k in [(k + 0.5) / k_points for k in range(k_points)]:
            p_total, p_count = 0.0, 0.0
            for s in range(0, residual.shape[0], bs):
                r1, c = residual[s:s + bs].to(device), cond[s:s + bs].to(device)
                r0 = torch.randn(r1.shape, generator=gen, device=device)
                with torch.autocast(**amp):
                    err = corrflow_error(net, r1, c, torch.full((r1.shape[0],), t_k, device=device), r0)
                se, cnt = _land_sum(err, land_mask)
                total, count, p_total, p_count = total + se, count + cnt, p_total + se, p_count + cnt
            points.append(p_total / p_count)
        loss = total / count
    elif kind == "corrdiff":
        residual, cond = data["residual"], data["cond"]
        sigmas = corrdiff_sigmas(int(sel.levels))
        total, count = 0.0, 0.0
        p_total, p_count = [0.0] * len(sigmas), [0.0] * len(sigmas)
        for s in range(0, residual.shape[0], bs):
            y, c = residual[s:s + bs].to(device), cond[s:s + bs].to(device)
            for i, sig in enumerate(sigmas):
                n = torch.randn(y.shape, generator=gen, device=device)
                sigma = torch.full([y.shape[0], 1, 1, 1], float(sig), device=device)
                with torch.autocast(**amp):
                    err = corrdiff_error(net, y, c, sigma, n)
                se, cnt = _land_sum(err, land_mask)
                w = edm_weight(float(sig))
                total, count = total + w * se, count + cnt
                p_total[i], p_count[i] = p_total[i] + w * se, p_count[i] + cnt
        loss, points = total / count, [a / b for a, b in zip(p_total, p_count)]
    else:
        raise ValueError(f"unknown model {kind!r}")
    return (loss, points) if per_point else loss
