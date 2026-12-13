"""Synthetic residual with a known spread, for the controlled experiment.

The target is replaced by X = mu + s(mu) * eps, so the residual a corrector learns is R = s(mu) * eps:

    mu    the U-Net output in the normalised training space,
    eps   a Gaussian random field, mean 0 and variance 1 at every pixel, drawn fresh every time; white noise
          smoothed with a Gaussian kernel of corr_cells grid cells (0.1 degree each), so rain-cell-sized blobs,
    s(mu) = scale * (floor + max(mu * std + mean, 0)), with mean and std the output normalisation, so the
          spread grows with the U-Net's rain in log(1 + mm/hr) and is scale * floor where it is dry.

The true conditional distribution is known exactly: R given the conditioning is Gaussian with mean 0 and
standard deviation s(mu) at every pixel. scale is set so that s matches the real residual's spread on wet
land cells (evaluation/synthetic_calibration.py).
"""
import json
import math

import torch
import torch.nn.functional as F


class SyntheticResidual:
    def __init__(self, scale, floor, corr_cells, stats_path):
        st = json.load(open(stats_path))["output"]["tp"]
        self.mean, self.std = float(st["mean"]), float(st["std"]) + 1e-6
        self.scale, self.floor = float(scale), float(floor)
        half = int(math.ceil(4 * corr_cells))
        x = torch.arange(-half, half + 1, dtype=torch.float32)
        k = torch.exp(-0.5 * (x / corr_cells) ** 2)
        self.kernel = k / k.pow(2).sum().sqrt()
        self.half = half

    def rain(self, mu):
        """The U-Net's rain in log(1 + mm/hr), from its normalised output."""
        return (mu * self.std + self.mean).clamp(min=0)

    def spread(self, mu):
        """True standard deviation of the residual at every pixel."""
        return self.scale * (self.floor + self.rain(mu))

    def noise(self, shape, device, generator=None):
        """Unit-variance Gaussian random field: white noise on a padded grid, smoothed, cropped."""
        B, C, H, W = shape
        h = self.half
        z = torch.randn((B * C, 1, H + 2 * h, W + 2 * h), generator=generator, device=device)
        k = self.kernel.to(device)
        z = F.conv2d(z, k.view(1, 1, 1, -1))
        z = F.conv2d(z, k.view(1, 1, -1, 1))
        return z.view(B, C, H, W)

    def __call__(self, mu, generator=None):
        """A synthetic residual R = s(mu) * eps for a batch of U-Net outputs mu (B, C, H, W)."""
        mu = mu.float()
        return self.spread(mu) * self.noise(mu.shape, mu.device, generator)


def from_config(cfg):
    """The SyntheticResidual of cfg.synthetic, or None when the config has no synthetic block."""
    syn = cfg.get("synthetic") if hasattr(cfg, "get") else None
    if not syn:
        return None
    return SyntheticResidual(syn.scale, syn.floor, syn.corr_cells, cfg.dataset.stats_path)
