"""The losses of the four models, used for training (TrainingLoss) and validation (selection/validation_set.py).

Each model makes a squared error small, on land cells and in the normalized space:

    unet      the U-Net's output against the target
    corrdiff  the denoising error of the residual at noise level sigma, ln sigma ~ N(P_MEAN, P_STD^2), weighted by
              EDM's lambda(sigma) (Karras et al., 2022), with CorrDiff's values
    corrflow  the error of the velocity r1 - r0 at the state (1 - t) r0 + t r1 of the straight path, t ~ U[0, 1],
              r0 Gaussian noise (conditional flow matching)
    corrdet   the error of the residual predicted from the condition alone

r1 is the residual: the target minus the U-Net's output, or in the controlled experiment a synthetic residual with
known spread (synthetic_residual.py). The condition of every corrector is [U-Net output, ERA5 input]. Training
draws t, sigma and the noise at random and averages over land cells and the batch; validation evaluates the same
errors at fixed t, sigma and noise.
"""
import torch

P_MEAN, P_STD, SIGMA_DATA = 0.0, 1.2, 0.5


def unet_output(unet, img_lr):
    """The U-Net's estimate of the target from the ERA5 input."""
    B, _, H, W = img_lr.shape
    return unet(torch.zeros(B, unet.img_out_channels, H, W, device=img_lr.device), img_lr=img_lr,
                sigma=torch.zeros(B, device=img_lr.device))


def unet_error(unet, target, img_lr):
    """Squared error of the U-Net's output, per cell."""
    return (unet_output(unet, img_lr) - target) ** 2


def edm_weight(sigma):
    """EDM's loss weight lambda(sigma)."""
    return (sigma ** 2 + SIGMA_DATA ** 2) / (sigma * SIGMA_DATA) ** 2


def corrdiff_error(net, residual, cond, sigma, noise):
    """Squared error of the residual denoised from residual + sigma * noise, per cell (sigma of shape (B, 1, 1, 1));
    the loss multiplies it by edm_weight(sigma)."""
    denoised = net(residual + noise * sigma, cond, sigma, global_index=None, augment_labels=None)
    return (denoised - residual) ** 2


def corrflow_error(net, residual, cond, t, noise):
    """Squared error of the predicted velocity r1 - r0 at r_t = (1 - t) r0 + t r1, per cell (r0 the noise, r1 the
    residual, t of shape (B,))."""
    t4 = t.view(-1, 1, 1, 1)
    return (net((1 - t4) * noise + t4 * residual, t, cond) - (residual - noise)) ** 2


def corrdet_error(net, residual, cond):
    """Squared error of the residual predicted from the condition, per cell."""
    return (net(cond) - residual) ** 2


def land_mean(err, land_mask):
    """Mean of a per-cell error over land cells, channels and the batch."""
    mask = land_mask.to(err.device)
    return (err * mask).sum() / (mask.sum() * err.shape[0] * err.shape[1])


class TrainingLoss:
    """One accumulation round of a model's training loss: its error with random t, sigma and noise, averaged over
    land cells and over the whole batch (all accumulation rounds)."""

    def __init__(self, kind, land_mask, unet=None, hr_mean=True, synthetic=None, amp_dtype=torch.bfloat16,
                 enable_amp=True, rounds=1):
        if kind != "unet" and unet is None:
            raise ValueError(f"{kind} needs the U-Net")
        self.kind, self.land_mask, self.unet, self.hr_mean, self.synthetic = kind, land_mask, unet, hr_mean, synthetic
        self.amp_dtype, self.enable_amp, self.rounds = amp_dtype, enable_amp, rounds

    def __call__(self, model, img_clean, img_lr):
        amp = dict(device_type="cuda", dtype=self.amp_dtype, enabled=self.enable_amp)
        if self.kind == "unet":
            with torch.autocast(**amp):
                err = unet_error(model, img_clean, img_lr)
            return land_mean(err, self.land_mask) / self.rounds
        with torch.no_grad(), torch.autocast(**amp):
            mu = unet_output(self.unet, img_lr)
        mu = mu.to(img_clean.dtype)
        residual = self.synthetic(mu) if self.synthetic else img_clean - mu
        cond = torch.cat([mu, img_lr], dim=1) if self.hr_mean else img_lr
        B = residual.shape[0]
        with torch.autocast(**amp):
            if self.kind == "corrdiff":
                sigma = (torch.randn([B, 1, 1, 1], device=residual.device) * P_STD + P_MEAN).exp()
                err = edm_weight(sigma) * corrdiff_error(model, residual, cond, sigma, torch.randn_like(residual))
            elif self.kind == "corrflow":
                noise = torch.randn_like(residual)
                t = torch.rand(B, device=residual.device)
                err = corrflow_error(model, residual, cond, t, noise)
            else:
                err = corrdet_error(model, residual, cond)
        return land_mean(err, self.land_mask) / self.rounds
