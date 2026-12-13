"""How each model makes its members for one hour: the one code path of the predictions (predict.py) and the cost
measurement (timing.py), so what is timed is what is scored.

    unet      one member: the U-Net output
    corrdet   one member: U-Net + the deterministic residual
    corrflow  U-Net + CorrFlow's residual, from t = 0 to 1 with solver euler (default) or heun and N steps
              (default 1); Heun adds a second network call to every step except the last
    corrdiff  U-Net + CorrDiff's residual. heun (default): EDM's deterministic_sampler, Heun, N steps (default 50),
              sigma 80 to 0.002, rho 7. published: CorrDiff's stochastic_sampler with its defaults (18 steps, sigma
              800 to 0.002, rho 7, S_churn 0), on the whole grid (CorrDiff's generate.py would split our 192 x 160
              grid into 160 x 160 patches, because it compares a square patch with a non-square image; these
              networks were trained on the whole grid)

The same for every model:
  noise      member k starts from the field drawn with seed k (CorrDiff's StackedRandomGenerator), the same field
             for CorrFlow and CorrDiff
  precision  float32 networks (on the validation hours, bfloat16 changed the CRPS of three models by
             more than 1%), with the CUDA settings of training (models.configure_cuda: no TF32, cuDNN autotuning);
             every network call gets float32 inputs (as EDMPrecondSR casts them), and a multi-step sampler keeps its
             state in float64 (as CorrDiff's samplers do). precision="bfloat16" runs the networks in the training
             precision (the run's autocast setting, models.amp_settings), as the validation check did
"""
import os
import sys

import torch

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "training")))
from models import amp_settings, configure_cuda, kind_from_file, load_weights, run_config    # noqa: E402
from losses import unet_output                                                            # noqa: E402

DEFAULTS = {"corrflow": ("euler", 1), "corrdiff": ("heun", 50)}
SOLVERS = {"corrflow": ("euler", "heun"), "corrdiff": ("heun", "published")}


class Sampler:
    """The members of one model and sampler setting for one hour of input."""

    def __init__(self, ckpt, dataset, device, solver=None, steps=None, members=16, cfg=None, precision="float32"):
        self.ckpt, self.kind = ckpt, kind_from_file(ckpt)
        cfg = cfg or run_config(ckpt)
        if cfg is None:
            raise ValueError(f"no config.yaml for {ckpt}")
        generative = self.kind in DEFAULTS
        self.solver, self.steps = (solver or DEFAULTS[self.kind][0], steps or DEFAULTS[self.kind][1]) \
            if generative else (None, None)
        if generative and self.solver not in SOLVERS[self.kind]:
            raise ValueError(f"{self.kind}: solver {self.solver!r}, expected one of {SOLVERS[self.kind]}")
        if self.solver == "published":
            if steps not in (None, 18):
                raise ValueError("the published sampler runs with its own 18 steps")
            self.steps = 18
        self.members = members if generative else 1
        self.device, self.shape = device, tuple(dataset.image_shape())
        dtype, enabled = amp_settings(cfg)
        if precision not in ("float32", "bfloat16"):
            raise ValueError(f"precision {precision!r}: float32 or bfloat16 (the run's training precision)")
        enabled = enabled and device.type == "cuda" and precision == "bfloat16"
        self.amp = dict(device_type=device.type, dtype=dtype, enabled=enabled)
        self.precision = f"{dtype} autocast" if self.amp["enabled"] else "float32"
        if device.type == "cuda":
            configure_cuda()
        self.unet_path = ckpt if self.kind == "unet" else cfg.training.io.regression_checkpoint_path
        self.unet = load_weights(self.unet_path, dataset=dataset).eval().requires_grad_(False).to(device)
        self.net = None if self.kind == "unet" else \
            load_weights(ckpt, dataset=dataset).eval().requires_grad_(False).to(device)
        self.hr_mean = bool(cfg.model.hr_mean_conditioning)

    @property
    def label(self):
        return self.kind if self.solver is None else f"{self.kind}_{self.solver}{self.steps}"

    def describe(self):
        return {"checkpoint": self.ckpt, "unet": self.unet_path, "kind": self.kind, "solver": self.solver,
                "steps": self.steps, "members": self.members, "precision": self.precision,
                "noise": "member k from seed k (StackedRandomGenerator)",
                "sampler_state": "float64" if self.kind in DEFAULTS else None}

    @torch.no_grad()
    def __call__(self, img_lr):
        """(members, 1, H, W) fields in the normalized space; img_lr: (1, C, H, W) float32 on the device."""
        with torch.autocast(**self.amp):
            mu = unet_output(self.unet, img_lr)
        mu = mu.float()
        return mu if self.kind == "unet" else mu + self.residual(img_lr, mu)

    def residual(self, img_lr, mu):
        cond = torch.cat([mu, img_lr], dim=1) if self.hr_mean else img_lr
        if self.kind == "corrdet":
            with torch.autocast(**self.amp):
                return self.net(cond).float()
        from modulus.utils.generative import StackedRandomGenerator, deterministic_sampler, stochastic_sampler
        k = self.members
        rnd = StackedRandomGenerator(self.device, torch.arange(k))
        noise = rnd.randn([k, 1, *self.shape], device=self.device)
        c = cond.expand(k, -1, -1, -1)
        if self.kind == "corrflow":
            r, dt = noise.double(), 1.0 / self.steps
            for s in range(self.steps):
                t = torch.full((k,), s * dt, device=self.device)
                with torch.autocast(**self.amp):
                    v1 = self.net(r.float(), t, c).double()
                if self.solver == "heun" and s < self.steps - 1:
                    with torch.autocast(**self.amp):
                        v2 = self.net((r + dt * v1).float(), t + dt, c).double()
                    r = r + dt * 0.5 * (v1 + v2)
                else:
                    r = r + dt * v1
            return r.float()
        with torch.autocast(**self.amp):
            if self.solver == "heun":
                out = deterministic_sampler(self.net, noise, c, img_shape=self.shape, randn_like=rnd.randn_like,
                                            num_steps=self.steps, solver="heun")
            else:
                out = stochastic_sampler(self.net, noise, img_lr.expand(k, -1, -1, -1), randn_like=rnd.randn_like,
                                         img_shape=self.shape[1], patch_shape=self.shape[1],
                                         mean_hr=mu if self.hr_mean else None)
        return out.float()
