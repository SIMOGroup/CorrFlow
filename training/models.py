"""The networks of the four models, and saving and loading their weights. Their losses are in losses.py.

    unet      first stage: CorrDiff's regression U-Net (UNet)
    corrdiff  CorrDiff's diffusion corrector (EDMPrecondSR: EDM preconditioning around the backbone)
    corrflow  flow-matching corrector (FlowUNet); the flow time enters through the backbone's embedding, as
              CorrDiff's noise level does, so CorrFlow and CorrDiff are the same network
    corrdet   deterministic corrector (DetUNet): the same backbone without state and time

Every network is CorrDiff's backbone (SongUNetPosEmbd) from its released code (nvidia-modulus 0.9.0), with the
settings of conf/model/vietnam_*.yaml.
"""
import os
import sys

import torch
from omegaconf import OmegaConf

from modulus.models.diffusion import UNet, EDMPrecondSR, SongUNetPosEmbd

HERE = os.path.dirname(os.path.abspath(__file__))
CONF_DIR = os.path.normpath(os.path.join(HERE, "..", "conf"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from dataset import dataset_from_config                                           # noqa: E402

N_GRID_CH = 4
FILE_NAME = {"unet": "UNet", "corrdiff": "EDMPrecondSR", "corrflow": "FlowUNet", "corrdet": "DetUNet"}


def kind_of(cfg):
    """unet, corrdiff, corrflow or corrdet, from the model section of a config."""
    name = cfg.model.name
    if name == "regression":
        return "unet"
    if name == "diffusion":
        return "corrdiff"
    if name == "corrflow":
        return {"flow": "corrflow", "deterministic": "corrdet"}[OmegaConf.select(cfg, "model.corrector", default="flow")]
    raise ValueError(f"unknown model {name!r}")


class FlowUNet(torch.nn.Module):
    """Flow-matching corrector: input [state r_t | condition | coordinate channels], the flow time t through the
    backbone's positional embedding."""

    def __init__(self, img_shape, in_channels, out_channels, n_grid_channels=N_GRID_CH, **backbone_kwargs):
        super().__init__()
        self.net = SongUNetPosEmbd(
            img_resolution=img_shape, in_channels=in_channels + n_grid_channels, out_channels=out_channels,
            N_grid_channels=n_grid_channels, embedding_type="positional", **backbone_kwargs,
        )

    def forward(self, x, t, cond):
        """x: (B, C_x, H, W) state at flow time t; t: (B,) in [0, 1]; cond: (B, C_cond, H, W)."""
        return self.net(torch.cat([x, cond], dim=1), noise_labels=t, class_labels=None)


class DetUNet(torch.nn.Module):
    """Deterministic corrector (CorrDet): the residual predicted from the condition alone."""

    def __init__(self, img_shape, in_channels, out_channels, n_grid_channels=N_GRID_CH, **backbone_kwargs):
        super().__init__()
        self.net = SongUNetPosEmbd(
            img_resolution=img_shape, in_channels=in_channels + n_grid_channels, out_channels=out_channels,
            N_grid_channels=n_grid_channels, embedding_type="zero", **backbone_kwargs,
        )

    def forward(self, cond):
        return self.net(cond, noise_labels=torch.zeros(cond.shape[0], device=cond.device), class_labels=None)


def configure_cuda():
    """CUDA settings of every network, in training, validation, prediction and timing: full float32 matrix products
    (no TF32) and cuDNN autotuning (as CorrDiff's training code)."""
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False


def amp_settings(cfg):
    """Autocast dtype and switch of a run, from training.perf.fp_optimizations (amp-bf16 for every run here)."""
    fp = cfg.training.perf.fp_optimizations
    return (torch.float16 if fp == "amp-fp16" else torch.bfloat16), fp.startswith("amp")


def build_network(kind, cfg, dataset):
    """The network of one model, from its config and the dataset's grid and channels."""
    img_shape = dataset.image_shape()
    c_in = len(dataset.input_channels())
    c_out = len(dataset.output_channels())
    hr_mean = bool(cfg.model.hr_mean_conditioning)
    ckpt_level = cfg.training.perf.songunet_checkpoint_level
    model_args = OmegaConf.to_container(cfg.model.model_args, resolve=True)
    if kind in ("unet", "corrdiff"):
        args = {"img_out_channels": c_out, "img_resolution": list(img_shape),
                "use_fp16": cfg.training.perf.fp_optimizations == "fp16"}
        if kind == "unet":
            args.update({"img_channels": 4, "N_grid_channels": N_GRID_CH, "embedding_type": "zero",
                         "checkpoint_level": ckpt_level})
            args.update(model_args)
            return UNet(img_in_channels=c_in + (c_out if hr_mean else 0) + args["N_grid_channels"], **args)
        args.update({"img_channels": c_out, "gridtype": "sinusoidal", "N_grid_channels": N_GRID_CH,
                     "checkpoint_level": ckpt_level, "scale_cond_input": cfg.model.scale_cond_input})
        args.update(model_args)
        return EDMPrecondSR(img_in_channels=c_in + (c_out if hr_mean else 0) + args["N_grid_channels"], **args)
    backbone = dict(model_args)
    backbone.setdefault("checkpoint_level", ckpt_level)
    c_cond = c_in + (c_out if hr_mean else 0)
    if kind == "corrflow":
        if OmegaConf.select(cfg, "model.time_input", default="embedding") != "embedding":
            raise ValueError("this CorrFlow takes the flow time through the embedding; the earlier input-channel "
                             "version is in release v1.0")
        return FlowUNet(img_shape, c_out + c_cond, c_out, **backbone)
    return DetUNet(img_shape, c_cond, c_out, **backbone)


def save_weights(net, path):
    """Weights of any model as a plain PyTorch state dict (.pt); the run's config.yaml rebuilds the network."""
    tmp = path + ".tmp"
    torch.save(net.state_dict(), tmp)
    os.replace(tmp, path)


def kind_from_file(path):
    """unet, corrdiff, corrflow or corrdet, from a weights file name (<Name>.<...>.pt or .mdlus)."""
    name = os.path.basename(path).split(".")[0]
    kinds = {v: k for k, v in FILE_NAME.items()}
    if name not in kinds:
        raise ValueError(f"cannot tell the model from the file name {path}")
    return kinds[name]


def run_config(path):
    """The config.yaml of the run a weights file belongs to (the file sits in <run>/best, checkpoints or final)."""
    for folder in (os.path.dirname(path), os.path.dirname(os.path.dirname(path))):
        cfg_file = os.path.join(folder, "config.yaml")
        if os.path.exists(cfg_file):
            return OmegaConf.load(cfg_file)
    return None


def load_weights(path, cfg=None, dataset=None):
    """A network with the weights of one file, on the CPU.

    .pt files: the network is built from the run's config.yaml (or from cfg, for files saved without one) and the
    state dict is loaded strictly. .mdlus files (Modulus bundles) load as they are.
    dataset: any dataset object of the same grid, to skip opening one.
    """
    if path.endswith(".mdlus"):
        from modulus import Module
        return Module.from_checkpoint(path)
    kind = kind_from_file(path)
    run_cfg = run_config(path)
    if run_cfg is not None:
        if kind_of(run_cfg) != kind:
            raise ValueError(f"{path} is a {kind} file but its run is a {kind_of(run_cfg)} run")
        cfg = run_cfg
    elif cfg is None:
        raise ValueError(f"no config.yaml next to {path}; pass the config")
    if dataset is None:
        dataset = dataset_from_config(cfg.dataset)
    net = build_network(kind, cfg, dataset)
    state = torch.load(path, map_location="cpu")
    net.load_state_dict({k.replace("module.", "", 1): v for k, v in state.items()})
    return net
