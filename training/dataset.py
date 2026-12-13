"""The dataset: hourly ERA5 input and ERA5-Land target on the 0.1 degree grid (preprocessing/build_dataset.py).

Each item is (target, input, index), both normalized with the training years' statistics (stats.json): log1p
precipitation with ocean cells filled with 0, then standardized. The land mask is the land/ocean pattern of the
target.
"""
import json

import numpy as np
import torch
import xarray as xr
from omegaconf import OmegaConf


class VietnamDataset(torch.utils.data.Dataset):
    """data_path: the zarr store; stats_path: its stats.json; time_range: [first year, last year], inclusive."""

    def __init__(self, data_path, stats_path, input_variables, output_variables, time_range=None):
        self.ds = xr.open_dataset(data_path, engine="zarr", chunks=None)
        if time_range is not None:
            years = self.ds["time"].dt.year.values
            self.ds = self.ds.isel(time=(years >= int(time_range[0])) & (years <= int(time_range[1])))
        self.input_variables, self.output_variables = tuple(input_variables), tuple(output_variables)
        self.times = self.ds["time"].values
        self.img_shape = (self.ds.sizes["latitude"], self.ds.sizes["longitude"])
        target0 = self.ds[self.output_variables[0]].isel(time=0).values
        self.land_mask = torch.from_numpy((~np.isnan(target0)).astype(np.float32)).unsqueeze(0)   # (1, H, W)
        stats = json.load(open(stats_path))
        self.input_mean, self.input_std = _stats(stats, self.input_variables, "input")
        self.output_mean, self.output_std = _stats(stats, self.output_variables, "output")

    def __len__(self):
        return self.ds.sizes["time"]

    def __getitem__(self, idx):
        hour = self.ds.isel(time=idx)
        x = np.stack([hour[v].values for v in self.input_variables], axis=0).astype(np.float32)
        y = np.stack([hour[v].values for v in self.output_variables], axis=0).astype(np.float32)
        x = self.normalize_input(np.nan_to_num(x, nan=0.0))
        y = self.normalize_output(np.nan_to_num(y, nan=0.0))
        return y, x, torch.tensor(idx, dtype=torch.long)

    def image_shape(self):
        return self.img_shape

    def input_channels(self):
        return list(self.input_variables)

    def output_channels(self):
        return list(self.output_variables)

    def time(self):
        return self.times

    def normalize_input(self, x):
        return (x - self.input_mean) / (self.input_std + 1e-6)

    def denormalize_input(self, x):
        return x * (self.input_std + 1e-6) + self.input_mean

    def normalize_output(self, x):
        return (x - self.output_mean) / (self.output_std + 1e-6)

    def denormalize_output(self, x):
        return x * (self.output_std + 1e-6) + self.output_mean


def _stats(stats, variables, group):
    mean = np.array([stats[group][v]["mean"] for v in variables])[:, None, None]
    std = np.array([stats[group][v]["std"] for v in variables])[:, None, None]
    return mean.astype(np.float32), std.astype(np.float32)


def dataset_from_config(*sections):
    """A VietnamDataset from config sections, later ones overriding earlier ones (e.g. dataset, then validation).
    The keys type and invariant_variables of older run configs are ignored."""
    c = {}
    for s in sections:
        c.update(OmegaConf.to_container(s, resolve=True) if OmegaConf.is_config(s) else dict(s))
    for key in ("type", "invariant_variables", "train_test_split"):
        c.pop(key, None)
    return VietnamDataset(**c)
