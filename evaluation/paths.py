"""What the evaluation reads, in one place: the dataset, the evaluation hours, the raw ERA5 and satellite files.

DATA, STATS   the dataset of conf/dataset/vietnam.yaml, the one every model was trained on
SETS, TAU99   the 2025 evaluation hours and tau99 (the 99th percentile of all land values 2017-2023, mm/hr),
              written by data_facts.py
OUT           the evaluation outputs (predictions/, scores/, quality/, ...)
"""
import json
import os

import numpy as np
from omegaconf import OmegaConf

CONF = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "conf"))
_dataset = OmegaConf.load(os.path.join(CONF, "dataset", "vietnam.yaml"))
DATA, STATS = _dataset.data_path, _dataset.stats_path
EXCLUDE = tuple(OmegaConf.load(os.path.join(CONF, "vietnam_selection.yaml")).selection.exclude_period)
SETS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "hours"))
TAU99 = float(json.load(open(os.path.join(SETS, "heavy_2025.json")))["tau99_mm"])
OUT = os.environ.get("CORRFLOW_OUT", "/path/to/outputs")
FOLDER = {"test": "2025", "steps": "2025", "year": "2025"}       # prediction subfolder of a split (2025 hours by index)
RAW_ERA5 = os.environ.get("CORRFLOW_DATA", "/path/to/data") + "/vietnam/input_tp/era5_sl_tp_{year}.nc"
SATELLITES = os.environ.get("CORRFLOW_DATA", "/path/to/data") + "/independent"


def hours(split, times, stride=24, sets=SETS):
    """Positions in the dataset's time axis of the hours of a split, and their tags.

    val    the 2024 validation hours (outside EXCLUDE), every stride-th
    test   2025: the broad sample (tag "sample") and the heavy-rain hours (tag "heavy"), as one sorted set
    steps  the hours of the step curves: 300 hours of each test tag, drawn with seed 2026
    year   every hour of 2025 (the basin analysis needs whole days)
    train  the broad sample of the training years (in-sample)
    """
    times = np.asarray(times, dtype="datetime64[s]")
    if split == "val":
        start, end = (np.datetime64(x) for x in EXCLUDE)
        in_2024 = times.astype("datetime64[Y]") == np.datetime64("2024", "Y")
        idx = np.flatnonzero(in_2024 & ~((times >= start) & (times < end)))[::stride]
        return idx, {"sample": np.ones(len(idx), bool)}
    if split == "year":
        idx = np.flatnonzero(times.astype("datetime64[Y]") == np.datetime64("2025", "Y"))
        return idx, {}
    if split == "steps":
        idx, tags = hours("test", times, stride, sets)
        pick = {k: np.sort(np.random.default_rng(2026).choice(idx[m], size=300, replace=False)) for k, m in tags.items()}
        both = np.union1d(pick["sample"], pick["heavy"])
        return both, {k: np.isin(both, v) for k, v in pick.items()}
    broad = json.load(open(os.path.join(sets, "broad.json")))["times_utc"]
    groups = {"sample": broad[split]}
    if split == "test":
        groups["heavy"] = json.load(open(os.path.join(sets, "heavy_2025.json")))["times_utc"]
    wanted = np.array(sorted(set().union(*groups.values())), dtype="datetime64[s]")
    idx = np.searchsorted(times, wanted)
    if not np.array_equal(times[np.minimum(idx, len(times) - 1)], wanted):
        raise RuntimeError(f"an hour of the {split} set is missing from the dataset")
    tags = {k: np.isin(wanted, np.array(v, dtype="datetime64[s]")) for k, v in groups.items()}
    return idx, tags
