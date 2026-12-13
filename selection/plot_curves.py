"""Training and validation loss of one run on one axis, with the chosen checkpoint marked.

Training loss: from the run's train.log (a stretch trained again after a resume is logged twice; the later
values are kept), as the mean over land cells in the normalized space (the
validation loss's unit). Logs written before 1 Dec 2026 by the U-Net and CorrDiff ("train_loss") hold a
per-sample sum over land cells, which is divided by the number of land cells. CorrDiff's training loss is at random noise
levels and its validation loss at fixed ones, so their levels differ by construction. Validation loss: the run's
val_history.csv (train.py), or a selection CSV (select_checkpoints.py) for runs trained before 1 Dec 2026. Light enough for the login node.

    python plot_curves.py --model unet --run <run folder> --selection <csv> --out <figure stem>
"""
import os
import argparse
import csv
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
import numpy as np                                                # noqa: E402
import xarray as xr                                               # noqa: E402

ZARR = os.environ.get("CORRFLOW_DATA", "/path/to/data") + "/vietnam_tp_v2/vietnam_data.zarr"
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"


def training_loss(log, model):
    pat = re.compile(r"main: samples\s+([\d,]+)\s+(train_loss|loss)\s+([\d.eE+-]+)")
    rows = [(int(m.group(1).replace(",", "")), float(m.group(3)), m.group(2)) for m in map(pat.search, open(log, errors="ignore")) if m]
    latest = {}
    for n, v, k in rows:
        latest[n] = (v, k)
    x = np.array(sorted(latest), dtype=np.float64)
    y = np.array([latest[n][0] for n in sorted(latest)], dtype=np.float64)
    key = [latest[n][1] for n in sorted(latest)]
    if key[0] == "train_loss" and model in ("unet", "corrdiff"):
        land = ~np.isnan(xr.open_dataset(ZARR, engine="zarr", chunks=None)["tp"].isel(time=0).values)
        y = y / land.sum()
    return x, y


def plot_run(model, run, out, selection=None, warmup=2e6, title=None):
    """Draw the training and validation loss of one run; writes <out>.png and <out>.pdf; returns a summary line."""
    x, y = training_loss(f"{run}/train.log", model)
    w = max(1, len(y) // 200)
    smooth = np.convolve(y, np.ones(w) / w, mode="valid")
    raw = []
    if selection:
        val = sorted((int(r["step"]), float(r["val_loss"])) for r in csv.DictReader(open(selection))
                     if r["run"].rstrip("/") == run.rstrip("/"))
    else:
        hist = list(csv.DictReader(open(f"{run}/val_history.csv")))
        val = sorted((int(r["samples"]), float(r["val_loss"])) for r in hist)
        raw = sorted((int(r["samples"]), float(r["val_loss_raw"])) for r in hist if r.get("val_loss_raw"))
    vx, vy = (np.array(v) for v in zip(*val))
    best = int(np.argmin(vy))

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(x / 1e6, y, color=BLUE, alpha=0.18, linewidth=0.6)
    ax.plot(x[w - 1:] / 1e6, smooth, color=BLUE, linewidth=2, label="Training loss (running mean)")
    ax.plot(vx / 1e6, vy, color=ORANGE, linewidth=2, marker="o" if len(vx) <= 40 else None, markersize=5,
            label="Validation loss (clean 2024 hours)" if selection else "Validation loss, EMA weights (clean 2024 hours)")
    if raw:
        rx, ry = (np.array(v) for v in zip(*raw))
        ax.plot(rx / 1e6, ry, color=MUTED, linewidth=1, linestyle="--", marker="s", markersize=4,
                label="Validation loss, raw weights")
    ax.scatter([vx[best] / 1e6], [vy[best]], s=140, facecolor="none", edgecolor=INK, linewidth=1.5, zorder=5)
    right = vx[best] > 0.7 * x.max()
    ax.annotate(f"chosen: {vx[best] / 1e6:.1f} M, {vy[best]:.5f}", (vx[best] / 1e6, vy[best]),
                xytext=(-10 if right else 10, 22), textcoords="offset points", fontsize=8.5, color=INK,
                ha="right" if right else "left")
    ax.axvline(warmup / 1e6, color=MUTED, linewidth=0.8, linestyle=":")
    ax.text(warmup / 1e6, 0.03, " end of warm-up", transform=ax.get_xaxis_transform(), fontsize=8, color=MUTED, va="bottom")
    ax.set_yscale("log")
    lo = min(smooth.min(), vy.min(), *(v for _, v in raw)) / 2
    hi = max(vy.max(), *(v for _, v in raw), np.median(y[: len(y) // 10])) * 4
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Training samples (millions)")
    ax.set_ylabel("Loss, mean over land cells\n(normalized space)")
    ax.set_xlim(0, x.max() / 1e6 * 1.01)
    ax.grid(True, which="major", color=GRID, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    if title:
        ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200, facecolor="white")
    plt.close(fig)
    return f"{len(x):,} training points, {len(vx)} validations; best {vx[best]:,} ({vy[best]:.6f}) -> {out}.png/.pdf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["unet", "corrflow", "corrdet", "corrdiff"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--selection", default=None, help="selection CSV; default: the run's val_history.csv")
    ap.add_argument("--warmup", type=float, default=2e6, help="end of the learning-rate warm-up, samples")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", required=True, help="figure path without extension; writes .png and .pdf")
    args = ap.parse_args()
    print(plot_run(args.model, args.run, args.out, args.selection, args.warmup, args.title))


if __name__ == "__main__":
    main()
