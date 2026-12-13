"""Train any of the four models with one procedure (U-Net, CorrDiff, CorrFlow, CorrDet).

    python train.py --config-name vietnam_<unet|corrdiff|corrflow|corrdet> run.out_dir=<run folder> training.seed=<n> \
        [training.io.regression_checkpoint_path=<U-Net weights>]

Procedure (conf/training/vietnam.yaml, all durations in samples): Adam, linear learning-rate warm-up then
constant, bfloat16 mixed precision; an exponential moving average (EMA) of the weights as in CorrDiff (EDM);
every validation_freq samples the EMA weights are scored on the validation hours (conf/vietnam_selection.yaml,
selection/validation_set.py, the same code as the selection); training stops after `patience` samples without
improvement, or at training_duration. Only the network and its loss differ between models (models.py, losses.py).

Run folder:
    config.yaml       the resolved settings; a resumed run must have the same
    stats.json        the normalization statistics of the data (needed to use the weights)
    train.log         progress and validation lines
    val_history.csv   every validation: EMA validation loss (total and per flow time or noise level), raw
                      validation loss (at checkpoints), mean training loss, gradient norm (mean, max, non-finite
                      steps), learning rate, EMA half-life, best so far
    best/             at the lowest validation loss of the EMA weights: the EMA weights (the chosen model) and the
                      raw weights of the same moment
    checkpoints/      EMA and raw weights every checkpoint_freq samples, never overwritten
    final/            EMA and raw weights when training stops
    loss_curves.png   training and validation loss (EMA and raw), drawn at the end (.pdf too); redraw any time
                      with selection/plot_curves.py
    state/            latest.pt and previous.pt: everything needed to resume exactly
    DONE              written at the end, with the reason; a finished run is never restarted

Resuming (after a crash, a time limit or a requeue) restores the weights, EMA, optimizer, counters, random
states and the position in the data order, so a resumed run continues as if it had not stopped.
SIGTERM or SIGUSR1 save the state and exit.
"""
import argparse
import copy
import csv
import itertools
import logging
import math
import os
import random
import shutil
import signal
import sys
import time

import numpy as np
import psutil
import torch
from omegaconf import OmegaConf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "selection")))
from models import (CONF_DIR, FILE_NAME, amp_settings, build_network, configure_cuda, kind_of,                # noqa: E402
                    load_weights, save_weights)
from dataset import dataset_from_config                                                                       # noqa: E402
from losses import TrainingLoss                                                                               # noqa: E402
from synthetic_residual import from_config as synthetic_from_config                                         # noqa: E402
from validation_set import validation_dataset, load_hours, residuals, score, corrdiff_sigmas                  # noqa: E402
from plot_curves import plot_run                                                                              # noqa: E402

from modulus.utils.generative import InfiniteSampler                                                          # noqa: E402

PUBLISHED = ("vietnam_flow_hope", "vietnam_flow_legend", "vietnam_diffusion_hope", "vietnam_regression_hope")
MIN_FREE_GB = 20


class ResumableSampler(InfiniteSampler):
    """The InfiniteSampler's order, starting after the first `start` samples (cheap: indices only)."""

    def __init__(self, dataset, seed, start):
        super().__init__(dataset=dataset, rank=0, num_replicas=1, seed=seed)
        self.start = start

    def __iter__(self):
        return itertools.islice(super().__iter__(), self.start, None)


class Stop:
    """Set by SIGTERM / SIGUSR1; the loop saves the state and exits at the next step."""
    requested = False

    @classmethod
    def handler(cls, signum, frame):
        cls.requested = True


def set_seed(seed):
    """Seeds NumPy, then PyTorch from NumPy (as CorrDiff's training code)."""
    np.random.seed(seed % (1 << 31))
    torch.manual_seed(np.random.randint(1 << 31))


def accumulation_rounds(total_batch_size, batch_size_per_gpu):
    """Number of rounds of batch_size_per_gpu samples that make one batch of total_batch_size."""
    if total_batch_size % batch_size_per_gpu:
        raise ValueError("total_batch_size must be a multiple of batch_size_per_gpu")
    return total_batch_size // batch_size_per_gpu


def clean_and_clip_gradients(model, threshold=None):
    """Non-finite gradients replaced (NaN by 0, +-inf by +-1e5), then clipped to a total norm if a threshold is set
    (as CorrDiff's training code)."""
    for p in model.parameters():
        if p.grad is not None:
            torch.nan_to_num(p.grad, nan=0.0, posinf=1e5, neginf=-1e5, out=p.grad)
    if threshold is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), threshold)


def due(cur_nimg, freq, done, batch_size):
    """True once every freq samples (the step that crosses a multiple of freq) and at the end."""
    return done or cur_nimg % freq < batch_size


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def rng_state():
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(), "numpy": np.random.get_state(),
            "python": random.getstate()}


def set_rng_state(s):
    torch.set_rng_state(s["torch"])
    torch.cuda.set_rng_state(s["cuda"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-name", required=True)
    ap.add_argument("overrides", nargs="*", help="Hydra overrides: run.out_dir=..., training.seed=..., ...")
    ap.add_argument("--selection", nargs="*", default=[], help="overrides of conf/vietnam_selection.yaml (checks only)")
    ap.add_argument("--deterministic", action="store_true", help="deterministic GPU kernels (checks only; slower)")
    args = ap.parse_args()
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    from hydra import initialize_config_dir, compose
    with initialize_config_dir(version_base="1.2", config_dir=CONF_DIR):
        cfg = compose(config_name=args.config_name, overrides=args.overrides)
    OmegaConf.resolve(cfg)
    kind = kind_of(cfg)
    synthetic = synthetic_from_config(cfg)
    with initialize_config_dir(version_base="1.2", config_dir=CONF_DIR):
        sel_cfg = compose(config_name="vietnam_selection",
                          overrides=(["+synthetic=vietnam"] if synthetic else []) + args.selection)
    OmegaConf.resolve(sel_cfg)
    hp, io, sel = cfg.training.hp, cfg.training.io, sel_cfg.selection

    run_dir = OmegaConf.select(cfg, "run.out_dir", default=None)
    if not run_dir:
        raise ValueError("set run.out_dir=<run folder>")
    if os.path.basename(os.path.normpath(run_dir)) in PUBLISHED:
        raise ValueError(f"Refusing to write into a published run folder: {run_dir}")
    if hasattr(cfg, "validation"):
        raise ValueError("validation settings come from conf/vietnam_selection.yaml, not the training config")
    os.makedirs(run_dir, exist_ok=True)
    paths = {k: os.path.join(run_dir, k) for k in ("state", "best", "checkpoints", "final")}
    for p in paths.values():
        os.makedirs(p, exist_ok=True)
    latest, previous = os.path.join(paths["state"], "latest.pt"), os.path.join(paths["state"], "previous.pt")
    done_file, cfg_file = os.path.join(run_dir, "DONE"), os.path.join(run_dir, "config.yaml")

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(os.path.join(run_dir, "train.log"), mode="a")], force=True)
    log = logging.getLogger("main")

    if os.path.exists(done_file):
        log.info(f"Already finished ({open(done_file).read().strip()}); nothing to do.")
        return
    cfg_text = OmegaConf.to_yaml(cfg) + "# validation (conf/vietnam_selection.yaml)\n" + OmegaConf.to_yaml(
        {"validation": sel_cfg.validation, "selection": sel_cfg.selection}) + f"# deterministic: {args.deterministic}\n"
    if os.path.exists(latest) or os.path.exists(cfg_file):
        if not os.path.exists(cfg_file) or open(cfg_file).read() != cfg_text:
            raise RuntimeError(f"{run_dir} was started with different settings (config.yaml); not resuming")
    else:
        leftovers = [f for f in os.listdir(run_dir) if f not in (*paths, "train.log")]
        if leftovers or any(os.listdir(p) for p in paths.values()):
            raise RuntimeError(f"{run_dir} has files from another run ({leftovers[:3]}); use a new folder")
        with open(cfg_file, "w") as fh:
            fh.write(cfg_text)
    if not os.path.exists(os.path.join(run_dir, "stats.json")):
        shutil.copyfile(cfg.dataset.stats_path, os.path.join(run_dir, "stats.json"))
    free_gb = shutil.disk_usage(run_dir).free / 2**30
    if free_gb < MIN_FREE_GB:
        raise RuntimeError(f"only {free_gb:.0f} GB free on {run_dir}")

    device = torch.device("cuda")
    for s in (signal.SIGTERM, signal.SIGUSR1):
        signal.signal(s, Stop.handler)

    state = torch.load(latest, map_location="cpu", weights_only=False) if os.path.exists(latest) else None
    cur_nimg = state["cur_nimg"] if state else 0

    amp_dtype, enable_amp = amp_settings(cfg)
    seed = int(OmegaConf.select(cfg, "training.seed", default=0))
    set_seed(seed * 1000)
    configure_cuda()
    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    log.info(f"{kind}, seed {seed}, run {run_dir}, " + (f"resuming at {cur_nimg:,} samples" if state else "fresh start"))
    log.info(f"GPU {torch.cuda.get_device_name(device)}, torch {torch.__version__}, CUDA {torch.version.cuda}")
    log.info(f"Data: {cfg.dataset.data_path}; statistics {cfg.dataset.stats_path} (copied to the run folder)")
    if synthetic:
        log.info(f"Synthetic residual: {OmegaConf.to_container(cfg.synthetic)}")

    dataset = dataset_from_config(cfg.dataset)
    loader = torch.utils.data.DataLoader(
        dataset=dataset, sampler=ResumableSampler(dataset, seed, cur_nimg), batch_size=hp.batch_size_per_gpu,
        worker_init_fn=None, pin_memory=True, num_workers=cfg.training.perf.dataloader_workers, prefetch_factor=8)
    data_iter = iter(loader)
    log.info(f"Training data: {len(dataset):,} hours")

    model = build_network(kind, cfg, dataset)
    model.train().requires_grad_(True).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"{FILE_NAME[kind]}: {n_params:,} parameters ({n_params / 1e6:.4f} M)")

    unet = None
    if kind != "unet":
        unet_path = cfg.training.io.regression_checkpoint_path
        unet = load_weights(unet_path, dataset=dataset).eval().requires_grad_(False).to(device)
        log.info(f"U-Net: {unet_path}")
    rounds = accumulation_rounds(hp.total_batch_size, hp.batch_size_per_gpu)
    loss_fn = TrainingLoss(kind, dataset.land_mask, unet, bool(cfg.model.hr_mean_conditioning), synthetic, amp_dtype,
                           enable_amp, rounds)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp.lr, betas=[0.9, 0.999], eps=1e-8)

    val_ds = validation_dataset(sel_cfg)
    if not torch.equal(val_ds.land_mask, dataset.land_mask):
        raise RuntimeError("training and validation land masks differ")
    t0 = time.time()
    hours = load_hours(val_ds, int(sel.hour_stride), list(sel.exclude_period), batch_size=int(sel.batch_size))
    val_data = hours if kind == "unet" else residuals(
        hours, unet, device, bool(cfg.model.hr_mean_conditioning), amp_dtype, enable_amp,
        batch_size=int(sel.batch_size), synthetic=synthetic, synthetic_seed=int(sel.noise_seed) + 1)
    log.info(f"Validation: {len(hours['hours']):,} hours (excluding {sel.exclude_period[0]} to "
             f"{sel.exclude_period[1]}), every {io.validation_freq:,} samples, read in {time.time() - t0:.0f} s")

    best_loss, best_nimg = float("inf"), 0
    acc = {"loss_sum": 0.0, "steps": 0, "gn_sum": torch.zeros((), device=device), "gn_max": torch.zeros((), device=device),
           "gn_finite": torch.zeros((), device=device), "gn_bad": torch.zeros((), device=device)}
    if state:
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        best_loss, best_nimg = state["best_loss"], state["best_nimg"]
        acc = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in state["acc"].items()}
        set_rng_state(state["rng"])
        del state
    val_csv = os.path.join(run_dir, "val_history.csv")
    point_names = ([f"val_t{(k + 0.5) / int(sel.t_points):g}" for k in range(int(sel.t_points))] if kind == "corrflow" else
                   [f"val_sigma{x:.3f}" for x in corrdiff_sigmas(int(sel.levels))]
                   if kind == "corrdiff" else [])
    columns = (["samples", "val_loss", "val_loss_raw"] + point_names +
               ["train_loss_mean", "grad_norm_mean", "grad_norm_max", "nonfinite_grad_steps", "lr", "ema_halflife",
                "best_samples", "best_loss", "time_utc"])
    if os.path.exists(val_csv):
        rows = [r for r in csv.DictReader(open(val_csv)) if int(r["samples"]) <= cur_nimg]
    else:
        rows = []
    with open(val_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)

    def save_state():
        if os.path.exists(latest):
            os.replace(latest, previous)
        atomic_save({"cur_nimg": cur_nimg, "model": model.state_dict(), "ema": ema.state_dict(),
                     "optimizer": optimizer.state_dict(), "best_loss": best_loss, "best_nimg": best_nimg,
                     "rng": rng_state(), "kind": kind, "acc": acc}, latest)

    def finish(reason):
        for tag, net in (("ema", ema), ("raw", model)):
            save_weights(net, os.path.join(paths["final"], f"{FILE_NAME[kind]}.{tag}.{cur_nimg}.pt"))
        try:
            label = {"unet": "U-Net", "corrdiff": "CorrDiff", "corrflow": "CorrFlow", "corrdet": "CorrDet"}[kind]
            title = f"{label}, seed {seed}" + (", synthetic residual" if synthetic else "")
            log.info("Loss figure: " + plot_run(kind, run_dir, os.path.join(run_dir, "loss_curves"),
                                                warmup=hp.lr_rampup, title=title))
        except Exception as exc:
            log.warning(f"Loss figure not drawn ({exc}); draw it with selection/plot_curves.py")
        with open(done_file, "w") as fh:
            fh.write(f"{reason}; best {best_loss:.6f} at {best_nimg:,} samples\n")
        log.info(f"Finished: {reason}. Best validation loss {best_loss:.6f} at {best_nimg:,} samples.")

    log.info(f"Training up to {hp.training_duration:,} samples; batch {hp.total_batch_size} "
             f"({rounds} rounds of {hp.batch_size_per_gpu}); EMA half-life {hp.ema_halflife:,}; "
             f"early stopping after {io.patience:,} samples without improvement")
    start_time, done, running, n_running = time.time(), cur_nimg >= hp.training_duration, 0.0, 0
    tick_nimg, tick_time = cur_nimg, time.time()
    while not done:
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(rounds):
            img_clean, img_lr, *_ = next(data_iter)
            img_clean = img_clean.to(device).to(torch.float32).contiguous()
            img_lr = img_lr.to(device).to(torch.float32).contiguous()
            loss = loss_fn(model, img_clean, img_lr)
            loss.backward()
            step_loss += loss.item()
        if not math.isfinite(step_loss):
            raise RuntimeError(f"training loss is {step_loss} at {cur_nimg:,} samples; state not saved")
        lr = hp.lr * (min(cur_nimg / hp.lr_rampup, 1.0) if hp.lr_rampup > 0 else 1.0)
        for g in optimizer.param_groups:
            g["lr"] = lr
        with torch.no_grad():
            gn = torch.linalg.vector_norm(torch.stack(
                [torch.linalg.vector_norm(p.grad.float()) for p in model.parameters() if p.grad is not None]))
            ok = torch.isfinite(gn)
            acc["gn_sum"] += torch.where(ok, gn, torch.zeros_like(gn))
            acc["gn_max"] = torch.maximum(acc["gn_max"], torch.where(ok, gn, torch.zeros_like(gn)))
            acc["gn_finite"] += ok.float()
            acc["gn_bad"] += (~ok).float()
        acc["loss_sum"] += step_loss
        acc["steps"] += 1
        clean_and_clip_gradients(model, hp.grad_clip_threshold)
        optimizer.step()

        halflife = min(hp.ema_halflife, cur_nimg * hp.ema_rampup_ratio)
        beta = 0.5 ** (hp.total_batch_size / max(halflife, 1e-8))
        with torch.no_grad():
            for p_ema, p in zip(ema.parameters(), model.parameters()):
                p_ema.copy_(p.detach().lerp(p_ema, beta))
            for b_ema, b in zip(ema.buffers(), model.buffers()):
                b_ema.copy_(b)

        cur_nimg += hp.total_batch_size
        done = cur_nimg >= hp.training_duration
        running, n_running = running + step_loss, n_running + 1

        if due(cur_nimg, io.print_progress_freq, done, hp.total_batch_size):
            tick = time.time() - tick_time
            log.info("  ".join([
                f"samples {cur_nimg:>12,}", f"loss {step_loss:.4e}", f"loss_running_mean {running / n_running:.4e}",
                f"lr {lr:.3e}", f"total_sec {time.time() - start_time:<7.0f}", f"sec/tick {tick:<6.1f}",
                f"sec/sample {tick / max(cur_nimg - tick_nimg, 1):<7.4f}",
                f"cpu_gb {psutil.Process(os.getpid()).memory_info().rss / 2**30:<6.2f}",
                f"peak_gpu_gb {torch.cuda.max_memory_allocated(device) / 2**30:<6.2f}"]))
            running, n_running, tick_nimg, tick_time = 0.0, 0, cur_nimg, time.time()
            torch.cuda.reset_peak_memory_stats()

        if due(cur_nimg, io.validation_freq, done, hp.total_batch_size):
            t1 = time.time()
            val_loss, points = score(kind, ema, val_data, dataset.land_mask, device, amp_dtype, enable_amp, sel,
                                     per_point=True)
            if not math.isfinite(val_loss):
                raise RuntimeError(f"validation loss is {val_loss} at {cur_nimg:,} samples; state not saved")
            name = FILE_NAME[kind]
            at_checkpoint = due(cur_nimg, io.checkpoint_freq, done, hp.total_batch_size)
            raw_loss = ""
            if at_checkpoint:
                model.eval()
                raw_loss = f"{score(kind, model, val_data, dataset.land_mask, device, amp_dtype, enable_amp, sel):.6f}"
                model.train()
            if val_loss < best_loss:
                best_loss, best_nimg = val_loss, cur_nimg
                old = [os.path.join(paths["best"], f) for f in os.listdir(paths["best"])]
                for tag, net in (("ema", ema), ("raw", model)):
                    save_weights(net, os.path.join(paths["best"], f"{name}.{tag}.{cur_nimg}.pt"))
                for f in old:
                    os.remove(f)
            if at_checkpoint:
                for tag, net in (("ema", ema), ("raw", model)):
                    save_weights(net, os.path.join(paths["checkpoints"], f"{name}.{tag}.{cur_nimg}.pt"))
            steps = max(acc["steps"], 1)
            n_ok = max(acc["gn_finite"].item(), 1)
            with open(val_csv, "a", newline="") as fh:
                csv.writer(fh).writerow(
                    [cur_nimg, f"{val_loss:.6f}", raw_loss] + [f"{x:.6f}" for x in points] +
                    [f"{acc['loss_sum'] / steps:.6e}", f"{acc['gn_sum'].item() / n_ok:.4e}", f"{acc['gn_max'].item():.4e}",
                     int(acc["gn_bad"].item()), f"{lr:.3e}", int(min(hp.ema_halflife, cur_nimg * hp.ema_rampup_ratio)),
                     best_nimg, f"{best_loss:.6f}", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())])
            acc = {"loss_sum": 0.0, "steps": 0, "gn_sum": torch.zeros((), device=device),
                   "gn_max": torch.zeros((), device=device), "gn_finite": torch.zeros((), device=device),
                   "gn_bad": torch.zeros((), device=device)}
            log.info(f"validation  samples {cur_nimg:>12,}  val_loss {val_loss:.6f}"
                     + (f"  raw {raw_loss}" if raw_loss else "") + f"  best {best_loss:.6f} at {best_nimg:,}"
                     f"  ({time.time() - t1:.0f} s)")
            save_state()
            if cur_nimg - best_nimg >= io.patience:
                finish(f"early stopping at {cur_nimg:,} samples ({io.patience:,} without improvement)")
                return
            if done:
                finish(f"reached the maximum of {hp.training_duration:,} samples")
                return

        if Stop.requested:
            save_state()
            log.info(f"Stopped by a signal at {cur_nimg:,} samples; state saved, resume with the same command.")
            sys.exit(0)

    finish(f"reached the maximum of {hp.training_duration:,} samples")


if __name__ == "__main__":
    main()
