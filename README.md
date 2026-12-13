# CorrFlow: one-step residual flow matching for probabilistic precipitation downscaling

Code, evaluation hours, result tables and trained models of the paper *One-step residual flow matching for
probabilistic precipitation downscaling: accuracy, dispersion and cost.*

CorrFlow keeps the two-stage residual decomposition of CorrDiff (a regression U-Net for the central field, plus a
generative corrector for the residual) and replaces the diffusion corrector with conditional flow matching on the
same backbone and conditioning pathway (each method keeps its own objective, preconditioning and sampler). The paper
downscales hourly ERA5 precipitation (0.25°) to ERA5-Land (0.1°) over a Vietnam-centered domain and compares, on
2025: bilinear interpolation, the U-Net alone, CorrDet (a deterministic residual corrector), CorrDiff (50 Heun steps)
and CorrFlow (one Euler step, and more in a step sweep).

`MANIFEST.md` maps every table and figure of the paper to the script, job file, result file and weights behind it.

**Limitations.** One-step CorrFlow is strongly under-dispersed: it is a fast residual-mean corrector, and its
ensemble should not be used as calibrated uncertainty. More steps improve the spread but do not make it calibrated.
The weights were trained on this domain's grid and normalization. Gains against ERA5-Land, the training target, do
not establish better agreement with observed rainfall, runoff or streamflow.

## Layout

    conf/           every setting: one config per model (vietnam_<model>.yaml), the networks (model/), the data
                    (dataset/), the training procedure shared by every model (training/vietnam.yaml), the
                    controlled experiment (synthetic/), validation and checkpoint selection (vietnam_selection.yaml)
    preprocessing/  download ERA5, ERA5-Land, IMERG, GSMaP, CHIRPS and HydroBASINS; build the dataset
                    (build_dataset.py, the only builder of the paper's dataset) and check it (check_*.py)
    training/       train.py (one procedure for every model), models.py, losses.py, dataset.py,
                    synthetic_residual.py (controlled experiment)
    selection/      validation loss (the same code during training and when re-scoring checkpoints), loss figures
    evaluation/     predictions, scores, bootstrap intervals, basins, gauges, noise test, controlled experiment,
                    timing, and every table and figure (evaluation/README.md)
    slurm/          the job files of the paper's runs on our cluster, kept as a record (see "Paths")
    runs/           the config and normalization of every trained run (the weights are in the v2.0 release)
    data/           the 2025 evaluation hours, the 38 basins, the codes of the 189 rain gauges, the normalization
    results/        the result tables behind the paper (CSV, JSON) and the LaTeX rows of its tables

## 1. Inspect the results (no data, no GPU)

The seven result tables built by `paper_tables.py` (Tables 3-6, 8, 9 and D.1) and the paired differences quoted in
the paper can be rebuilt from `results/` with the Python standard library alone:

    python evaluation/paper_tables.py --boot results/bootstrap --independent results/basins_gauges --out reproduced_tables
    diff -r reproduced_tables results/tables/main_text      # only costtable_rows.tex is extra in results/

This rebuilds the tables from the stored scores and intervals; it does not recompute the bootstrap, which needs the
predictions (section 6). The other tables and figures need the inputs listed for them in `MANIFEST.md`.

## 2. Setup

Tested on Linux with Python 3.10, PyTorch 2.1.2 and CUDA 12.1 on NVIDIA H100 GPUs; predictions also run on CPU.

    python3.10 -m venv .venv && . .venv/bin/activate
    pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
    pip install -r requirements.txt
    pip check

CorrDiff's networks and samplers come unchanged from NVIDIA's released code, `nvidia-modulus==0.9.0` (now
PhysicsNeMo), installed from PyPI. The CorrFlow and CorrDet networks (`training/models.py`) and all four losses
(`training/losses.py`) are in this repository.

## 3. Paths

Every script and config reads its locations from environment variables, with placeholders as defaults:

    export CORRFLOW_DATA=/absolute/path/to/data       # parent of vietnam_tp_v2/ (the dataset) and of the raw files
    export CORRFLOW_RUNS=$PWD/runs                    # one folder per trained run, <model>_s<seed>
    export CORRFLOW_OUT=/absolute/path/to/outputs     # predictions, scores, bootstrap tables, figures
    export EE_PROJECT=your-earth-engine-project       # only for the Earth Engine downloads

`$CORRFLOW_DATA` holds `vietnam_tp_v2/` (written by `build_dataset.py`), `vietnam/input_tp` and `vietnam/output`
(raw ERA5 and ERA5-Land), `independent/` (IMERG, GSMaP, CHIRPS, HII) and `hydrobasins/`.

The job files in `slurm/` are the records of the paper's runs on our cluster. They also use `CORRFLOW_CODE`,
`CORRFLOW_VENV`, `CORRFLOW_LOGS` and `CORRFLOW_PROVENANCE`, name our partitions and GPU types, and refer to output
folders named after our jobs (for example `bootstrap_70241`). They show how each result was made; to run elsewhere,
use the Python commands below or adapt the job files.

## 4. Data

| | Product | Resolution | Source |
|---|---|---|---|
| Input | ERA5 hourly total precipitation | 0.25° | Copernicus Climate Data Store |
| Target | ERA5-Land hourly total precipitation | 0.1° | Copernicus Climate Data Store |
| External references | IMERG V07 Final run; GSMaP v8, gauge-adjusted | 0.1° | Google Earth Engine |
| Basin totals | CHIRPS v2.0 daily (as pentads); HydroBASINS v1 level 5 | 0.05°; polygons | Google Earth Engine |
| Rain gauges | Hydro-Informatics Institute (HII), Thailand, hourly | stations | HII open data |

Domain 5.9–25.0°N, 102.1–118.0°E (192 x 160 cells at 0.1°, 11,870 land cells). Training 2017–2023, validation 2024
(only the 5,424 hours outside 1 July–17 November 2024, when ERA5 was re-run), evaluation 2025. Disk space: the raw ERA5
and ERA5-Land files take about 5 GB, the dataset about 30 GB, and the predictions of one model and sampler for every
hour of 2025 about 5 GB.

    python preprocessing/download.py                       # ERA5 and ERA5-Land; a CDS account and ~/.cdsapirc
    python preprocessing/build_dataset.py --out $CORRFLOW_DATA/vietnam_tp_v2
    python preprocessing/check_data.py --data $CORRFLOW_DATA/vietnam_tp_v2 --rules v2 --out checks
    python preprocessing/download_independent.py --product imerg --end 2025-10-01
    python preprocessing/download_independent.py --product gsmap
    python preprocessing/download_independent.py --product chirps
    python preprocessing/download_basins.py --out $CORRFLOW_DATA/hydrobasins

The Earth Engine downloads need `earthengine authenticate` once and a Google Cloud project registered for Earth
Engine (`EE_PROJECT` or `--project`). IMERG is used only where both half-hours are Final run; the paper's Final-run
data end on 30 September 2025, so `--end 2025-10-01` keeps the paper's sample even if later months become Final.

The HII gauge records come from HII's open data and are placed unchanged in `$CORRFLOW_DATA/independent/hii`:

| File | Download |
|---|---|
| `main_station_metadata.csv` | https://tiservice.hii.or.th/opendata/data_catalog/hourly_rain/0all_stn_metadata.csv |
| `main_hourly_2025.zip` | https://tiservice.hii.or.th/opendata/data_catalog/hourly_rain/0zip_file/2025.zip |
| `mou_hourly_2025.zip` | https://tiservice.hii.or.th/opendata/data_catalog_mou/hourly_rain_mou/0zip_file/2025.zip |

`data/hours/` holds the evaluation hours of the paper: `broad.json` (the month-stratified random sample) and
`heavy_2025.json` (the 2025 hours whose spatial 99th percentile exceeds τ99 = 3.3127 mm/hr, shown as 3.31 in the
paper), written by `evaluation/data_facts.py` from `sample_idxs.json`.

## 5. Using the trained models

1. Download the weights of the [v2.0 release](https://github.com/SIMOGroup/CorrFlow/releases/tag/v2.0) and check
   them: `sha256sum -c SHA256SUMS.txt` (also in this repository).
2. Put each file in `runs/<run>/best/` under its checkpoint name, without the `<run>_` prefix, for example
   `runs/corrflow_s0/best/FlowUNet.ema.17600000.pt`. `runs/<run>/` already holds the run's `config.yaml`, which
   rebuilds the network, and `stats.json`, its normalization. A corrector loads the U-Net it was trained on from
   `runs/unet_s0/best/`.
3. Build the dataset as in section 4: the networks take its ERA5 input and land mask, and prediction stops if the
   dataset's normalization differs from the run's.
4. Predict, for example the 2025 evaluation hours with one-step CorrFlow:

       python evaluation/predict.py --run runs/corrflow_s0 --split test --allow-test

   `--device cpu` runs without a GPU (the noise then differs from the GPU's, so members differ from ours while the
   ensemble mean stays close), `--limit N` keeps the first N hours, and `--steps`, `--solver` and `--members` change
   the sampler. Members are written in mm/hr to `$CORRFLOW_OUT/predictions/<name>/`. A folder that holds
   predictions with other settings (or other weights, checked by SHA-256) is refused; use another `--out` or
   `--name`, or `--overwrite`, which first clears that folder.
5. Score and bootstrap, for example one-step CorrFlow against CorrDiff on the broad sample:

       python evaluation/predict.py --run runs/corrdiff_s0 --split test --allow-test
       python evaluation/score_sets.py --split test --allow-test \
           --method corrflow_s0_euler1=preds:$CORRFLOW_OUT/predictions/corrflow_s0_euler1 \
           --method corrdiff_s0_heun50=preds:$CORRFLOW_OUT/predictions/corrdiff_s0_heun50
       python evaluation/bootstrap.py --split test --subset sample --method corrflow_s0_euler1 \
           --method corrdiff_s0_heun50 --compare corrflow_s0_euler1:corrdiff_s0_heun50 --out sample_scores.csv

## 6. Reproducing the paper

Each script documents its options at the top; `MANIFEST.md` names the script and job file of every result.

1. **Train** one U-Net (seed 0), then two runs of each corrector (seeds 0 and 1) on its frozen output, all with one
   procedure (`conf/training/vietnam.yaml`: early stopping on the validation loss, EMA weights, at most 20 million
   samples); the controlled experiment trains one run of each generator on a synthetic residual:

       python training/train.py --config-name vietnam_unet run.out_dir=$CORRFLOW_RUNS/unet_s0 training.seed=0
       python training/train.py --config-name vietnam_corrflow run.out_dir=$CORRFLOW_RUNS/corrflow_s0 training.seed=0 \
           training.io.regression_checkpoint_path=$CORRFLOW_RUNS/unet_s0/best/UNet.ema.1800192.pt

   and likewise `vietnam_corrdet`, `vietnam_corrdiff`, `vietnam_synthetic_corrflow` and `vietnam_synthetic_corrdiff`.
   Each run keeps its EMA weights with the lowest validation loss in `best/`. Non-finite gradients would be set to
   finite values before each step (as in CorrDiff's code); this never happened in the paper's runs (column
   `nonfinite_grad_steps` of `results/training/*_val_history.csv`). A retrained U-Net may choose another
   checkpoint: pass the file in its `best/` to the correctors.
2. **Validation checks** on 2024 only (`selection/validation_report.py`): the CorrDiff sampler, the checkpoint
   check and the precision.
3. **Predict 2025** (`evaluation/predict.py`): 16 members, member k from noise seed k; the evaluation year opens
   only with `--allow-test`.
4. **Score** (`evaluation/score_sets.py`) against ERA5-Land, IMERG and GSMaP, then **bootstrap**
   (`evaluation/bootstrap.py`): 95% day-block intervals and paired differences, two-run means.
5. **Basins and gauges**: `evaluation/basins.py`, `basin_scores.py`, `gauges.py`, `independent_bootstrap.py`.
6. **Controlled experiment**: `evaluation/synthetic_calibration.py`, then `synthetic_eval.py`.
7. **Noise test, timing, calibration, ROC**: `noise_test.py`, `timing.py`, `calibration_check.py`,
   `continuous_auc.py`.
8. **Tables and figures**: `paper_tables.py`, `appendix_tables.py`, `results_figures.py`, `basin_figure.py`,
   `case_figures.py`, `study_area_figure.py`, `selection/plot_curves.py`.

## Trained models

The v2.0 release holds the weights used in the paper, each the EMA weights chosen by the validation loss (about
42 MB each): the U-Net (seed 0), CorrDet, CorrDiff and CorrFlow (seeds 0 and 1), and the two runs of the controlled
experiment (seed 0, trained on a synthetic residual). Each file name is `<run>_<checkpoint name>`.

## Earlier version

The code and checkpoints of an earlier version of this work, built on a patched copy of Modulus, are at the
[v1.0 tag and release](https://github.com/SIMOGroup/CorrFlow/releases/tag/v1.0). The paper uses the present version.

## License and citation

The code is licensed under the Apache License 2.0 (`LICENSE`); it does not include NVIDIA's code, which is
installed from PyPI under its own license. The data sources keep their own terms; the trained
weights and the files in `data/` and `results/` are described in `DATA_LICENSES.md`. `CITATION.cff` gives the
citation.
