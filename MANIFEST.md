# Manifest: where each result of the paper comes from

For each table and figure: the script that makes it, the job file that ran it (`slurm/`), and the result file in this
repository. Output folders on our cluster were named after the job that wrote them (for example `bootstrap_70241`);
those names are kept below so that every number can be traced. Scores of CorrDet, CorrDiff and CorrFlow are means
over their two training runs unless stated otherwise.

## Models

| Run | Config | Chosen weights (EMA, lowest validation loss) | Training history |
|---|---|---|---|
| U-Net, seed 0 | `conf/vietnam_unet.yaml` | `UNet.ema.1800192.pt` | `results/training/unet_s0_*` |
| CorrDet, seeds 0, 1 | `conf/vietnam_corrdet.yaml` | `DetUNet.ema.700160.pt`, `DetUNet.ema.600064.pt` | `results/training/corrdet_s*` |
| CorrDiff, seeds 0, 1 | `conf/vietnam_corrdiff.yaml` | `EDMPrecondSR.ema.9800192.pt`, `EDMPrecondSR.ema.13000192.pt` | `results/training/corrdiff_s*` |
| CorrFlow, seeds 0, 1 | `conf/vietnam_corrflow.yaml` | `FlowUNet.ema.17600000.pt`, `FlowUNet.ema.16400128.pt` | `results/training/corrflow_s*` |
| Controlled experiment, seed 0 | `conf/vietnam_synthetic_corrflow.yaml`, `conf/vietnam_synthetic_corrdiff.yaml` | `FlowUNet.ema.19900160.pt`, `EDMPrecondSR.ema.19900160.pt` | `results/training/synthetic_*` |

Weight files of the v2.0 release and their SHA-256 (also in `SHA256SUMS.txt`):

| File | SHA-256 |
|---|---|
| `corrdet_s0_DetUNet.ema.700160.pt` | `5e51a28e9bd2d1edc22197e2ebecf6f0cd4845d1299d64d2d8580bb29a77ffbc` |
| `corrdet_s1_DetUNet.ema.600064.pt` | `d3a55f02186e7abfada9157c36b42edc6bd275b6b139efc81947ae9b19d3aae0` |
| `corrdiff_s0_EDMPrecondSR.ema.9800192.pt` | `8778a4494fd65ee90d81ccbf8c8a2b3802936bc0b4ebb3f273a3a5b973ccb279` |
| `corrdiff_s1_EDMPrecondSR.ema.13000192.pt` | `7e79d2c9d22f7b8151b363e7b9fd8f6911bf0bc05615c169fd95854a913f3c15` |
| `corrflow_s0_FlowUNet.ema.17600000.pt` | `3013f4c2e6f07f351ab39eb663d9face8105adb1108b9d23057b1ebdf9ed2e27` |
| `corrflow_s1_FlowUNet.ema.16400128.pt` | `bde46d7e63843b0060ff5b823abd8eb284100d6d08ed98f8d8351310dc922907` |
| `synthetic_corrdiff_s0_EDMPrecondSR.ema.19900160.pt` | `88d876bafbb2d5792a5f4b147105e87354cd1de3b50bbd04022f08c9143e6420` |
| `synthetic_corrflow_s0_FlowUNet.ema.19900160.pt` | `e7074afacc2173c46a55e50c347413b25ee87371b26434eecbcc67734541b0d5` |
| `unet_s0_UNet.ema.1800192.pt` | `de4714438e1ea50e1bef1d917497b258bf712ef6f6f5b418379a416277d96b0a` |

All runs: `training/train.py` with `slurm/train.slurm`; the training procedure is `conf/training/vietnam.yaml` and
validation is `conf/vietnam_selection.yaml`. The weights are in the v2.0 release (see `README.md`).

## Main text

| Item | Content | Script | Job file | Result files |
|---|---|---|---|---|
| Figure 1, Figure 2 | method and experiment diagrams | drawn in the paper (TikZ) | | |
| Figure 3 | study area, heavy-rain frequency, basins | `evaluation/study_area_data.py`, `study_area_figure.py` | `data_section.slurm` | |
| Table 1 | ERA5-Land and ERA5 against IMERG and GSMaP | `evaluation/reference_quality.py`, `bootstrap.py`, `period_tags.py` | `satellites.slurm`, `table1.slurm` | `results/data/target_quality/` |
| Table 2 | annual statistics | `evaluation/data_facts.py` | `data_section.slurm` | `results/data/annual_stats.csv`, `facts.json` |
| Tables 3-6 | accuracy, RMSE/bias/twCRPS, intensity classes, ensemble and spatial scores | `evaluation/predict.py`, `score_sets.py`, `bootstrap.py`, `paper_tables.py` | `predict_2025.slurm`, `score_2025.slurm`, `bootstrap_2025.slurm` | `results/bootstrap/main_*_era5land.csv`, `results/tables/main_text/` |
| Figure 4 | rank histograms and reliability | `evaluation/results_figures.py --figures calibration` | `results_figures.slurm` | `results/calibration/` |
| Figure 5 | controlled experiment | `evaluation/synthetic_calibration.py`, `synthetic_eval.py`, `results_figures.py --figures controlled` | `calibrate_synthetic.slurm`, `synthetic_eval.slurm` | `results/controlled_experiment/` |
| Table 7, Figure 6 | step sweep and latency | `evaluation/timing.py`, `bootstrap.py`, `results_figures.py --figures tradeoff costtable` | `timing.slurm`, `bootstrap_2025.slurm` | `results/timing/`, `results/bootstrap/steps_*.csv`, `results/tables/main_text/costtable_rows.tex` |
| Figure 7 | power spectra | `evaluation/results_figures.py --figures spectra` | `results_figures.slurm` | |
| Table 8 | scores against IMERG and GSMaP | `evaluation/score_sets.py`, `bootstrap.py`, `paper_tables.py` | `score_2025.slurm`, `bootstrap_2025.slurm` | `results/bootstrap/main_*_{imerg,gsmap}.csv` |
| Table 9, Figure 8 | daily basin scores; per-basin differences and the case-3 basin | `evaluation/basins.py`, `basin_scores.py`, `independent_bootstrap.py`, `basin_figure.py` | `basins.slurm`, `basin_scores.slurm`, `independent_bootstrap.slurm` | `results/basins_gauges/` |
| Noise test (Section 5.2) | β, γ(t), G(t) | `evaluation/noise_test.py` | `euler100_noise.slurm` | `results/noise_test/noise_summary.csv` |
| Paired differences quoted in the text | all comparisons | `evaluation/paper_tables.py` | | `results/tables/main_text/facts.txt` |

## Appendices

| Item | Content | Script | Job file | Result files |
|---|---|---|---|---|
| Table A.1 | checks of the stored data | `preprocessing/check_data.py`, `check_alignment.py`, `check_final.py` | `check_data.slurm` | `results/data/check_*.json` |
| Appendix A | satellite grid and time checks | `evaluation/check_satellites.py` | `satellites.slurm` | `results/data/check_satellites.json` |
| Table B.1, Figure B.1 | training runs and loss curves | `training/train.py`, `selection/plot_curves.py` | `train.slurm` | `results/training/` |
| Tables B.2, B.3 | CorrDiff sampler, checkpoint check, precision | `selection/validation_report.py` | `validation.slurm`, `validation_scores.slurm` | `results/validation/report.md` |
| Table C.1, Figures C.1-C.3 | three hourly cases | `evaluation/case_figures.py` | | `results/cases/case_scores.csv` |
| Table D.1 | rain gauges | `evaluation/gauges.py`, `independent_bootstrap.py`, `paper_tables.py` | `gauges.slurm`, `independent_bootstrap.slurm` | `results/basins_gauges/gauges_summary.csv`, `independent.csv`; station codes in `data/hii_stations.csv` |
| Tables E.1, E.2 | basin scores of every run; shuffled aggregation | `evaluation/basin_scores.py --shuffle-members 2026`, `independent_bootstrap.py --shuffle-members 2026`, `appendix_tables.py` | `basin_scores.slurm`, `independent_bootstrap.slurm` (`SHUFFLE=2026`) | `results/basins_gauges/independent_shuffled*.csv`, `results/tables/appendix/` |
| Tables F.1-F.4, F.6, F.7 | scores of every run, twCRPS, squared error by class, CHIRPS, Brier, five-day blocks | `evaluation/appendix_tables.py` | | `results/bootstrap/`, `results/tables/appendix/` |
| Table F.5 | ROC area of continuous outputs | `evaluation/continuous_auc.py`, `appendix_tables.py --auc` | `continuous_auc.slurm` | `results/roc/continuous_auc.csv` |
| Appendix G | score definitions | `evaluation/scores.py`, `bootstrap.py` | | |

## Evaluation hours, basins, stations

| File | Content |
|---|---|
| `data/hours/broad.json` | the broad sample: 1,497 training, 1,000 validation and 1,999 evaluation hours (UTC, hour-ending) |
| `data/hours/heavy_2025.json` | the 2,711 heavy-rain hours of 2025 and τ99 |
| `data/hours/sample_idxs.json` | the original definition of the broad sample, from which `data_facts.py` writes `broad.json` |
| `data/hours/extreme_meta.json` | an earlier heavy-hour definition (τ = 3.3122 mm/hr, on the first version of the dataset), used only by `preprocessing/check_final.py` to check that the first dataset reproduces it; the paper's heavy-rain hours are `heavy_2025.json` (τ = 3.3127 mm/hr) |
| `data/stats.json`, `runs/<run>/stats.json` | the normalization of the dataset (means and standard deviations of log1p rain on 2017-2023 land cells), the same for every run |
| `data/basins_level5.csv` | the 38 HydroBASINS level-5 basins (ID, area) |
| `data/hii_stations.csv` | the codes of the 189 HII stations used and their share of valid hours in 2025; their coordinates are in HII's station metadata (README, section 4), from which `evaluation/gauges.py` reads them |

## What can be rerun from what

| Needs | Results |
|---|---|
| this repository only (`results/`) | Tables 3-6, 8, 9 and D.1 and the paired differences quoted in the paper (`paper_tables.py`; see README, section 1) |
| the dataset (built from ERA5 and ERA5-Land) and the v2.0 weights | the predictions, and from them Tables 3-6, the per-run and appendix scores, Figures 4-7, the cases (Appendix C), the noise test and the ROC table; Table 7 also needs timing on a comparable GPU |
| also IMERG, GSMaP, CHIRPS, HydroBASINS and the HII files (README, section 4) | Table 1 (from the data alone), and from the predictions Tables 8, 9 and D.1, Figure 8 and Appendix E |
| retraining (one U-Net, two runs of each corrector, one run of each synthetic generator) | the weights themselves, Table B.1 and Figure B.1 |

## Notes

- `evaluation/results_figures.py` and `basin_figure.py` read the folders written by our jobs under `$CORRFLOW_OUT`
  (for example `bootstrap_70034`, `timing_69945`, `synthetic_eval_69725`, `figures_70038`), as named in the constants
  at the top of each script. To redraw a figure from your own runs, set these constants to your folders.
- The daily basin scores use 364 complete UTC days of 2025 (hour ending at T counted for the day of T - 1 h; the
  last day lacks the hour ending at 00 UTC on 1 January 2026) and the CHIRPS scores 71 complete calendar pentads.
- The bootstrap tables in `results/bootstrap/` and `results/basins_gauges/` are the stored outputs of
  `bootstrap.py` and `independent_bootstrap.py`; rebuilding the tables from them does not recompute the intervals.
