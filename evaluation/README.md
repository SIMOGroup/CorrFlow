# Evaluation

Everything that produces a number, table or figure of the paper (see `../MANIFEST.md`). Every script reads the
dataset of `conf/dataset/vietnam.yaml` through `paths.py`, the training runs from `$CORRFLOW_RUNS` and writes to
`$CORRFLOW_OUT`. The 2025 evaluation year is opened (`--allow-test`) only after every checkpoint and sampler setting is
fixed on the 2024 validation hours.

## Data section

| Script | Produces |
|---|---|
| `data_facts.py` | annual statistics, τ99, the 2025 evaluation hours (`../data/hours/`) |
| `year_consistency.py` | ERA5 vs ERA5-Land spatial correlation by month (the 1 July – 17 November 2024 mismatch) |
| `check_satellites.py` | checks of IMERG and GSMaP before use: grid, time labels, alignment |
| `reference_quality.py`, `period_tags.py` | ERA5-Land and ERA5 against IMERG and GSMaP, outside the 2024 mismatch |
| `study_area_data.py`, `study_area_figure.py` | the study-area figure |

## Results

| Script | Produces |
|---|---|
| `predict.py` | the members of every model and sampler (GPU) |
| `timing.py` | the latency of every setting, in one job on one GPU, with the same code as the predictions |
| `score_sets.py`, `scores.py` | per-hour scores against ERA5-Land, IMERG or GSMaP |
| `bootstrap.py` | scores with 95% day-block intervals and paired differences; `check_exceedance.py` checks the derived scores |
| `calibration_check.py` | ranks, coverage and exceedance probabilities on wet cells |
| `noise_test.py` | noise cancellation of the trained velocity (β, γ(t), G(t)) |
| `continuous_auc.py` | ROC area of continuous outputs next to the probability-based area |
| `basins.py`, `basin_scores.py` | basin weights and daily basin scores against ERA5-Land, IMERG, GSMaP and CHIRPS |
| `gauges.py`, `check_gauge_flags.py` | every method against the HII hourly rain gauges |
| `independent_bootstrap.py` | intervals for the basin and gauge scores |
| `synthetic_calibration.py`, `synthetic_eval.py` | the controlled experiment with a known spread |
| `paper_tables.py`, `appendix_tables.py` | the rows of every table, from the result files |
| `results_figures.py`, `basin_figure.py`, `case_figures.py` | the result figures |

## Shared modules

| Module | Holds |
|---|---|
| `paths.py` | where the dataset, evaluation hours, raw ERA5 and satellite files are; the hours of each split |
| `sampling.py` | how each model and sampler makes its members (noise, precision, solvers) |
| `era5.py` | ERA5 bilinearly interpolated in mm/hr to the target grid |
| `independent.py` | IMERG and GSMaP on the target grid and hours |
| `gshhg.py` | GSHHG coastlines for the maps |
