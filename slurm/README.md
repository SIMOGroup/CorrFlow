# Slurm jobs

These are the job files of the paper's runs on our cluster, kept as a record of how each result was made
(partitions, GPU types and paths are ours; adapt them to run elsewhere). Submit from the repository root. Logs go to `logs/`: `jobs/<job id>_<name>.log` (one per job, newest last) and
`runs/<model>_s<seed>.log` (one per run, appended across requeues).

| File | Runs |
|---|---|
| `train.slurm` | Any models, one per GPU (`training/train.py`, `conf/vietnam_<model>.yaml`); `RUNS`, `UNET`, `SMOKE=1`. Resumes and requeues itself; finished runs are skipped |
| `check_training.slurm` | Checks `train.py` before real runs: every model trains, exact resume, early stopping |
| `select.slurm` | Re-scores the 1 M checkpoints of finished runs, EMA or raw weights (the same validation as during training) |
| `build_dataset.slurm`, `check_data.slurm` | Builds the dataset from the raw files; checks a dataset against them (CPU) |
| `download_chirps.slurm` | CHIRPS daily rainfall from Earth Engine (CPU) |
| `calibrate_synthetic.slurm` | Scale of the synthetic residual for the controlled experiment (CPU) |

Every job saves its commit, diff, scripts and configs under
`$CORRFLOW_PROVENANCE/<job>_<job id>/`.


