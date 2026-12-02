# `example` — reproducibility smoke experiment

A deliberately tiny, self-contained experiment recipe that proves a fresh clone
of GlucoFoundry can install and run an experiment **end to end on the base
dependencies** — no dataset download and no model-family virtual environment.

It follows the standard recipe pattern (`register.py`, `episodes.py`, `eval.py`,
`summarize.py`) and is auto-discovered by the experiment registry, so it also
serves as a minimal worked example for forks.

## What it does

1. Generates deterministic **synthetic CGM** data (`data.py`, NumPy only).
2. Splits each subject's series temporally into train/test (`splitting.py`).
3. Builds context/forecast windows (`episodes.py`).
4. Builds two forecasters from the base-dependency `src/models/baselines`
   family via the model registry: a zero-shot **`naive_last`** baseline and a
   **trained `linear`** Ridge. Only the Ridge trains (on `train_df`); it builds
   its own `(context -> horizon)` windows internally.
5. Computes `rmse` / `mae` for each model (`eval.py`, via the family's
   `predict`).
6. Writes one run directory per model, an aggregated `summary.csv`, and a
   `forecast_comparison.png` plot (`run.py`, `summarize.py`, `plotting.py`).

## Run it

```bash
make smoke
# or, directly:
python -m experiments.example.run
```

Artifacts are written under `experiments/example/results/example_forecasting/…`
(or under `GLUCOFOUNDRY_ARTIFACTS_ROOT` when that is set). The
`reproducibility.yml` CI workflow runs this on a fresh checkout and asserts the
artifacts are produced.

## Sample output

A committed snapshot lives in [`sample_output/`](./sample_output/) so you can see
the result without running anything: the trained `linear` Ridge model
(rmse ≈ 4.1) clearly beats the `naive_last` baseline (rmse ≈ 16.7), with the
forecast-vs-actual plot in `sample_output/forecast_comparison.png`.

## Optuna sweep (the toolkit's core workflow)

The example also wires a real hyperparameter sweep to the shared HPO engine
(`src/workflows/hpo/engine.py`), tuning the Ridge `alpha`:

```bash
make smoke-hpo
# or, directly:
python -m experiments.example.hpo.ridge.study run --n-trials 20
python -m experiments.example.hpo.ridge.study run --n-trials 5 --smoke
```

The sweep's Optuna journal lives under
`experiments/example/results/optuna/` (gitignored).

## What it reuses from `src/`

The recipe leans on core toolkit utilities rather than re-implementing them:

- `src/experiments/registry.py` — `ExperimentSpec`, `register_experiment`, `get_experiment_paths`
- `src/experiments/base/experiment.py` — `ExperimentSummarizer`
- `src/workflows/hpo/engine.py` — the shared Optuna sweep engine (`StudySpec`, `run_main`)
- `src/models/baselines/` — the base-dependency `baselines` model family
  (`naive_last` + a trainable `linear` Ridge), built through the model registry
  (`src/models/base/registry.py`)
- `src/evaluation/metrics/regression.py` — `compute_regression_metrics`
- `src/data/preprocessing/data_splitting.py` — `split_multipatient_dataframe`

Rather than keeping its own baselines, the example now builds the
`src/models/baselines` family directly. That family depends only on NumPy and
scikit-learn — no AutoGluon, GPU, or weight downloads — so the reproducibility
smoke still runs on the base install with no model-family virtual environment.
