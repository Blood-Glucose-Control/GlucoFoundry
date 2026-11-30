# `example` — reproducibility smoke experiment

A deliberately tiny, self-contained experiment recipe that proves a fresh clone
of GlucoFoundry can install and run an experiment **end to end on the base
dependencies** — no dataset download and no model-family virtual environment.

It follows the standard recipe pattern (`register.py`, `episodes.py`, `eval.py`,
`summarize.py`) and is auto-discovered by the experiment registry, so it also
serves as a minimal worked example for forks.

## What it does

1. Generates deterministic **synthetic CGM** data (`data.py`, NumPy only).
2. Splits each subject's series temporally into train/test (`run.py`).
3. Builds context/forecast windows (`episodes.py`).
4. **Trains** a simple linear model (`models.py`, scikit-learn `Ridge`) on the
   training windows and compares it against a **carry-forward** baseline
   (`baselines.py`).
5. Computes `rmse` / `mae` for each model (`eval.py`).
6. Writes one run directory per model plus an aggregated `summary.csv`
   (`run.py`, `summarize.py`).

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
