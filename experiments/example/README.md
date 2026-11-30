# `example` — reproducibility smoke experiment

A deliberately tiny, self-contained experiment recipe that proves a fresh clone
of GlucoFoundry can install and run an experiment **end to end on the base
dependencies** — no dataset download and no model-family virtual environment.

It follows the standard recipe pattern (`register.py`, `episodes.py`, `eval.py`,
`summarize.py`) and is auto-discovered by the experiment registry, so it also
serves as a minimal worked example for forks.

## What it does

1. Generates deterministic **synthetic CGM** data (`data.py`, NumPy only).
2. Builds non-overlapping context/forecast windows (`episodes.py`).
3. Scores a **carry-forward** baseline (`baselines.py`) — last value repeated.
4. Computes `rmse` / `mae` (`eval.py`).
5. Writes run artifacts and a `summary.csv` (`run.py`, `summarize.py`).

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
