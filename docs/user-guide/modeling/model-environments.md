# Model environments

Each model family has its own environment, `.venvs/<family>/`, built by
`scripts/setup_model_env.sh`. The commands that work for every family are in
[Environment Setup](../../contributing.md#environment-setup). This page covers
the families that need more than that.

## TimeGrad

Environment: `.venvs/timegrad`, on Python 3.11.

TimeGrad's library, pytorchts 0.6.0, needs pandas<2 and numpy<2, and this
project asks for Python>=3.12 and pandas>=2.3, so the project cannot be installed
next to it. The other families are extras of the project
(`[project.optional-dependencies]` in `pyproject.toml`), which would bring in
those requirements. TimeGrad's packages are under `[dependency-groups]` instead.

```bash
source scripts/setup_model_env.sh timegrad
make test-timegrad
```

The script installs that group on Python 3.11 and puts the repository on the
environment's path instead of installing it. It needs `python3.11` on `PATH`,
or `uv` with a Python 3.11 (`uv python install 3.11`).

- Code that TimeGrad imports has to run on Python 3.11 and pandas 1.5. The
  `timegrad` job of the model-tests workflow runs TimeGrad's own tests and those
  of the nocturnal study's `demographics.parquet`. The rest of the core test
  suite does not run on pandas 1.5.
- Build datasets in the core environment (`.venv`), not in this one. Several
  loaders parse dates in a way pandas 1.5 does not support. Most of them stop
  with an error, but Tamborlane comes back with no patients and only warnings.
  TimeGrad can read a dataset that the core environment has built.
- On CPU, TimeGrad is slow on many threads. Prediction always runs on one torch
  thread. For training, set `OMP_NUM_THREADS` to a small number: four training
  batches of the smallest network took 2.6 s on 1 thread, 2.0 s on 4 and 76 s
  on 32, on a 32-core machine with about 20 cores busy. On a GPU the thread
  count does not matter.
