# Model environments

Each model family has its own environment, `.venvs/<family>/`, built by
`scripts/setup_model_env.sh`. The commands that work for every family are in
[Environment Setup](../../contributing.md#environment-setup). This page covers
the families that need more than that.

## TimeGrad

Environment: `.venvs/timegrad`, on Python 3.11.

TimeGrad is the one family that is not a dependency group. Its library,
pytorchts 0.6.0, needs pandas<2 and numpy<2, and this project asks for
Python>=3.12 and pandas>=2.3, so the project cannot be installed next to it.

```bash
source scripts/setup_model_env.sh timegrad
make test-timegrad
```

The script builds a Python 3.11 environment from
`scripts/requirements-timegrad.txt` and puts the repository on the
environment's path instead of installing it. It needs `python3.11` on `PATH`,
or `uv` with a Python 3.11 (`uv python install 3.11`).

- Code that TimeGrad imports has to run on Python 3.11 and pandas 1.5. The
  `timegrad` job of the model-tests workflow checks this.
- On CPU, TimeGrad is slow on many threads. Prediction always runs on one torch
  thread. For training, set `OMP_NUM_THREADS` to a small number: four training
  batches of the smallest network took 2.6 s on 1 thread, 2.0 s on 4 and 76 s
  on 32, on a 32-core machine with about 20 cores busy. On a GPU the thread
  count does not matter.
