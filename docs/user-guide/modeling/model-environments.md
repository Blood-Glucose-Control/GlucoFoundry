# Model environments

Each model family has its own environment, `.venvs/<family>/`, built by
`scripts/setup_model_env.sh`. The commands that work for every family are in
[Environment Setup](../../contributing.md#environment-setup). This page covers
the families that need more than that.

## TimeGrad

Environment: `.venvs/timegrad`, on Python 3.11.

TimeGrad's library, pytorchts 0.6.0, needs pandas<2 and numpy<2, and this
project asks for Python>=3.12 and pandas>=2.3, so the project cannot be installed
next to it. Most families are extras of the project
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
  `timegrad` job of the model-tests workflow checks this.
- On CPU, TimeGrad is slow on many threads. Prediction always runs on one torch
  thread. For training, set `OMP_NUM_THREADS` to a small number: four training
  batches of the smallest network took 2.6 s on 1 thread, 2.0 s on 4 and 76 s
  on 32, on a 32-core machine with about 20 cores busy. On a GPU the thread
  count does not matter.

## Toto

Environment: `.venvs/toto`, on Python 3.12.

Toto's library, toto-ts 0.2.0, needs exactly pandas 2.2.3, numpy 1.26.4 and torch
2.7.0, and this project asks for pandas>=2.3. Its packages are therefore under
`[dependency-groups]`, like TimeGrad's, and the script puts the repository on the
environment's path instead of installing it.

```bash
source scripts/setup_model_env.sh toto
make test-toto
```

The torch 2.7.0 that pip installs by default has no support for NVIDIA Blackwell
GPUs, such as the RTX 50 series and the RTX PRO 6000 Blackwell. It stops there
with "no kernel image is available for execution on the device". For those GPUs,
build the environment with the CUDA 12.8 version of the same torch:

```bash
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu128 \
  bash scripts/setup_model_env.sh toto
```
