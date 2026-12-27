# GlucoFoundry

[![CI](https://github.com/Blood-Glucose-Control/GlucoFoundry/actions/workflows/cicd.yml/badge.svg)](https://github.com/Blood-Glucose-Control/GlucoFoundry/actions/workflows/cicd.yml)
[![Docs](https://github.com/Blood-Glucose-Control/GlucoFoundry/actions/workflows/docs.yml/badge.svg)](https://blood-glucose-control.github.io/GlucoFoundry/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)

**Glucose Time-Series Foundation Models — a task-general, reusable research toolkit.**

GlucoFoundry is the canonical upstream for a family of glucose time-series
research projects. It provides the reusable machinery — data loaders and schemas,
a model-adapter layer over many time-series foundation models, an Optuna
sweep framework, evaluation metrics, and workflow orchestration — while each
experiment lives as a self-contained, **droppable recipe**.

Fork GlucoFoundry to start a new experiment; contribute genuinely reusable
improvements back upstream. The toolkit ships **code**, not experiment artifacts.

## How it works

```
src/            core (experiment-agnostic): data, models, workflows, evaluation
experiments/    droppable experiment recipes (e.g. experiments/nocturnal/)
results/        run output — gitignored (populated locally)
trained_models/ model weights — gitignored (populated locally)
```

- The **core never imports experiments**. Experiments self-register via
  auto-discovery (`experiments/<name>/register.py`) and are resolved by name, so
  cloning the toolkit and deleting an experiment directory removes it cleanly.
- Each experiment recipe bundles its evaluation, visualization, summarization,
  and run entry point, importing only the pure `src/` core.

See the architecture reference in
[`docs/architecture/toolkit-architecture.md`](docs/architecture/toolkit-architecture.md).

## Experiment projects

GlucoFoundry is forked to run specific experiments, for example:

- **Nocturnal hypoglycemia** — overnight (midnight-anchored) hypoglycemia
  forecasting (`experiments/nocturnal/`). Its
  [README](experiments/nocturnal/README.md) goes from the raw data to the final
  tables and figures.
- **Metabonet** — general 2-hour-ahead glucose forecasting
  (`experiments/metabonet_2026/`). This recipe targets the external
  [**MetaboNet-Bench**](https://doi.org/10.1177/1932296826144163) benchmark task
  — built on the MetaboNet Type 1 diabetes dataset — and was GlucoFoundry's
  entry to the (now-concluded)
  [MetaboNet competition](https://metabonetglucose-leaderboard.hf.space/). It is
  a concrete example of how a small, droppable recipe stands up a reproducible
  run against an established external benchmark. GlucoFoundry *consumes*
  MetaboNet-Bench; it does not create or redistribute the benchmark or its
  dataset, which remain the work of their respective authors.

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
pytest --ignore=tests/models
```

Model-family tests use dedicated environments — see the `Makefile`
(`make test-<family>`) and `CONTRIBUTING.md`. Before opening a pull request, run
the CI checks locally — see
[Running CI checks locally](CONTRIBUTING.md#running-ci-checks-locally).

## Code of Conduct

This project adheres to the [Contributor Covenant](CODE_OF_CONDUCT.md) Code of
Conduct. By participating, you are expected to uphold it.

## License

GlucoFoundry is licensed under the **Apache License 2.0**. You may use, modify,
and distribute it — including for commercial purposes — provided you retain the
copyright notice and license, state significant changes, and comply with the
license terms.

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full details.

- Free to use, modify, and distribute (including commercially)
- Attribution required — retain the copyright/`NOTICE` and license text
- Includes an explicit patent grant
- Provided "as is", without warranty
