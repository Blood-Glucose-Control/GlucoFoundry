# Example Scripts Guide

This guide lists the maintained example and workflow scripts under `scripts/`
and when to use each one.

## Creating a new experiment

Scaffold a new, self-contained experiment under `experiments/<name>/` with the
`glucofoundry new-experiment` CLI:

```bash
# Interactive interview (identity, task family, datasets, models, anchoring, …)
glucofoundry new-experiment

# Non-interactive from a YAML/JSON answers file
glucofoundry new-experiment --from-file my_experiment.yaml
```

It renders [`templates/experiment/`](/templates/experiment) into a ready-to-edit
recipe (`register.py` wired to the core, plus `episodes.py`/`eval.py`/
`summarize.py` stubs, `configs/`, and gitignored `results/`+`trained_models/`
scaffolds). The questions and their defaults are declared in
[`templates/experiment.yaml`](/templates/experiment.yaml).

## Active examples

| Script | Purpose | Typical use |
|---|---|---|
| `example_forecasting_workflow.py` | Thin onboarding entrypoint for generic forecasting workflow | Quick walkthrough and CLI discovery |
| `forecasting_workflow_orchestrator.py` (`scripts/workflows/forecasting/`) | Production CLI entrypoint for generic forecasting workflow | Stable runtime surface for wrappers and automation |
| `example_data_holdout_system.py` | Demonstrates holdout config generation/validation/loading APIs | Data split and holdout debugging |
| `example_load_holdout_data.py` | Minimal holdout loading example | Quick data-access sanity checks |

## Model-specific experiment scripts

Model-specific one-off experiment scripts were retired from the maintained
toolkit surface. Reproduce model-specific workflows via the canonical entrypoints
(the forecasting pipeline and the Python-first sweep framework) described below.

## Sweep orchestration (Optuna)

Hyperparameter sweeps run through per-model-family **Optuna** studies built on
the reusable, experiment-agnostic engine in
[`src/workflows/hpo/`](/src/workflows/hpo). Each experiment supplies its own
sweep tree:

- **MetaboNet-2026** lives in
  [`experiments/metabonet_2026/hpo/`](/experiments/metabonet_2026/hpo) (for example
  `experiments/metabonet_2026/hpo/chronos2/study.py`), with its tmux launcher and
  feature-cache prebuild under
  [`experiments/metabonet_2026/scripts/sweeps/optuna/`](/experiments/metabonet_2026/scripts/sweeps/optuna).
- **Nocturnal** lives in
  [`experiments/nocturnal/hpo/`](/experiments/nocturnal/hpo): per-family studies
  that optimize WQL on midnight-anchored episodes of a validation split carved
  from the training data (RMSE/Brier@3.9/MACE logged per trial), with one study
  per covariate input set. The nocturnal study's `tune` stage runs them:
  `python -m experiments.nocturnal.study tune --config <study config>`.
  See [selection without the holdout](benchmarking/model-benchmarking.md#nocturnal-sweeps-selection-without-the-holdout).

The earlier hand-rolled shell sweep harness was removed in favor of this
Optuna-based orchestration.

## Canonical workflow example

Use the production orchestrator as the default entrypoint for training runs:

```bash
python scripts/workflows/forecasting/forecasting_workflow_orchestrator.py \
  --model-type chronos2 \
  --datasets brown_2019 lynch_2022 \
  --config-dir configs/data/holdout_10pct
```

Use the onboarding example wrapper for quick discovery:

```bash
python scripts/examples/example_forecasting_workflow.py --help
```

## Taxonomy flow

```mermaid
flowchart LR
    D[configs/data + raw/prepared inputs]
    W[scripts/workflows/*]
    SW[src/workflows/*]
    A["experiments/nocturnal/scripts/{analysis,evaluation}/*"]

    D --> W --> SW
    SW --> A
```

Nocturnal visualization helpers live in
[`experiments/nocturnal/visualization.py`](/experiments/nocturnal/visualization.py).

## Canonical run manifest

The maintained forecasting training and nocturnal evaluation workflows emit a
canonical run manifest (schema `2.1`) at `<workflow_output_dir>/run_manifest.json`.
It is the tool-agnostic source of truth for a run — identity, timing, code
provenance, execution context, inputs (config paths + content-hash data
snapshot ids), the resolved runtime config, outputs, and the result summary
(`key_metrics`, `metrics_history`, `status`).

See [Experiment Tracking](experiment-tracking.md) for how to list and compare
runs with `glucofoundry runs` and how to optionally sync to MLflow, and the
[Repository Design Handbook §12](../architecture/repository-design-handbook.md)
for the authoritative schema.

## Notes on legacy examples

Several older example scripts were removed during an earlier scripts cleanup
because they depended on model-base surfaces that were already pruned from
runtime. If you need the old behavior, use git history for reference and prefer
rebuilding on top of the maintained scripts listed above.
