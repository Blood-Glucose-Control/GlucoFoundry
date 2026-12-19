## Model Benchmarking <a id="model-benchmarking"></a>

GlucoFoundry benchmarks models with **per-model-family Optuna sweeps** built on a
shared, experiment-agnostic engine (`src/workflows/hpo/engine.py`). Each
experiment owns its sweep tree under `experiments/<name>/hpo/<family>/`, and every
trial runs the single-model training/evaluation loop with hyperparameters sampled
from that family's search space.

See the [Research workflows](../../architecture/workflows.md) page for the sweep
diagram, and the [example scripts guide](../example-scripts-guide.md) for the
launchers and the canonical forecasting workflow.

## Running a sweep

Sweeps are launched per family; workers cooperate on one shared Optuna study. For
the shipped nocturnal recipe:

```bash
experiments/nocturnal/scripts/sweeps/optuna/launch_nocturnal_sweep.sh <family>
```

Each family defines its `MODEL_TYPE`, a `DEFAULT_CONFIG`, and a search space under
`experiments/<name>/hpo/<family>/`. The engine stores trials in a shared Optuna
`JournalStorage` under the experiment's own `results/`, and the experiment's
summarizer turns completed trials into the best configuration and a leaderboard.

## Covariates in nocturnal evaluation

A comparison of models with and without insulin and carbohydrate covariates is
only valid when each run records what the model actually consumed. The nocturnal
evaluator (`experiments/nocturnal/run_evaluation.py`) does this.

**Requesting covariates.** `--covariate-cols iob cob` requests covariates;
`--covariate-cols` with no names requests a glucose-only run. Without the flag,
the model YAML's covariate list applies (`covariate_cols`, or `input_features`
for TTM). If neither sets them, zero-shot runs
use glucose only (model defaults such as Chronos-2's `["iob"]` or TTM's
IOB/COB `input_features` don't apply), and checkpoints use the covariates they
were trained with, read from the config saved in the checkpoint. A checkpoint
always keeps those covariates: requesting others, by flag or YAML, is reported
as a mismatch and does not change the model. A zero-shot run's request is written into the model's own
field, and Moirai's `past_covariate_dim` is set to match it. Covariates are
always past-only: future IOB/COB would leak information.

A multi-target Chronos-2 config (`joint_target_cols`) ignores `covariate_cols`
and conditions on its co-targets, so its co-targets count as the covariates it
consumes.

**Configured and effective covariates.** Each run records, in
`results_summary.json`, `experiment_config.json` and `run_manifest.json`:

- `requested_covariates`: what the run asked for;
- `configured_covariates`: requested covariates the model is configured to
  consume, so it receives them wherever the data has them;
- `effective_covariates`: configured covariates that have data somewhere in the
  evaluated holdout;
- `input_set`: the run's arm, `glucose`, `iob`, `iob_cob` or `other`, from the
  configured covariates. It is `mismatch` when the model expects covariates the
  run does not pass (for example a checkpoint trained with IOB evaluated
  glucose-only), so such a run is never pooled or paired with an arm;
- `covariate_problems`: why the configured or effective covariates differ from
  the request;
- `covariate_coverage`: per covariate, the share of episodes whose model context
  has any data for it. `episodes.parquet` has the per-episode
  `covariates_present`.

The arm follows the configuration, not the data. An `iob_cob` run on a dataset
without COB stays `iob_cob`; its coverage shows the gap, and the uplift report
skips it as `low_coverage`.

Problems are logged as warnings. `--strict-covariates` makes configuration
problems an error: a model that ignores a requested covariate, or a checkpoint
trained with others. Use it for covariate comparisons. Missing or all-NaN data
still only warns.

**Which models consume past covariates.** The capability table in
`experiments/nocturnal/covariates.py` is checked against AutoGluon's own flags in
the tests. TFT, Chronos-2 (zero-shot and fine-tuned), TSMixer, Moirai/Moirai 2,
Toto, TimesFM 3, TTM (through `input_features`) and MOMENT consume them.
PatchTST, DeepAR, TiDE and GBM don't: AutoGluon gives them only known (future)
covariates, so past-only IOB/COB would be dropped. Requesting covariates for
these models fails before the model loads.

**Labels.** Reports and leaderboards label a covariate run as
`<model>+<input_set>` (for example `tft+iob_cob`), so a model's glucose-only and
covariate runs are never pooled or ranked together. Glucose-only runs, and runs
from before these fields existed, keep the bare model name.

**Missing data is not the same as no covariate.** A model given a covariate that
is all-NaN in an episode can still forecast differently from a glucose-only run
(zero-shot Chronos-2 does). Use `covariates_present` to restrict a comparison to
episodes where the covariates were actually observed.
