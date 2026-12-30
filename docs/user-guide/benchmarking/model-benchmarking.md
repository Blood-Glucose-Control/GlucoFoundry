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

**Tuning budget.** `--max-trials N` caps finished trials (complete, pruned or
failed) across every worker of a study, so two studies compared against each
other can get the same budget. `N` must be positive (zero or a negative value is
an error, not "no cap"), and so must a configured `timeout`. `--n-trials` still
limits a single worker. Trials already running when the cap is reached still
finish, so a study can overshoot by up to one trial per extra worker. A worker
checks the study's plan and cap before it loads any data, so one started on a
full study exits at once. Every worker of a study must use the same
`max_trials` and `timeout`; a worker that disagrees is refused, even when
workers start at the same moment (see `agree_study_attr` in
`src/workflows/hpo/budget.py`). Each worker records its host, GPU, git
commit, wall time and trial numbers on the study, and

```bash
python -m experiments.nocturnal.hpo.<family>.study budget --study-name <name>
```

prints the planned and spent budget as JSON, including the size of the search
space the trials sampled (`search_space`: dimensions, how many are continuous,
and the number of configurations when all are finite). Nocturnal trials also
record `n_parameters` (or `parameter_count_reason`), `fit_seconds` and
`eval_seconds`. `--set key=value` overrides any
config value (dotted keys, YAML values), e.g. `--set data.validation.seed=7`.
Repeating a key keeps the last value; setting both a key and a key inside it
(`--set data=null --set data.validation.seed=7`) is an error.

## Score versus compute

Each nocturnal run's manifest records the model's parameter count and forward
FLOPs per episode (see the
[compute block](../experiment-tracking.md#the-compute-block)), and the
nocturnal summarizer adds them as `n_parameters`, `forward_flops_per_episode`,
`evaluate_seconds` and `gpu_name` columns. To find the models no other model
beats at a lower cost:

```python
from experiments.nocturnal.summarize import NocturnalSummarizer
from src.evaluation.compute import pareto_front, plot_score_vs_compute

best = NocturnalSummarizer().best_runs(metric="wql")["by_model"]
front = pareto_front(best, score="wql", cost="forward_flops_per_episode")
plot_score_vs_compute(best, score="wql", cost="forward_flops_per_episode")
```

Prefer FLOPs or parameters over wall-clock time, which depends on the machine
and its load. Rows without a cost (models with no counted torch operators, and
runs with no `run_manifest.json`: the manifest is written last, so a run that
was stopped before the end has none) are left out of the front. The cost axis is logarithmic. When a row
costs zero (stateless baselines have no parameters), the axis turns linear
below the smallest positive cost, so the baseline is still drawn.

## Nocturnal sweeps: selection without the holdout

Nocturnal sweeps choose hyperparameters without touching the final holdout
(`configs/data/holdout_10pct`):

- **Validation split.** Trials fit on part of each dataset's *training* split and
  are scored on midnight-anchored episodes of a validation split carved from the
  rest of it. Sweeps load training rows only
  (`DatasetRegistry.load_training_data_only`); the holdout frame is never
  built. Per dataset, about 10% of training patients are held out whole, and
  the latest 10% of every other patient's training rows (at least 608 rows,
  leaving at least 608 to fit on) are held out too. Configure it under
  `data.validation` (`patient_percentage`, `temporal_percentage`,
  `min_tail_rows`, `min_fit_rows`, `seed`; the seed is 1042 by default, not the
  holdout's 42). On the default three datasets this holds out about 19% of the
  training rows.
- **The same training series for every model.** `fit()` fills short gaps in
  glucose, splits the record at longer ones and holds out some participants for
  early stopping. The study decides how, with
  `data.imputation_threshold_mins` (45), `data.early_stopping_participants`
  (0.1, the share of participants; 0 is nobody) and `data.early_stopping_seed`
  (42). A search space that sets one of them is refused. These participants come
  out of the rows a trial fits on, not out of the validation split. The gap limit
  also decides which validation nights are scored (see
  [Which nights are scored](#which-nights-are-scored)).
- **Fixed input set.** Which covariates a model sees is a study setting,
  `input_set` (`glucose`, `iob` or `iob_cob`), not a tuned hyperparameter.
  Tuning it would confound the covariate effect with the architecture. Run one
  study per input set; the launcher names the study `<family>_<input_set>`:

  ```bash
  INPUT_SET=iob MAX_TRIALS=200 \
    experiments/nocturnal/scripts/sweeps/optuna/launch_nocturnal_sweep.sh tft 50 0
  ```

  A covariate input set for a model that drops past covariates (DeepAR,
  PatchTST, TiDE, GBM) fails at start-up. Brown 2019 has no COB data, so pooled
  `iob_cob` studies warn that COB is empty for those patients. Each study keeps
  its trial models under `experiments/nocturnal/trained_models/nocturnal_<study
  name>_models/` (unless `output_root` is set), so arms of one family running at
  the same time do not share trial directories.
- **One selection setup per study.** The study records its model family,
  `input_set`, objectives (metric and direction), selection data (datasets,
  holdout config, forecast length, patient limit, the three settings of the
  training series and the resolved `data.validation` settings) and resolved
  `search_space` as `selection_config`.
  A worker whose settings differ is refused, so every trial of a study is drawn
  from the same search space and scored with the same metric on the same
  validation population. To change any of them, such as widening a bound, use a
  new study name. A study that has trials but no recorded `selection_config` is
  refused too. So is a study recorded under another `search_space_revision` of
  its family: start it again under a new study name.
- **Fine-tuning foundation models.** A trial fits whenever the model is not
  zero-shot, or the family's point sets `training_mode: fine_tune` (Chronos-2,
  Moirai, Moirai 2, TimesFM). Those sweeps therefore fine-tune in every trial and
  cost much more than zero-shot scoring.

Each trial stores `input_set`, `covariate_cols`, `model_kwargs`, `fitted`,
`fit_seconds` and `eval_seconds`. To evaluate the selected configuration on the
holdout, export it:

```bash
python -m experiments.nocturnal.hpo.export_best --study-name tft_iob \
  --output experiments/nocturnal/configs/models/tft/hpo_tft_iob.yaml
```

The YAML holds the trial's model config, window lengths included, checked against
the model's config schema, with a comment header naming the study, trial, validation score and the
`run_evaluation.py` flags to use (`--context-length`,
`--episode-imputation-threshold-mins`, `--covariate-cols`, `--strict-covariates`). Trial weights are not kept (unless `keep_models` is
set), so a fitted or fine-tuned selection is retrained on the full training
split with this YAML and evaluated with `--checkpoint`; a zero-shot selection
is evaluated directly with `--model-config`. A `.provenance.json` sidecar records the same, plus the
tuning budget. Pass `--trial N` to export a specific trial, which you must do
for multi-objective studies.

## Which nights are scored

A night is scored when its glucose, context and forecast together, is complete
after short gaps are filled:

- **Gaps of up to 45 minutes** are filled with a straight line, as `fit()` does. A
  night with a longer gap is left out. A filled gap inside the forecast is scored
  like readings.
- **The last context step must be a reading.** Otherwise the gap spans the
  forecast start, and its filled values lean towards a reading the model must not
  know. Such a night is left out, however short the gap.

The limit belongs to the evaluation, not to the model: a model's own
`imputation_threshold_mins` has no effect here. Change it with
`--episode-imputation-threshold-mins`, and use one value for every model you
compare. `results_summary.json` and the nocturnal summary table record it as
`episode_imputation_threshold_mins`, and the log says how many nights were left out
and why. A run without that field filled up to 55 minutes and kept nights with a gap
at the forecast start, so do not compare it with newer runs.

## Covariates in nocturnal evaluation

A comparison of models with and without insulin and carbohydrate covariates is
only valid when each run records what the model actually consumed. The nocturnal
evaluator (`experiments/nocturnal/run_evaluation.py`) does this.

**Requesting covariates.** `--covariate-cols iob cob` requests covariates;
`--covariate-cols` with no names requests a glucose-only run. Without the flag,
the model YAML's `covariate_cols` applies. If neither sets them, zero-shot runs
use glucose only, as every model does by default, and checkpoints use the covariates they
were trained with, read from the config saved in the checkpoint. A checkpoint
always keeps those covariates: requesting others, by flag or YAML, is reported
as a mismatch and does not change the model. A zero-shot run's request is written into the model's
`covariate_cols`, and Moirai's `past_covariate_dim` is set to match it. Covariates are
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
Toto, TimesFM 3, TTM and MOMENT consume them.
PatchTST, DeepAR, TiDE and GBM don't: AutoGluon gives them only known (future)
covariates, so past-only IOB/COB would be dropped. Requesting covariates for
these models fails before the model loads.

**Labels.** Reports and leaderboards label a covariate run as
`<model>+<input_set>` (for example `tft+iob_cob`), so a model's glucose-only and
covariate runs are never pooled or ranked together. Glucose-only runs keep the
bare model name. A run from before these fields existed has no label: the
summarizer and every analysis stop with an error that names it. Re-run its
evaluation.

**Comparing arms.** To measure what covariates add, run each model's
glucose-only and covariate arms on the same episodes (see
`experiments/nocturnal/scripts/evaluation/covariate_matrix.py`) and analyse them
with the [covariate uplift report](statistical-analysis.md#nocturnal-covariate-uplift).

**Missing data is not the same as no covariate.** A model given a covariate that
is all-NaN in an episode can still forecast differently from a glucose-only run
(zero-shot Chronos-2 does). Use `covariates_present` to restrict a comparison to
episodes where the covariates were actually observed.
