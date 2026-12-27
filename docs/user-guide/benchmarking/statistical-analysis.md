# Statistical Analysis <a id="statistical-analysis"></a>

Benchmark differences between models are often numerically small, so GlucoFoundry
ships a generic, reusable statistics module (`src/evaluation/stats/`) for
reporting results with proper rigor: **bootstrap confidence intervals**, **paired
model comparisons**, **rank / critical-difference (CD) diagrams**, and **subgroup
breakdowns**. Because observations are typically **nested within clusters** (for
example, many episodes per patient), the resampling helpers resample whole
clusters rather than individual rows — a naive i.i.d. bootstrap would treat
correlated observations as independent and understate uncertainty.

## Mechanism vs. policy

The module is **domain-agnostic machinery**. It makes no glucose or dataset
assumptions: a "cluster" is any grouping id, a "statistic" is any callable over a
1-D array, and a "subgroup" is any value of a grouping column.

- **Mechanism (here, in `src/evaluation/stats/`):** the statistical functions,
  which take **tidy inputs** — per-observation values plus cluster ids, or a
  datasets-by-methods score table — and return typed result objects.
- **Policy (in the experiment recipe):** which column is the cluster (for example
  `patient_id`), which metric, which subgroups, which model pairs, and any
  thresholds. Detailed per-run result layouts (such as a per-episode table) are
  recipe artifacts, not a toolkit-wide format.

## Public API

| Function | Purpose |
| --- | --- |
| `cluster_bootstrap` | Clustered bootstrap CI for a statistic. |
| `intraclass_correlation`, `design_effect` | Clustering diagnostics (how much the nesting inflates uncertainty). |
| `paired_cluster_bootstrap` | Paired model comparison (Δ, CI, p-value). |
| `cluster_ratio_bootstrap` | Clustered CI for a ratio of sums, such as a step-weighted MAE or RMSE. |
| `paired_cluster_ratio_bootstrap` | Paired comparison of two ratio-of-sums estimates on the same clusters. |
| `critical_difference`, `plot_critical_difference` | Friedman + Nemenyi rank analysis and CD diagram across datasets. |
| `spearman_rank_corr` | Rank-agreement between two orderings. |
| `stratified_metrics`, `subgroup_comparison` | Per-subgroup estimates and unpaired clustered comparison to a reference subgroup. |
| `score_matrix_from_runs` | Build a datasets-by-methods score table from run manifests, ready for `critical_difference`. |

All functions are importable from `src.evaluation.stats`. The rank analysis uses
SciPy, which is installed as a core dependency.

## Cross-dataset ranking from run manifests

The [run manifest](../experiment-tracking.md) is the toolkit-wide, tool-agnostic
record of each run and its `key_metrics`. `score_matrix_from_runs` pivots those
run-level metrics into the datasets-by-methods table that `critical_difference`
consumes. You supply callables that label each run's method and dataset, because
the manifest records config paths rather than bare names:

```python
from src.workflows.runtime.manifest_reader import load_runs
from src.evaluation.stats import (
    critical_difference,
    plot_critical_difference,
    score_matrix_from_runs,
)

runs = load_runs("experiments/nocturnal/results")

def method(run) -> str:
    # Label the model however the recipe organizes its config paths.
    return run.manifest["model_config_path"].split("/")[-2]

def dataset(run) -> str:
    return run.manifest["data_config_paths"][0].split("/")[-1].removesuffix(".yaml")

scores = score_matrix_from_runs(runs, method=method, dataset=dataset, metric="rmse")
result = critical_difference(scores)          # Friedman omnibus + Nemenyi CD
ax = plot_critical_difference(result)         # CD diagram (requires matplotlib)
```

`critical_difference` needs a **complete, finite** table (every dataset × method
cell has a run); `score_matrix_from_runs` raises a clear error if the grid is
incomplete. It requires at least three methods and two datasets. Duplicate
`(dataset, method)` cells (for example repeats or seeds) are combined with the
`aggregate` callable (mean by default).

## Per-observation confidence intervals and paired comparisons

The clustered functions take a tidy, per-observation table that the recipe
produces (one row per observation, with a metric column and a cluster-id column).
Here the cluster is the patient:

```python
import pandas as pd
from src.evaluation.stats import cluster_bootstrap, paired_cluster_bootstrap

episodes = pd.read_parquet("<run_dir>/episodes.parquet")  # a recipe artifact

# 95% clustered CI for a model's mean per-episode RMSE (clusters = patients):
ci = cluster_bootstrap(
    episodes["rmse"].to_numpy(),
    episodes["patient_id"].to_numpy(),
    n_boot=10000,
    random_state=0,
)
print(ci.estimate, ci.ci_low, ci.ci_high)

# Paired comparison of two models evaluated on the SAME episodes:
pair = model_a.merge(model_b, on=["episode_id", "patient_id"], suffixes=("_a", "_b"))
delta = paired_cluster_bootstrap(
    pair["rmse_a"].to_numpy(),
    pair["rmse_b"].to_numpy(),
    pair["patient_id"].to_numpy(),
)
print(delta.delta, delta.ci_low, delta.ci_high, delta.p_value)
```

`paired_cluster_bootstrap` requires `a` and `b` to be **aligned** (same length and
observation order) and sharing the same `cluster_ids`; each replicate resamples
the same clusters for both models so the comparison stays paired. For a custom
metric such as RMSE, pass squared errors as the values with
`statistic=lambda v: float(np.sqrt(np.mean(v)))`.

## Subgroup analysis

Clinical utility hinges on performance *within* subgroups (for example by age,
sex, or treatment regimen). `stratified_metrics` reports each subgroup's estimate
(optionally with a clustered CI), and `subgroup_comparison` compares each subgroup
to a reference with an **unpaired** clustered bootstrap (different subgroups are
different patients):

```python
from src.evaluation.stats import stratified_metrics, subgroup_comparison

table = stratified_metrics(
    episodes,
    metric_cols=["rmse"],
    group_col="age_band",     # policy: which column defines the subgroups
    cluster_col="patient_id",
)

comparisons = subgroup_comparison(
    episodes,
    metric="rmse",
    group_col="age_band",
    reference="18-25",
    cluster_col="patient_id",
)
for c in comparisons:
    print(c.group, c.delta, c.ci_low, c.ci_high, c.significant)
```

A subgroup (or either side of a comparison) needs at least two distinct clusters;
`stratified_metrics` reports a `NaN` CI for a single-cluster subgroup rather than
failing the whole table, while `subgroup_comparison` raises so a single-cluster
comparison is never reported as if it were meaningful.

### Nocturnal subgroup report <a id="nocturnal-subgroup-report"></a>

The nocturnal recipe applies both functions to its per-episode table with
`subgroup_report`. Load the episode metrics together with the demographic
snapshots that evaluation runs write, then request a report. The cluster is the
patient:

```python
from experiments.nocturnal.significance import load_episode_metrics, subgroup_report

episodes = load_episode_metrics(run_dirs, metric="rmse", include_demographics=True)
report = subgroup_report(
    episodes,
    references={"sex": "F", "age_years": "[18, 40)"},
    random_state=0,
)
report.estimates    # one row per dataset, model, field and group
report.comparisons  # each group against its field's reference group
```

- **Fields.** Every canonical demographic field present in the table is analysed
  for each dataset and model. Pass `group_cols` to choose fields. Continuous
  fields are binned with their default edges, or with `bins={"age_years": [0, 18,
  65, 120]}`. Bands are half-open, so an age of 18.0 falls in `[18, 40)`.
  Missing and out-of-range values are left out, never imputed.
- **Patient ids.** Rows with a metric value must have a `patient_id`, because
  the patient is the cluster. A missing id raises `ValueError` instead of
  pooling those episodes into one patient.
- **Estimates.** Each row gives the episode and patient counts, the mean metric,
  and a patient-clustered confidence interval. A group with a single patient has
  no interval.
- **Comparisons.** `delta` is the group's mean minus the reference's mean, so a
  positive error delta means the group does worse than the reference. Fields
  without an entry in `references` get estimates only.
- **Omitted comparisons.** The comparison is unpaired, so it needs independent
  groups with at least two patients each. A comparison is omitted, with a
  warning, when the reference is absent from a dataset and model, when either
  group has fewer than two patients, or when a patient appears in both groups.
  That last case happens when a device or age band changes during a study.
  Estimates are still reported for those groups.

The p-values are not adjusted for the number of fields, groups and models
compared. Treat the tables as descriptive: a difference between subgroups does
not show why it occurs.

To see where performance differs, roll the comparisons up with
`fairness_summary(report)`. It returns one row per dataset, model and field that
has comparisons: how many groups were compared, how many differ from the
reference (their interval excludes zero), how many of those do worse, and the
single worst group with its delta and interval. For metrics where larger is
better, pass `higher_is_better=True`. The summary is derived only from the
comparison table, so it carries the same caveats; running it on real cohorts is
the job of the study that produces those runs.

### Nocturnal alarm outcomes

The nocturnal recipe can report episode-level classification outcomes from saved
forecast artifacts:

```python
from experiments.nocturnal.alarm_analysis import analyze_alarms

report = analyze_alarms(
    run_dirs,
    glucose_threshold=3.9,
    risk_thresholds=(0.1, 0.25, 0.5),
)
report.metrics             # confusion and alarm rates by run and operating point
report.ranking_comparison  # AUROC/AUPRC beside missed-event rates
report.subgroup_metrics    # available cohort/demographic fields
report.patient_metrics     # outcomes per patient
```

An event is any observed glucose value **below** `glucose_threshold` during an
episode. The point-forecast rule alarms when any predicted point value is below
that threshold. For probabilistic runs, episode risk is the maximum across the
horizon of the interpolated per-step probability of falling below the threshold;
a risk rule alarms when this score is greater than or equal to its cutoff.
Deterministic-only runs contribute point-forecast outcomes but have no
probability-based rows. Each run is identified by its resolved directory path
(`run_id`), so runs sharing a directory name stay separate.

The configurable `risk_thresholds` are an exploratory cutoff grid, not
clinically validated recommendations. The report also includes a matched-alarm
comparison: for each run, it selects a risk cutoff using forecast scores only to
get as close as possible to that run's point-rule alarm count. Outcome labels are
not used to choose this cutoff. Tied scores are not split; if two attainable
alarm counts are equally close, the lower count is selected and the alarm-count
difference is reported.

Each operating point reports `tp`, `fp`, `tn`, and `fn`, along with precision,
recall, specificity, false-alarm rate (`fp / (fp + tn)`), false-alarm fraction
(`fp / (tp + fp)`), and missed-event rate (`fn / (tp + fn)`). Undefined rates
with zero denominators are `NaN`. The ranking comparison reports AUROC and
average precision (AUPRC) for both lower point forecasts and higher
probabilistic-risk scores, alongside the miss rates from the point and
matched-alarm policies on the same episodes. AUPRC depends on event prevalence;
ranking metrics are undefined when a run contains only one event class.
`ranking_comparison` also includes score deltas and a short per-run interpretation
of whether ranking and matched-alarm miss-rate changes agree. This is descriptive,
not evidence that one forecast type causes better clinical outcomes.

When episode demographics are available, the loader aligns `episodes.parquet`
rows to the forecast arrays by `episode_id` (which must be unique and match the
forecast IDs exactly) before associating anchors and joining the sidecar. A run
whose ids are duplicated or do not match keeps its alarm outcomes but gets no
demographics. A run whose episode table has no `episode_id` column was written
before it was recorded: it is in an
[old results format](#old-results-format) and
stops the analysis.
Subgroups use canonical
demographic fields only (all available by default, or `group_cols=`); continuous
fields are binned with their default edges or `bins=` overrides, and continuous
fields without default edges are skipped unless edges are given. Missing values
form a `<missing>` subgroup. Subgroup and per-patient tables
include episode/event counts, so sparse cohorts and missing demographic coverage
are visible. These are descriptive outcome summaries, not causal estimates or
significance tests; the per-patient table should be handled as sensitive study
data. The module produces analysis tables only; interpretation of real-cohort
results belongs to the study using those runs.

### Nocturnal error analysis

The nocturnal recipe can also break forecast error down by glucose regime,
compare regimes, and summarise cohort and patient patterns:

```python
from experiments.nocturnal.error_analysis import analyze_errors

report = analyze_errors(run_dirs, n_boot=10000, random_state=0)
report.dataset_metrics      # per-episode metric per model and dataset, clustered CIs
report.regime_metrics       # step-weighted MAE, bias and RMSE per run, axis and band
report.failure_modes        # each band vs its axis reference, paired by patient
report.systematic_failures  # whether a flagged band recurs across models
report.cohort               # canonical demographic subgroups (see above)
report.metadata_coverage    # demographic and anchor-state coverage per dataset
report.patient_summary      # error and status per run and patient
report.patient_consistency  # whether patients fail across models
report.settings             # every analysis choice used, JSON-serialisable
```

**Estimand.** Regime metrics are step-weighted: the error over all forecast
steps that fall in a band, so episodes and patients with more steps there
weigh more. `bias` is mean(prediction − observation). Intervals come from a
patient-clustered percentile bootstrap of the ratio of sums
(`cluster_ratio_bootstrap`); they are `NaN` when fewer than two patients
contribute to a ratio's denominator.

**Units and conversion provenance.** Forecast artifacts store mmol/L. Band
edges given in mg/dL are converted with the shared conversion factor;
observations are never converted or rounded, and values within floating-point
tolerance of an edge count as on the edge. By default only runs whose
`run_manifest.json` records the current glucose conversion policy are used;
others are listed in `skipped_runs` (`conversion_policy_unknown` or
`conversion_policy_mismatch`). Pass `conversion_policy=None` to include every
run, accepting mixed conversion provenance.

<a id="old-results-format"></a>**Runs in an old results format.** Such a run is never skipped: this and every
other nocturnal analysis stops with an error that names the run. Re-run its
evaluation or move it out of the results directory. A run is in an old format
when:

- its summary has no `input_set`, or it holds only the single-file
  `nocturnal_results.json`;
- its summary has no `anchor` (anchor-robustness analysis) or no
  `configured_covariates` (covariate uplift report);
- its `forecasts.npz` has no `episode_ids`;
- its `episodes.parquet` lacks a column the analysis reads and the evaluation
  always writes: `episode_id` wherever anchors or demographics are attached
  (here, the alarm analysis and the covariate uplift report), `context_last_bg`
  and `context_roc` here, `quiet_night` in the sleep-robustness analysis,
  `covariates_present` in the covariate uplift report.

A column that is present and empty is not missing. `quiet_night` is empty for
data with no insulin, and those episodes are left out of the sleep strata. A
run that scored no episode has an `episodes.parquet` with no columns and no
`forecasts.npz`; it is skipped, not refused.

**Regime axes.** `DEFAULT_AXES` defines:

| Axis | Quantity | Bands |
| --- | --- | --- |
| `observed_glucose` | Observed glucose at each step | `<54`, `[54, 70)`, `[70, 180]`, `(180, 250]`, `>250` mg/dL; reference `in_range` |
| `observed_roc` | (observed[t] − observed[t−1]) / interval | `≤−2`, `(−2, −1]`, `(−1, 1)`, `[1, 2)`, `≥2` mg/dL/min; reference `stable` |
| `observed_roc_mmol` | Same rate | Same layout at 0.1 and 0.2 mmol/L/min |
| `lead_time` | Minutes after forecast start, `(step + 1) × interval` | Hourly `(0, 60]` … `(420, 480]`, then `>480`; reference `(0, 60]` |
| `anchor_glucose` | `context_last_bg` from `episodes.parquet` | Glucose bands above |
| `anchor_roc` | `context_roc` from `episodes.parquet` | mg/dL/min rate bands above |

A rate exactly on an edge belongs to the faster band. The first forecast step
has no in-horizon rate. Steps where the prediction or observation is not
finite are left out; the rest of the episode is kept. `context_roc` is the
least-squares slope over the final 30 minutes of context, recorded by the
nocturnal evaluation; it is `NaN` unless that whole window is present. A run
evaluated before the two columns were recorded is in an old format (see above).
Custom axes are built from `RegimeAxis` and `Band`.

These bands are analysis strata, not clinical targets, and differ from the
alarm event rule above (strictly below a threshold). Observed-value axes
condition on the outcome: they show where forecasts fail, not a rule usable at
prediction time. Only the anchor axes describe information available when the
forecast is made. Interpolated observations cannot be told apart from measured
ones, and the extreme bands include readings clamped at sensor limits.

**Failure modes.** Within each run, a band's MAE (or RMSE) is compared with its
axis reference using a paired patient-clustered bootstrap
(`paired_cluster_ratio_bootstrap`); `delta > 0` means the band is worse. A band
is `flagged` when its interval lies above zero. It is not assessed, with a
`reason`, when the reference is absent or either side has fewer than
`min_patients` patients or `min_steps` steps, or the interval is undefined, so
sparse bands are reported as unassessed rather than as successes.
`systematic_failures` counts a model as flagged only when every assessed run of
that model flags the band, and marks the band `systematic` when at least two
models were assessed and the flagged share reaches `min_fraction`.
`same_episodes` says whether those runs used the same episodes, compared by
patient and anchor time because `episode_id` is numbered within each run; when
it is false, case mix can explain disagreement, and it is empty when any run's
anchors are unknown. Intervals and flags are not adjusted
for the number of comparisons.

**Patients.** `patient_summary` reports each patient's error per run.
`status` is `insufficient` below `min_episodes`, otherwise set only by explicit
`failure_threshold` / `success_threshold` values (`unclassified` without them).
A within-run percentile rank is reported separately (`rank_flagged`) and never
sets the status on its own, because a high rank can still mean small errors.
`patient_consistency` separates patients every model fails on from
model-specific failures. These tables contain study patient identifiers and
should be handled as sensitive.

**Cohorts and metadata.** Per-dataset and cohort tables use each run's
`episodes.parquet` metric, so runs without saved forecasts still contribute to
them. `skipped_runs` lists every excluded run with a `reason`; a run can be
listed once per table source (for example, `missing_artifacts` drops it only
from the forecast-based tables, `missing_episode_columns` only from the
per-dataset and cohort tables). When several runs share a model and dataset,
those tables pool them
(with a warning), while regime and patient tables keep runs apart by `run_id`.
`metadata_coverage` reports, per dataset and field, coverage and distinct
values, counting an episode shared by several runs once and taking any run's
value for it; `confounded_with_dataset` marks fields that vary across datasets
but are constant within each one (for example, one CGM device per dataset),
whose effect cannot be separated from the dataset's.

**Analysis settings.** Bands, references, `min_patients`, `min_steps`,
`min_fraction` and the patient criteria are parameters with placeholder
defaults, not validated criteria. Fix them before examining held-out errors,
apply them unchanged across models and datasets, and keep `report.settings`
with the results.

### Nocturnal covariate uplift <a id="nocturnal-covariate-uplift"></a>

`experiments/nocturnal/covariate_uplift.py` measures what insulin and
carbohydrate covariates add to each model. It compares each covariate run
(`iob`, `iob_cob`) with the same model's glucose-only run and reports
`uplift = glucose - covariate`, so for an error metric a **positive** uplift
means the covariates help.

```bash
python -m experiments.nocturnal.analyse covariates RUN_DIR... \
  --output-dir reports/covariate_uplift
```

**Pairing.** Arms are matched on model, regime and dataset. The regime
(zero-shot or trained, from the run's `mode`) is part of the key, because
in-context and learned use of covariates are different questions. Episodes are
paired on `(patient_id, anchor)`. If two arms scored different episode sets, the
pair is skipped with the counts rather than inner-joined; evaluate every arm
with one `--episode-context-length` so the sets match. Arms with different
forecast lengths are skipped as `horizon_mismatch`.

**Coverage gate.** A covariate arm is analysed only when at least
`min_covariate_coverage` (default 0.8) of its episodes had every configured
covariate observed in the model context, from `covariates_present` in
`episodes.parquet`. A run's arm is the one its model was configured for, not the
subset of covariates the data happened to contain. Brown 2019 has no COB, for
example, so its `iob_cob` runs stay `iob_cob` and are listed as `low_coverage`
instead of reporting an uplift from an empty channel.

**Metrics.** Step-weighted MAE and RMSE come from `forecasts.npz` through
`paired_cluster_ratio_bootstrap`, so every valid forecast step counts once.
Episode means of `episodes.parquet` columns go through
`paired_cluster_bootstrap`: `wql` from the command, any column through the
function's `episode_metrics`. Both resample patients. Episodes without a value for
an episode metric are left out of that metric, and its `n_paired` and
`n_patients` count only what was used.

**Outputs.**

- `uplift.csv`: one row per arm and metric, with `n_paired`, `n_patients`,
  `coverage`, both arms' values, the uplift, its CI and p-value.
- `skipped.csv`: every run or pair left out, with a reason:
  `covariate_mismatch` (the model expected covariates the run did not pass),
  `no_finite_steps` (no forecast
  step has a finite prediction and actual), `duplicate_runs`,
  `no_glucose_arm`, `no_covariates`, `episode_mismatch`, `horizon_mismatch`,
  `low_coverage` or `too_few_patients`, plus unreadable artifacts. A run from
  before covariate accounting (no `input_set` or `configured_covariates` in
  its summary, or no `covariates_present` in `episodes.parquet`) is not listed
  here: it stops the analysis with an error.
- `glucose_means.csv`, and `glucose_ranking` in `notes.json`: glucose-only
  step-weighted MAE, and a critical-difference ranking per regime when at least
  three models ran on every one of at least two datasets. A regime is left
  unranked, with a note, when its models scored different episodes or horizons
  on a dataset.

`experiments/nocturnal/scripts/evaluation/covariate_matrix.py` plans the runs
from a YAML spec (models, input sets, datasets, and one checkpoint per arm for
trained models). It prints one `run_evaluation` command per arm with a fixed
`--episode-context-length`, explicit `--covariate-cols` and
`--strict-covariates`; `--execute` runs them from the repository root, so
relative paths in the spec are relative to it. `--skip-existing` skips arms
that already have a `results_summary.json`, including one from a retry: an arm
run again after a failed attempt writes to `<dataset>_rerunNN`. `--strict-covariates` stops a run
whose model would ignore a requested covariate. A covariate missing from a
dataset does not stop the run; the coverage gate handles it.

Uplifts across models and datasets are not adjusted for multiple comparisons,
and trained arms are single training runs, so seed variation is not in the CI.

## Nocturnal analyses as commands <a id="nocturnal-analyses-as-commands"></a>

Each analysis of nocturnal evaluation runs has a command. It reads the run
folders it is given and writes its tables as CSV files, with the settings and
remarks that do not fit a table in `notes.json`:

```bash
python -m experiments.nocturnal.analyse models RUN_DIR... --output-dir tables/models
```

| Analysis | Question | Tables |
| --- | --- | --- |
| `leaderboard` | How does each run score on every metric? | `leaderboard` |
| `models` | Which models differ, by WQL and RMSE? | `<metric>_by_model` (means and 95% intervals), `<metric>_vs_reference` (paired differences), `<metric>_ranks` (average ranks across datasets) |
| `covariates` | What do insulin and carbohydrate inputs change? | `uplift`, `skipped`, `glucose_means` |
| `errors` | Where do forecasts fail? | `by_regime`, `failure_modes`, `systematic_failures`, `by_cohort`, `cohort_comparisons`, `cohort_summary`, `metadata_coverage`, `by_patient`, `patient_consistency`, `skipped` |
| `alarms` | How good are the forecasts as hypoglycemia alarms? | `alarms`, `by_cohort`, `by_patient`, `point_vs_risk` |
| `risk` | Does the way a night's risk is summed up change the ranking? | `by_aggregation`, `ranking_stability`, `summary` |
| `sleep` | Do nights with signs of being awake change the ranking? | `<metric>_by_subset`, `<metric>_summary` |
| `anchors` | Does another start of the night change the ranking? | `<metric>_by_anchor`, `<metric>_ranking_stability`, `<metric>_summary` |

- All but `anchors` pool the runs of a model and dataset, so give them the runs
  of one anchor. `anchors` needs the same models at two or more anchors.
- `--reference` is the model the others are compared with in `models`
  (default `naive_baseline`). A run with covariates is labelled `<model>+<input
  set>`, such as `tft+iob`.
- `--n-boot` and `--seed` set the bootstrap.
- `errors/by_patient`, `errors/patient_consistency` and `alarms/by_patient` hold
  participant identifiers. Treat them like the source data.
- Settings that only the functions have, such as cohort references or error
  bands, are described in the sections above.

`experiments.nocturnal.figures` draws figures from those tables. It expects a
folder with one subfolder per analysis, named like the analysis:

```bash
python -m experiments.nocturnal.figures tables --output-dir figures
```

It writes `scores`, `covariates`, `lead_time`, `calibration` and `anchors`, each
as PNG and PDF; `--figure scores` draws only that one, and needs only its
tables. A figure the tables have no data for is not drawn, and the command says
so.

## Inputs at a glance

- **Per-observation functions** (`cluster_bootstrap`, `paired_cluster_bootstrap`,
  `stratified_metrics`, `subgroup_comparison`) take arrays or a tidy DataFrame of
  per-observation metric values plus cluster/group ids.
- **Ratio functions** (`cluster_ratio_bootstrap`, `paired_cluster_ratio_bootstrap`)
  take per-observation numerators and denominators (for example, summed absolute
  error and step counts) plus cluster ids, and resample clusters.
- **Rank analysis** (`critical_difference`) takes a datasets-by-methods score
  table — a 2-D array, a DataFrame (columns = methods), or a mapping
  `method -> per-dataset scores` — which `score_matrix_from_runs` can build from
  run manifests.

Inputs must be finite; the functions validate their arguments and raise
`ValueError` with a clear message on malformed input.
