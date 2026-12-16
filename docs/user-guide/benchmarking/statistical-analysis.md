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
forecast IDs exactly) before associating anchors and joining the sidecar. Runs
whose episode table lacks `episode_id` (written before it was recorded) keep
their alarm outcomes but get no demographics; re-run evaluation to add them.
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

## Inputs at a glance

- **Per-observation functions** (`cluster_bootstrap`, `paired_cluster_bootstrap`,
  `stratified_metrics`, `subgroup_comparison`) take arrays or a tidy DataFrame of
  per-observation metric values plus cluster/group ids.
- **Rank analysis** (`critical_difference`) takes a datasets-by-methods score
  table — a 2-D array, a DataFrame (columns = methods), or a mapping
  `method -> per-dataset scores` — which `score_matrix_from_runs` can build from
  run manifests.

Inputs must be finite; the functions validate their arguments and raise
`ValueError` with a clear message on malformed input.
