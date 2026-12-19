# Experiment tracking

GlucoFoundry treats a **canonical run manifest** — a small, tool-agnostic JSON
file written once per run — as the source of truth for experiment tracking.
Everything else (a CLI to list and compare runs, an optional MLflow projection)
reads from that manifest, so results stay portable and reproducible without
committing to any single tracking tool.

## The run manifest

The maintained forecasting training and nocturnal evaluation workflows persist a
run manifest at:

```text
<workflow_output_dir>/run_manifest.json
```

It is written by `src/workflows/runtime/manifest.py` (schema version `2.1`) and
captures:

- **Identity** — `run_id`, optional `parent_run_id`, `workflow_name`, `workflow_version`
- **Timing** — `created_at_utc`, `started_at_utc`, `ended_at_utc`, `duration_seconds`
- **Code provenance** — `git_commit`, `git_branch`, `git_dirty`, `repository`
- **Execution context** — `launcher_type`, `host`, `user`, `python_version`, `cuda_visible_devices`
- **Inputs** — config paths plus content-hash `data_snapshot_ids` (`<name>:<sha256[:12]>`),
  `seed` and `loader_glucose_conversion_policy` (the processed-cache glucose policy)
- **Resolved runtime config** — the key runtime parameters after default resolution
- **Outputs** — `artifact_root`, `checkpoint_paths`, `prediction_paths`, `plot_paths`
- **Result summary** — `key_metrics`, tidy `metrics_history`
  (`{step, epoch, split, metric, value}` records), and `status`
  (`success` / `failed` / `interrupted`)
- **Compute** (2.1) — `compute`: the model's parameter count, phase timings,
  hardware and optional compute proxy and HPO budget reference (see below)

See the [Repository Design Handbook §12](../architecture/repository-design-handbook.md)
for the authoritative, field-by-field schema.

The manifest is the **tool-agnostic source of truth**; any experiment-tracking
backend is an *optional* sync target that projects these fields — never the
contract.

### The compute block

Schema 2.1 adds `compute`, so results can be compared against what they cost:

- `n_parameters` and `n_trainable_parameters` count the network that ran
  (`parameter_count_method` says where the count came from).
  `n_trainable_parameters` counts parameters with gradients enabled, so a LoRA
  fine-tune reports its adapters, and zero-shot inference reports the same as
  `n_parameters`, since nothing is frozen. When no network is reachable, or
  counts aren't comparable (tree ensembles, per-series statistical fits), both
  are `null` and `parameter_count_reason` says why. Naive baselines report 0.
  Foundation models' pretraining compute is not included.
- `timings`: wall-clock phases in seconds. Nocturnal evaluation records
  `load_seconds` (building or loading the model; zero-shot pipelines load
  lazily, so their loading lands in the next phase), `data_load_seconds` and
  `evaluate_seconds` (episodes, prediction and metrics). The forecasting
  workflow records `fit_seconds` for the training step and `resumed_fit_seconds`
  for the resumed training step, each including that step's evaluation; a model
  from a run with both cost their sum. HPO trial manifests carry the trial's
  `fit_seconds` and `evaluate_seconds`.
- `hardware`: GPU availability, count and names, and `CUDA_VISIBLE_DEVICES`.
  Wall-clock times on a shared machine are noisy; compare them on the same
  hardware.
- `compute_proxy`: `{kind, value, method}` or `null`. Nocturnal evaluation
  records `forward_flops_per_episode`: after the main prediction it predicts
  the first `--flop-probe-episodes` episodes again (default 8; 0 disables)
  under PyTorch's `FlopCounterMode`, and divides by the episode count.
  Running it afterwards leaves sampling models' forecasts unchanged. Only
  torch operators with FLOP formulas count (matrix multiplications,
  convolutions, attention), so element-wise work and custom kernels are
  missed. A model that runs no counted operator (tree ensembles, statsmodels)
  gets `null`, because its compute is unknown, not zero. For zero-shot
  Chronos-2 (512 steps of context, 96-step horizon) the probe gives 9.1
  GFLOPs per episode, against about 9.3 GFLOPs from 2 × parameters × tokens.
  Training FLOPs are not measured.
- `hpo_budget_ref`: `{study_name, storage, trial_number}` when the evaluated
  config came from a sweep (read from the `.provenance.json` that
  `export_best` writes next to the model YAML), or `null`.

Manifests with schema 2.0 have no `compute` block; the readers and the CLI
still load them and leave the compute columns empty.

## Listing and comparing runs — `glucofoundry runs`

The `glucofoundry runs` CLI scans an artifacts root for `run_manifest.json`
files and tabulates or ranks them, with no extra dependencies.

```bash
# Compare every run's key metrics (table | json | csv)
glucofoundry runs list
glucofoundry runs list --root path/to/experiments --format json
glucofoundry runs list --status success --sort-by rmse --metrics rmse,mae

# Find the best run for a metric (error metrics: lower is better)
glucofoundry runs best --metric rmse
glucofoundry runs best --metric auroc --maximize
```

The table shows `n_parameters` and `gpu_name` next to each run. CSV output also
includes `n_trainable_parameters`, `fit_seconds`, `evaluate_seconds`,
`compute_proxy_kind` and `compute_proxy_value`; JSON includes every summary
field.

By default it scans `GLUCOFOUNDRY_ARTIFACTS_ROOT` (or the repository
`experiments/` directory). Malformed manifests are skipped with a warning, so
one bad file never breaks enumeration.

The same helpers are importable for programmatic use:

```python
from src.workflows.runtime.manifest_reader import load_runs, best_run, to_dataframe

runs = load_runs()                 # list[RunRecord], ordered chronologically
frame = to_dataframe(runs)         # one row per run (pandas DataFrame)
winner = best_run(runs, "rmse")    # lower is better; pass maximize=True to flip
```

## Optional: sync to MLflow

For teams that want the MLflow UI or model registry, an **optional** adapter
projects a run manifest into an MLflow run. MLflow is not a core dependency —
install the extra:

```bash
pip install 'glucofoundry[tracking]'
```

```python
from src.workflows.tracking import sync_manifest_to_mlflow

sync_manifest_to_mlflow(manifest)                              # -> MLflow run id
sync_manifest_to_mlflow(manifest, tracking_uri="http://mlflow:5000")
```

Tracking-URI precedence: the `tracking_uri` argument → `MLFLOW_TRACKING_URI` →
a local `mlruns` file store under the manifest's artifact root or
`GLUCOFOUNDRY_ARTIFACTS_ROOT`, falling back to `./mlruns` in the current
directory when neither is set. The sync is **idempotent**: runs are
deduplicated by a `glucofoundry_run_id` tag, so re-syncing the same manifest
updates one run instead of creating duplicates. Params, `key_metrics`, stepped
`metrics_history`, provenance/execution tags, the compute block, and output
artifacts are projected; `interrupted` runs map to MLflow `KILLED`. From the
compute block, parameter counts, timings and the compute proxy (named by its
`kind`) become metrics; hardware, counting methods and the HPO budget reference
become `compute.*` params. When a checkpoint is
present and the backend supports a registry, the model is registered
best-effort (the default local file store has no registry, so that step is
skipped gracefully).

### Hyperparameter sweeps

The HPO engine can sync each trial automatically. Opt in with an environment
flag — there is zero overhead when it is unset:

```bash
export GLUCOFOUNDRY_MLFLOW=1
export MLFLOW_TRACKING_URI=./mlruns   # optional; defaults to a local file store
# run any sweep as usual
```

Each study emits one parent MLflow run with one nested run per trial (the
trial's params, primary metric and compute block). Pruned trials are recorded as `KILLED`,
distinct from genuine failures. When the flag is unset or the `[tracking]`
extra is not installed, sweeps run exactly as before.
