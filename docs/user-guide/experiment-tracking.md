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

It is written by `src/workflows/runtime/manifest.py` (schema version `2.0`) and
captures:

- **Identity** — `run_id`, optional `parent_run_id`, `workflow_name`, `workflow_version`
- **Timing** — `created_at_utc`, `started_at_utc`, `ended_at_utc`, `duration_seconds`
- **Code provenance** — `git_commit`, `git_branch`, `git_dirty`, `repository`
- **Execution context** — `launcher_type`, `host`, `user`, `python_version`, `cuda_visible_devices`
- **Inputs** — config paths plus content-hash `data_snapshot_ids` (`<name>:<sha256[:12]>`),
  `seed` and `loader_glucose_conversion_policy` (the loader's processed-cache key,
  not a fingerprint of external data). Treat missing policy as unknown; see
  [glucose policy migration](../cache-system.md#glucose-policy-migration).
- **Resolved runtime config** — the key runtime parameters after default resolution
- **Outputs** — `artifact_root`, `checkpoint_paths`, `prediction_paths`, `plot_paths`
- **Result summary** — `key_metrics`, tidy `metrics_history`
  (`{step, epoch, split, metric, value}` records), and `status`
  (`success` / `failed` / `interrupted`)

See the [Repository Design Handbook §12](../architecture/repository-design-handbook.md)
for the authoritative, field-by-field schema.

The manifest is the **tool-agnostic source of truth**; any experiment-tracking
backend is an *optional* sync target that projects these fields — never the
contract.

## Listing and comparing runs — `glucofoundry runs`

The `glucofoundry runs` CLI scans an artifacts root for `run_manifest.json`
files and tabulates or ranks them, with no extra dependencies.

```bash
# Compare every run's key metrics (table | json | csv)
glucofoundry runs list
glucofoundry runs list --root path/to/experiments --format json
glucofoundry runs list --status success --sort-by rmse --metrics rmse,mae

# Find the best run for a metric (error metrics: lower is better)
glucofoundry runs best --metric rmse --glucose-policy glucose-v1
glucofoundry runs best --metric auroc --maximize
```

By default it scans `GLUCOFOUNDRY_ARTIFACTS_ROOT` (or the repository
`experiments/` directory). Malformed manifests are skipped with a warning, so
one bad file never breaks enumeration. Summaries include the loader glucose
policy; manifests without one show `unknown`. `runs best` refuses to rank
metric candidates across policies. Use `--glucose-policy` to select one
(including `unknown` for legacy manifests); both `list` and `best` support it.

The same helpers are importable for programmatic use:

```python
from src.workflows.runtime.manifest_reader import best_run, filter_runs, load_runs, to_dataframe

runs = load_runs()                 # list[RunRecord], ordered chronologically
frame = to_dataframe(runs)         # one row per run (pandas DataFrame)
winner = best_run(filter_runs(runs, glucose_policy="glucose-v1"), "rmse")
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
`metrics_history`, provenance/execution tags, and output artifacts are
projected; `interrupted` runs map to MLflow `KILLED`. When a checkpoint is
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
trial's params and primary metric). Pruned trials are recorded as `KILLED`,
distinct from genuine failures. When the flag is unset or the `[tracking]`
extra is not installed, sweeps run without MLflow integration; policy-qualified
Optuna study identities still apply.

Optuna study identities include the active glucose conversion policy suffix
(for example, `__glucose-v1`). This isolates concurrent or resumed sweeps that
use different processed-data policies. The `create` command prints the actual
study name. Pass that full name to direct Optuna readers and `warm_start_from`;
the configured base name is still used when starting or resuming a sweep
through the shared HPO engine.

Trial artifacts are written beneath `<output_root>/<full-study-name>/`, not
directly under `output_root`. The Chronos-2 submission tools take the base
`output_root` as `--models-root` and resolve the study subdirectory. TimesFM3's
optional `fine_tune.adapters_dir` is likewise a base directory. Use separate
base roots for independent storages that reuse the same study name. Checkpoints
from before study-qualified paths are not picked up automatically.
