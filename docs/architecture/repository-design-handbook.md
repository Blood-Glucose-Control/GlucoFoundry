# Repository Design Handbook (Ratified v1)

Status: Ratified v1

## 1) Purpose

This handbook defines how we organize code, scripts, configs, experiments, and
documentation for an initial public release of this repository.

Primary goals:

1. Make the repository understandable for new researchers.
2. Keep reusable logic in stable Python modules.
3. Keep orchestration explicit and reproducible.
4. Avoid script sprawl and duplicate launcher logic.

## 2) External guidance reviewed (and adopted)

There is no single universal standard for ML repository design. We adopt a
composed approach from reputable sources:

1. **Diátaxis** (documentation architecture):
   - https://diataxis.fr/start-here/
   - Adopted for docs taxonomy (tutorial/how-to/reference/explanation).
2. **PyPA `src` layout guidance** (Python package/runtime boundaries):
   - https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/
   - Adopted for keeping importable runtime code under `src/`.
3. **Cookiecutter Data Science opinions** (data pipeline and reproducibility):
   - https://cookiecutter-data-science.drivendata.org/
   - Adopted for immutable raw data and DAG-like pipeline thinking.
4. **Twelve-Factor config principle** (deploy-specific configuration):
   - https://12factor.net/config
   - Adopted for separating deploy/runtime environment configuration from code.

## 3) Repository mental model

### 3.1 Data processing

- Data ingestion/cleaning/holdout preparation lives in `src/data/`.
- Prepared data snapshots are treated as versioned artifacts.
- Validation reports are required for prepared snapshots.
- E2E scripts should verify that required validation artifacts exist rather than
  re-validating unchanged snapshots by default.

### 3.2 Model training core

- Reusable model logic lives in `src/models/`.
- Training/inference code should accept:
  - one or more data config files (or a config directory),
  - one model config file.

### 3.3 Sweep orchestration

- Sweep launchers can remain in `scripts/` as thin orchestration entrypoints.
- Their role is job orchestration (local shell, tmux, or a cluster scheduler), not business logic.
- Reusable scheduling/manifest logic should be centralized in `src/` modules
  and called by thin wrappers.

### 3.4 Evaluation core

- Metrics, statistical analyses, and evaluation helpers live in `src/evaluation/`
  and related `src/experiments/*` modules.

### 3.5 Experiments

- Experiments combine data snapshot(s), model configuration(s), and evaluation
  definition(s) to answer a specific research question.
- The canonical run manifest (see §12) is the experiment-tracking contract;
  workflows should emit the same run/metadata shape. An external tracking
  backend can be layered on later without changing that contract.

### 3.6 Visualization

- Experiment-level visualization (post-run figure helpers and scripts) lives
  under the owning experiment (for example
  `experiments/<name>/visualization.py` and its `scripts/` directory), not in
  core `src/`. Model-family plotting helpers intrinsic to a model stay
  alongside it under `src/models/<family>/` (e.g.
  `src/models/chronos2/visualization.py`).

## 4) Layer boundaries and ownership

### `src/` (importable runtime code)

Use `src/` for reusable, testable modules:

- pipelines/workflows
- model factory/model adapters
- dataset preparation/validation
- evaluation and metrics
- shared utility modules

Avoid in `src/`:

- cluster-specific shell assumptions
- hardcoded user paths
- one-off experiment shell orchestration

### `scripts/` (entrypoints and wrappers)

Use `scripts/` for:

- user-facing examples/tutorial scripts
- launchers (local, tmux, or a cluster scheduler)
- thin wrappers over `src` modules
- canonical multi-run chains as thin wrappers over `src/workflows/` (for
  example the forecasting orchestrator under `scripts/workflows/`)

Avoid in `scripts/`:

- duplicated business logic across many scripts
- long-lived model factories/config parsing duplicated from `src`

### `configs/` (declarative inputs)

- Model configs, data configs, and experiment/sweep profiles are declarative.
- Config schema evolution should be explicit and documented.

### `docs/` (Diátaxis)

- Tutorials: teaching-oriented walkthroughs
- How-to guides: task-oriented operational instructions
- Reference: exact CLI/config/API semantics
- Explanation: design rationale and tradeoffs (this handbook lives here)

## 5) Naming conventions

Use names that communicate role:

1. `*_pipeline.py`: executes one bounded pipeline run.
2. `*_workflow.py`: similar to pipeline, usually user-facing sequence.
3. `*_orchestrator.py` / `*_sweep*.sh`: coordinates multiple runs/jobs.
4. `example_*.py`: pedagogical example with clear narrative and minimal hidden
   behavior.

### Terminology quick reference

| Term | Primary purpose | Where it should live |
|---|---|---|
| `pipeline` | Execute one bounded runtime flow | `src/workflows/` |
| `workflow` | User-facing sequence over one pipeline run | `src/workflows/` (core) + thin `scripts/` entrypoint |
| `orchestrator` | Coordinate multiple runs/jobs (sweeps, batches) | Python-first in `src/workflows/` with thin shell launch wrappers |
| `example` | Teach users how to use core functionality | `scripts/examples/` |

## 6) Decomposition rules for Python modules

1. Keep model factory/registry logic in model-layer modules (`src/models/*`),
   not inside workflow entry modules.
2. Keep config loading/parsing in shared config modules (`src/utils/*` or a
   dedicated config package), not duplicated per workflow.
3. Keep hardware/runtime detection helpers in shared runtime utilities if reused
   across multiple pipelines.
4. Keep plotting and evaluation transformations in dedicated modules, imported by
   workflows.

## 7) Data and validation policy

1. Raw data is immutable.
2. Processed snapshot outputs are deterministic for fixed inputs/config.
3. Validation reports are persisted with versioned snapshots.
4. E2E pipelines default to validating report presence/status before training,
   with explicit opt-in for full re-validation.

## 8) Configuration policy

1. Code-level defaults: safe and explicit.
2. Research configuration: YAML in `configs/`.
3. Deploy/runtime-specific values (paths, credentials, cluster env) are passed
   via environment variables and launcher arguments.
4. No credentials in tracked config files.

## 9) Quality gates

Minimum bar for script and workflow changes:

1. `ruff check` for touched Python modules.
2. `bash -n` for touched shell scripts.
3. Targeted functional validation for changed runtime paths.
4. Docs updated when entrypoints, paths, or behavioral contracts change.

## 10) Adoption

These boundaries and naming conventions are adopted across the toolkit: runtime
pipelines live under `src/workflows/`, launchers remain thin wrappers, the
contributor boundary checklist ships in the contributing guide, and CI keeps
lint/syntax green with no stale docs references.

## 11) Confirmed decisions

1. Create `src/workflows/` as a top-level package for multi-step runtime
   pipelines.
2. Use **Python-first orchestration** for experiment/sweep control flow, with
   optional thin shell wrappers for environment activation and cluster-scheduler
   submission.
3. Adopt a lightweight **canonical run manifest** (tool-agnostic JSON) as the
   tracking contract; it can be mapped into an external experiment-tracking
   backend later if one is adopted.

## 12) Canonical experiment metadata schema

Every experiment run persists a machine-readable run manifest (JSON), written by
`src/workflows/runtime/manifest.py` (schema version `2.1`). It contains:

0. **Schema version**
   - `schema_version` (e.g. `"2.1"`) so the contract can evolve detectably.
1. **Identity**
   - `run_id`, `parent_run_id` (optional), `workflow_name`, `workflow_version`
2. **Timing**
   - `created_at_utc`, `started_at_utc`, `ended_at_utc`, `duration_seconds`
3. **Code provenance**
   - `git_commit`, `git_branch`, `git_dirty`, `repository`
4. **Execution context**
   - `launcher_type` (`local|tmux`), `host`, `user`, `python_version`,
     `cuda_visible_devices`
5. **Inputs**
   - `data_config_paths`, `data_snapshot_ids` (content-hash fingerprints of the
     data-config files: `<name>:<sha256[:12]>`), `loader_glucose_conversion_policy`
     (processed-cache glucose policy), `model_config_path`,
     `experiment_config_path` (optional), `seed`
6. **Resolved runtime config**
   - fully resolved key runtime parameters after default resolution
7. **Outputs**
   - `artifact_root`, `checkpoint_paths`, `prediction_paths`, `plot_paths`
8. **Result summary**
   - `key_metrics` (final metric dictionary), `metrics_history` (tidy
     per-step/epoch records: `{step, epoch, split, metric, value}`), `status`
     (`success|failed|interrupted`), `failure_message` (if failed)
9. **Compute** (added in 2.1; readers accept 2.0 manifests without it)
   - `compute`: `n_parameters`, `n_trainable_parameters`,
     `parameter_count_method`, `parameter_count_reason`, `timings` (phase →
     seconds), `hardware` (GPU count/names, `cuda_visible_devices`),
     `compute_proxy` (`{kind, value, method}` or `null`), `hpo_budget_ref`
     (`{study_name, storage, trial_number}` or `null`). Built by
     `src/workflows/runtime/compute.py`; parameters are counted by
     `src/models/parameters.py`.

The manifest is the tool-agnostic source of truth; experiment-tracking backends
(e.g. MLflow) are optional sync targets that project these fields, never the
contract.

## 13) Dependency policy

Dependencies favour **compatibility over hard pins**.

- **Core dependencies in `pyproject.toml` use ranges**: a floor for the features we
  rely on and, for the core scientific stack, a ceiling just below the next
  untested major version (for example `pandas>=2.3,<4`). The ceiling keeps a new
  major release from breaking CI unannounced. Before you raise it, run
  `pytest --ignore=tests/models` on the new version.
- **Python 3.12** is the version CI uses (`requires-python = ">=3.12"`).
- **Each model family has its own environment**, because their packages conflict.
  They are not expected to install together, or with the core. See
  [Model environments](../user-guide/modeling/model-environments.md).
- **There is no lockfile.** One lockfile cannot describe several separate model
  environments, or both the CPU and the GPU builds of `torch`.
