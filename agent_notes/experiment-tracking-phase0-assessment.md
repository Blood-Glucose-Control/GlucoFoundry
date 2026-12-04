# Experiment Tracking — Phase 0 Assessment (#45)

Status: assessment (no code yet). Evidence-based review of the run-manifest
contract vs. current reality, to drive the schema refresh + MLflow adapter.

## 1. Current state (evidence)

- `src/workflows/runtime/manifest.py` builds a **run-END summary** JSON and
  writes it via `write_run_manifest`. Schema is complete vs. handbook §12 — but
  **§12 (and the manifest) date to ~Aug 2026 (#435) and are stale**.
- Written by exactly two entrypoints, both at run end:
  - `experiments/nocturnal/run_evaluation.py` (`nocturnal_hypo_eval`)
  - `src/workflows/forecasting/pipeline.py` (`forecasting_workflow`)
- **No code reads `run_manifest.json`.** The manifest is currently *write-only*
  — there is no query/compare/reader, so the "source of truth" is unused
  downstream. (Motivates Phase 1 reader + the tracking value proposition.)

## 2. Drift / rot (fields that are declared but wrong or empty)

- `slurm_job_id` + the `slurm` branch in `detect_launcher_type()` — **vestigial**
  (0 references in `experiments/` or `scripts/`). SLURM is not a live launcher.
- `data_snapshot_ids` — **always `[]`** at both call sites (declared, never
  populated). Either wire it to the data-config registry / holdout snapshot, or
  drop it until there is a real producer (no vaporware).

## 3. Missing (to add)

- `schema_version` — no version marker today (the data-config registry has one;
  the run manifest should too, so schema evolution is detectable).
- `metrics_history` — per-epoch/step curves for train/val divergence monitoring.
  **Source already exists:** `base_model.training_history` (saved into model
  metadata; `cgm_jepa` populates it; HF-Trainer families have `log_history`), but
  it is **not propagated into the run manifest**. Wiring is generic in the
  workflow (extract `training_history` from fit results → manifest), but testing
  a populated history requires a **model-family venv** (base-deps `baselines`
  have no epochs) — so "wire one family" means picking a training family.

## 4. Proposed refreshed schema (v2)

Keep: identity, timing, code provenance (git_commit/branch/dirty, repository),
execution context (launcher_type ∈ {local, tmux}, host, user, python_version,
cuda_visible_devices), inputs (data_config_paths, model_config_path,
experiment_config_path, seed), resolved_runtime_config, outputs (artifact_root,
checkpoint/prediction/plot paths), result summary (key_metrics, status,
failure_message).

Changes:
- **Add** `schema_version: str` (e.g. "2.0").
- **Add** `metrics_history` — shape TBD: either
  `list[{step|epoch:int, split:str, metric:str, value:float}]` (tidy, easy to
  stream to MLflow as stepped metrics) or `{metric: [{step, value}]}` (compact).
  Recommend the tidy list-of-records form.
- **Remove** `slurm_job_id` and the slurm branch (launcher ∈ {local, tmux}).
- **Decide** `data_snapshot_ids`: drop for now (re-add when wired to the holdout
  / data-config registry) — recommended, to avoid an empty declared field.

## 5. manifest ↔ MLflow mapping (from the refreshed fields)

| Manifest | MLflow |
|---|---|
| `resolved_runtime_config`, `seed`, config paths | params |
| `key_metrics` | final metrics |
| `metrics_history` | stepped metrics (per step/epoch) |
| provenance + execution context | tags |
| `artifact_root`, checkpoint/prediction/plot paths | artifacts |
| trained model checkpoint | Model Registry entry |
| `run_id` / `parent_run_id` | run name (dedup) / nested run |
| `status`, timing | run status + timing |

## 6. src (mechanism) vs experiments (policy)

- `src/`: manifest writer (exists, to refresh); `src/workflows/tracking/` MLflow
  adapter (`sync_manifest_to_mlflow`, registry helpers, guarded optional import
  behind `[tracking]`); minimal manifest reader. Core never hard-depends on MLflow.
- `experiments/<name>/`: what/when to log — builds the manifest, opts into sync,
  chooses MLflow experiment/model-registry names and "key" metrics.

## 7. Open decisions (need sign-off)

1. `metrics_history` shape: tidy list-of-records (recommended) vs dict-of-series.
2. Which family to wire for `metrics_history` population + test (venv implications).
3. `data_snapshot_ids`: drop now (recommended) vs wire to the holdout registry.
4. Refresh §12 in the handbook to match the v2 schema (remove slurm, add
   schema_version + metrics_history) — do alongside the schema PR.
