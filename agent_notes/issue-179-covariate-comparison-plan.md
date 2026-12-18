# #179 — Covariate-controlled comparison: implementation plan

Status: planned (2026-12-18). Stacked on `feat/180-nocturnal-error-analysis`
(PR #233), because both touch `experiments/nocturnal/` storage, eval and
pairing code. Includes the budget-control slice of #175; the rest of #175 is in
[issue-175-compute-accounting-plan.md](./issue-175-compute-accounting-plan.md).

## 1. Why the current setup can't support a matched comparison

Verified in code on 2026-12-18:

| Problem | Where |
| --- | --- |
| IOB/COB are only ever passed as *past* covariates. AutoGluon 1.5 keeps past covariates only for TFT and Chronos-2 (`use_past_covariates=self.supports_past_covariates`), so PatchTST, DeepAR, TiDE and GBM drop them silently. | `src/models/autogluon_base.py:218-227`; AutoGluon `abstract_timeseries_model.py:433`, `gluonts/models.py:84,204-205,349,519` |
| The capability table marks PatchTST as covariate-capable, and a test enforces it. | `experiments/nocturnal/covariates.py:133`; `tests/experiments/test_nocturnal_covariates.py:41-48` |
| gbm, moirai2, timesfm3 and cgm_jepa are missing from the capability table and from the eval CLI `--model` choices. | `covariates.py:37-270`; `run_evaluation.py:174-190` |
| Every zero-shot run gets `cov_bucket="zero_shot"`, so a zero-shot glucose-only run and a zero-shot covariate run of one model look identical. | `covariates.py:331` |
| Runs are labelled by `(model, dataset)` only in pairing and summary code, so two arms of one model are merged. | `significance.py:205-206`; `src/experiments/base/experiment.py:182-251` |
| What is recorded is the *requested* covariate list, not what the model consumed. | `run_evaluation.py:493,540,621` |
| CLI-vs-YAML precedence differs between the covariate gate and the resolution. | `run_evaluation.py:403` vs `:478-482` |
| Several adapters fill, filter or drop covariates silently: AutoGluon zero-fill (`autogluon_base.py:283-288,399-404`), Darts NaN→ffill→0 (`darts_base.py:149-156`), MOMENT intersect (`moment/model.py:335-339`), TimesFM3 intersect + NaN→0 (`timesfm3/model.py:661-670`), TTM filter (`ttm/model.py:919-925`), Chronos-2 zero-shot ignores covariates (`chronos2/model.py:803-830`). | as listed |
| Nocturnal HPO selects hyperparameters on `configs/data/holdout_10pct`, the same holdout that final evaluation reports. | `hpo/_shared/data.py:28,57-59`; `run_evaluation.py:454` |
| Nocturnal HPO tunes `covariate_set` as a hyperparameter, so input set and architecture are confounded. | `hpo/_shared/covariates.py:19-34` |
| Zero-shot-capable families never fit in HPO, so their fine-tune dimensions are no-ops. | `hpo/_shared/objective.py:94` |
| No best-params → final-evaluation path for nocturnal. | — |

## 2. Decisions (defaults taken; revisit before the real runs)

- **D1 Tuning per arm.** Primary: tune each (family, input set) separately with
  the same budget rule (best vs best). Sensitivity: reuse the glucose arm's best
  parameters for the covariate arm (isolates the input effect).
- **D2 Chronos-2 zero-shot.** Wire past covariates into the zero-shot pipeline if
  the installed `chronos-forecasting` supports them; otherwise declare zero-shot
  Chronos-2 glucose-only, and record the effective inputs as empty.
- **D3 Coverage gate.** A dataset enters the uplift analysis for an input set
  only when at least 80% of the paired episodes have every requested covariate
  present (non-NaN) in their context. Configurable (`min_covariate_coverage`);
  excluded datasets are listed with their coverage.
- **D4 Calendar features** (`hour_sin/cos` etc.) are allowed in both arms and
  don't count as covariates for the input set.

## 3. PR A — explicit effective inputs (no GPU)

1. `covariates.py`
   - Correct `supports_past_covariates` for patchtst, deepar and tide to `False`.
   - Add entries for gbm, moirai2, timesfm3 and cgm_jepa.
   - Add `input_set_from_covariates(cols) -> {"glucose", "iob", "iob_cob"}`,
     independent of mode. Keep `bucket_from_covariates` for back-compatibility,
     derived from mode + input set.
   - `effective_covariates(model_name, requested, available)`: the requested
     covariates the model can consume, given its capabilities and the columns
     present.
2. `run_evaluation.py`
   - `--model` choices come from one list that includes gbm, moirai2, timesfm3.
   - One resolution order for covariates (CLI, else model config), used both
     for the gate and for the model config.
   - `--strict-covariates`: fail if any requested covariate would be dropped
     (unsupported model, missing column, all-NaN column).
   - Record `input_set`, `requested_covariates`, `effective_covariates` and
     per-covariate coverage in `results_summary.json`, `experiment_config.json`
     and the run manifest's `resolved_runtime_config`.
3. Adapters: honour strict mode where they currently fill or filter silently;
   log at warning level otherwise. TimesFM3's default `covariate_cols=["iob"]`
   must not apply when an empty list is requested.
4. Labels: `significance.load_episode_metrics`, `summarize.py` and
   `experiment.best_runs` carry `input_set`, so different arms of one model are
   never merged.
5. Tests: capability table, input-set derivation, strict-mode failures,
   summary fields, run labels.

## 4. PR B — HPO hygiene and budget rule

1. Selection split: `hpo/_shared/data.py` builds a validation split from the
   training data only (patient-level + temporal, mirroring the hybrid holdout);
   `holdout_10pct` is never seen during tuning.
2. One study per (family, input set): the input set is a study setting, not a
   tuned dimension; the study name includes it.
3. Zero-shot families: drop fine-tune dimensions that never take effect, or fit
   when they are present.
4. Budget metadata on every study (`src/workflows/hpo/engine.py`): planned
   `n_trials` cap and timeout, workers, completed/pruned/failed counts, elapsed
   time (span and summed), hardware (`hardware.get_gpu_info`), git commit.
5. Global trial cap across workers (Optuna `MaxTrialsCallback`).
6. Export best trial → model YAML usable by `run_evaluation.py`.

## 5. PR C — matched runs and the uplift report

1. `experiments/nocturnal/covariate_uplift.py`
   - Pair arms per (model, dataset) on `(patient_id, anchor)`; fail on
     mismatched episode sets (don't silently inner-join).
   - Uplift = glucose arm − covariate arm (positive = covariates help), from
     `paired_cluster_bootstrap` (per-episode metrics) and
     `paired_cluster_ratio_bootstrap` (step-weighted MAE/RMSE), cluster = patient.
   - Glucose-only ranking separately (`critical_difference`).
   - Coverage gate (D3) and a skipped table with reasons.
   - Zero-shot and fine-tuned uplift reported separately.
2. A run-matrix script with a fixed `--episode-context-length` (the maximum
   context across models), so the anchor set is the same for every run.
3. Docs: `statistical-analysis.md` section; `model-benchmarking.md` run recipe.

## 6. Risk points

- Silent drops make "uplift ≈ 0" look like "covariates don't help" (PR A first).
- Tuning effect mixed into uplift (D1).
- Covariate coverage varies by dataset and patient (Brown carbs all-NaN per a
  TTM comment; CGM-only datasets have NaN IOB/COB; per-patient dropping in
  `episodes.py:316-320`).
- Zero-shot uplift (in-context use) and trained uplift (learned use) are
  different estimands.
- Channel-independent models (MOMENT, PatchTST) may show ~0 uplift by design.
- Leakage: covariates stay past-only (`autogluon_base.py:222`).
- Trained models are nondeterministic: seed replicates or a stated caveat.
- Multiple comparisons across models are not adjusted.

## 7. Edge cases

- TimesFM3 default `covariate_cols=["iob"]`.
- AutoGluon restores covariates from checkpoint metadata when the config list is
  empty (`autogluon_base.py:479-484`): each arm needs its own checkpoint.
- TTM reads `input_features`, not `covariate_cols`.
- Moirai requires `past_covariate_dim == len(covariate_cols)`; Toto and Moirai
  raise on a missing column.
- Tuned context lengths differ by arm, so fix the episode context length.

## 8. Definition of done

- No run can claim covariates it didn't consume; strict mode catches drops.
- Tuning never sees the reported holdout; budgets are recorded per study.
- One report gives glucose-only rankings and per-model uplift with
  patient-clustered CIs, coverage and skipped reasons.
