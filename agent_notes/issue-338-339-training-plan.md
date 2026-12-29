# Shared Training Series Implementation Plan (#338, #339)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `fit()` turns the participant table into gap-free series once, and every model trains on those.

**Architecture:** `src/data/preprocessing/gap_handling.py` gains one function that puts each participant on the full
time grid, fills short gaps, splits at long ones and sets participants aside for early stopping. `fit()` in the base class
calls it with settings from the base `ModelConfig` and hands the result to `_train_model()`. Each model family loses its own
copy of those rules and only cuts windows, or passes the series to its library.

**Tech Stack:** pandas, NumPy, pydantic schemas, pytest; each model family's own environment under `.venvs/`.

**Spec:** `agent_notes/issue-338-339-gap-handling-design.md`, sections 1 to 5. Sections 6 (evaluation) and 7 (loaders) are later pull requests.

## Global Constraints

- Defaults: `imputation_threshold_mins` 45 (0 fills nothing), `imputation_method` `"linear"` and nothing else, `min_segment_length` none (what the model needs), `early_stopping_participants` 0.1 in [0, 1), `early_stopping_seed` 42, `interval_mins` 5.
- A gap is filled only if the whole gap is within the limit, and never at the start or end of a record. 9 missing 5-minute steps are 45 minutes and are filled; 10 are not.
- Only glucose is filled. Other columns reach the model as the loader gave them.
- Errors, never guesses: input that is not a table, missing column, missing participant id or time, two rows at one time, a time off the grid, no series long enough.
- Every model uses all its training data by default: no cap on windows, TTM `fewshot_percent` 100. A cap that is set draws at random from all participants.
- No aliases or shims for removed settings (`split_config`, `val_patient_ratio`, `val_fraction`, `eval_temporal_frac`). Remove them from classes, schemas, YAML, templates, docs and tests.
- `segment_all_patients` stays: MetaboNet's own data preparation uses it.
- `fit(**kwargs)` still reaches `_train_model` (`epoch_callback`, `resume_from_checkpoint`).
- Must run on pandas 1.5 (TimeGrad) to 3.1, and Python 3.11 to 3.13.
- Between Task 2 and the task that converts it, a family's `fit()` tests fail. Each commit's message says which family it converts.

## Review Focus

1. A participant whose only long stretch is held out, or a table with one participant: training still gets data, or the error says to lower `early_stopping_participants`. (Task 1)
2. Participant ids that are numbers or categories, and an unused category: same series as with text ids. (Task 1)
3. Rows that arrive unsorted, or with participants interleaved: same series as sorted rows. (Task 1)
4. The caller's table after `fit()`: unchanged, because the sweep reuses one table for every trial. (Task 2)
5. Stretches of different length in one fit, some exactly the minimum: none is dropped or shortened by a model's library (TimesFM's evaluation cut, Toto's shortest-series rule). (Tasks 5 and 11)

## Files

| File | Responsibility after this change |
|---|---|
| `src/data/preprocessing/gap_handling.py` | the gap rule, `TrainingSeries`, `TrainingData`, `build_training_data`, `list_windows` |
| `src/models/base/base_model.py` | shared settings on `ModelConfig`; `fit()` builds `TrainingData` |
| `src/config/schemas/model_configs.py` | `ModelConfigSchema`, the shared settings, parent of every model schema |
| `src/models/<family>/` | windows or library format only |
| `src/workflows/forecasting/pipeline.py` | reports missing values, fills nothing |
| `experiments/nocturnal/hpo/_shared/` | passes the study's data settings to every model |
| `tests/models/test_training_windows.py` | the coded-glucose test for every family in the registry |

---

### Task 1: The shared step

**Files:** Modify `src/data/preprocessing/gap_handling.py`. Test: `tests/data/data_cleaning/test_training_series.py`.

**Interfaces, produces:**

```python
@dataclass(frozen=True)
class TrainingSeries:
    series_id: str          # "<patient_id>_seg_<n>", n counts every stretch, also dropped ones
    patient_id: str
    frame: pd.DataFrame     # DatetimeIndex named like time_col, no gaps, no patient column

@dataclass(frozen=True)
class TrainingData:
    train: list[TrainingSeries]
    early_stopping: list[TrainingSeries]
    early_stopping_participants: list[str]   # chosen ids, also those without a long enough series

def build_training_data(table: pd.DataFrame, *, min_length: int, imputation_threshold_mins: int = 45,
    imputation_method: str = "linear", early_stopping_participants: float = 0.1, early_stopping_seed: int = 42,
    interval_mins: int = 5, target_col: str = "bg_mM", patient_col: str = "patient_id",
    time_col: str = "datetime") -> TrainingData

def list_windows(lengths: Sequence[int], window: int, stride: int,
    max_windows: int | None = None, seed: int = 0) -> list[tuple[int, int]]   # (series index, first row)
```

- [ ] **Step 1: Write the failing tests.** `_table({"a": glucose, ...}, start=...)` builds the table; each glucose value encodes its step.
  - `test_gap_at_the_limit_is_filled_and_one_step_more_splits`: 9 missing → 1 series, filled on the line; 10 missing → 2 series, ids `a_seg_0`, `a_seg_1`.
  - `test_limit_zero_fills_nothing`: 1 missing step, limit 0 → 2 series.
  - `test_removed_rows_and_empty_rows_give_the_same_series`: drop the rows or blank the glucose, short and long gap; the glucose of both results is equal.
  - `test_start_and_end_of_a_record_are_not_filled`.
  - `test_only_glucose_is_filled`: `iob` stays missing where it was missing.
  - `test_every_series_is_on_the_grid`: index differences are all `interval_mins`; also for `interval_mins=15`.
  - `test_short_series_are_dropped`: `min_length` rows kept, `min_length - 1` dropped.
  - `test_unsorted_and_interleaved_rows`, `test_number_and_category_ids`.
  - `test_time_may_be_the_index`.
  - `test_table_is_not_changed`.
  - errors, `pytest.raises(..., match=...)`: not a DataFrame (`TypeError`); missing `patient_id`, time or glucose column; missing id; missing time; two rows at one time; off the grid; no series long enough; method `"spline"`; negative limit; share 1.0.
  - `test_held_out_participants`: 20 participants, share 0.1 → 2 held out, in no training series; the same ones for another `min_length`; different ones for another seed; row order does not matter.
  - `test_at_least_one_is_held_out_and_one_is_left`: 2 participants → 1 and 1; 1 participant → none held out; share 0 → none.
  - `test_held_out_without_a_long_series_warns`, `test_only_long_series_is_held_out_is_an_error` (message names `early_stopping_participants`).
  - `test_list_windows`: lengths `[10, 4, 7]`, window 5, stride 2 → `[(0,0),(0,2),(0,4),(2,0),(2,2)]`; a cap of 3 out of 100 series reaches beyond the first series, is repeatable, and is sorted.
- [ ] **Step 2:** `.venv/bin/python -m pytest tests/data/data_cleaning/test_training_series.py -q` → import error.
- [ ] **Step 3: Implement.** Reuse `interpolate_small_gaps` and `_segment_at_remaining_gaps`. Choose held-out participants from all ids in the table, sorted as text, with `np.random.default_rng(seed).choice(n, size=min(max(1, round(n * share)), n - 1), replace=False)`.
- [ ] **Step 4:** tests pass, also `test_gap_handling.py`, and under pandas 1.5 (`~/.conda/envs/timegrad3.11`).
- [ ] **Step 5: Commit** `feat(data): build gap-free training series from a participant table (#338, #339)`.

### Task 2: Settings and `fit()`

**Files:** Modify `src/models/base/base_model.py`, `src/config/schemas/model_configs.py`, every `src/models/*/config.py` that copies a shared setting, `docs/architecture/generated-config-schemas/*.json` (generated). Test: `tests/models/test_fit_training_data.py`, `tests/workflows/forecasting/test_model_config_field_names.py`, `tests/models/test_is_fitted_lifecycle.py`.

**Interfaces, produces:**
- `ModelConfig` fields: the seven settings in Global Constraints plus `target_col="bg_mM"`, `patient_col="patient_id"`, `time_col="datetime"`.
- `ModelConfig.required_series_length` (property): `context_length + forecast_length`; a model overrides it.
- `ModelConfigSchema(BaseConfigSchema)` with the same settings; every schema in `MODEL_REGISTRY` derives from it.
- `_train_model(self, data: TrainingData, output_dir, **kwargs)`, `_prepare_training_data(self, data: TrainingData)`.
- `training_metadata.json` gains `training_data`: participants, series and steps to learn from, and the ids held out.

- [ ] **Step 1: Failing tests** with a stand-in model that records what `_train_model` receives:
  - `test_fit_hands_the_model_gap_free_series`, `test_fit_uses_the_configs_settings` (limit, seed, share, `min_segment_length`), `test_fit_leaves_the_table_alone`, `test_fit_passes_extra_arguments_on`, `test_metadata_records_the_held_out_participants`, `test_fit_refuses_anything_but_a_table`.
  - field names: every schema and config class has the shared settings with the same defaults; `imputation_threshold_mins=0` is valid; `imputation_method="spline"` is refused; `min_segment_length` is no longer worked out in `__post_init__`; MOMENT now has `interval_mins`.
- [ ] **Step 2:** run, see them fail.
- [ ] **Step 3: Implement**, delete the per-model copies, regenerate the schemas (`python -m src.config.schemas.json_schema_artifacts`, or the command its test names).
- [ ] **Step 4:** `tests/workflows`, `tests/config`, new tests pass. **Step 5: Commit.**

### Task 3: AutoGluon family, Chronos-2, TiDE

**Files:** `src/models/autogluon_base.py`, `autogluon_data_utils.py`, `chronos2/model.py`, `tide/model.py`, `naive_baseline/config.py`; `tests/models/test_training_windows.py` (new); existing tests of these families.

**Interfaces, produces:** `format_series_for_autogluon(series: list[TrainingSeries], target_col, covariate_cols) -> TimeSeriesDataFrame`, item id = `series_id`. In the test file, `CASES: dict[str, Callable[[TrainingData], tuple[list[np.ndarray], list[np.ndarray]]]]` returning training and held-out windows per model type, which later tasks add to.

- [ ] **Step 1: Failing tests.** The coded-glucose table (participant offset 100,000 + step): a 30-minute gap, a 2-hour gap, a 10-hour gap, a removed day, a record that starts and one that ends without glucose, enough participants for one to be held out.
  - `test_windows_hold_one_participant_and_no_jump[<model>]`: neighbours differ by 1.
  - `test_no_filled_gap_over_the_limit[<model>]`.
  - `test_held_out_participants_are_not_trained_on[<model>]`, `test_every_other_participant_is_reached[<model>]`.
  - `test_every_model_type_has_a_case`: `set(CASES) | {"sundial"} == set(MODEL_REGISTRY)`.
  - AutoGluon: `tuning_data` is passed when someone is held out and left out otherwise; `naive_baseline` keeps a series as long as the forecast.
- [ ] **Step 2–4:** fail, implement (`tuning_data=` the held-out series; drop Chronos-2's `val_data` argument, which nothing passes), pass in `.venvs/autogluon`. **Step 5: Commit.**

### Task 4: Darts (TSMixer)

**Files:** `src/models/darts_base.py`, `tests/models/test_darts_base_gap_split.py` (deleted), `test_tsmixer_darts_wiring.py`, `test_training_windows.py`.

- [ ] Add the case, see it fail; remove the segmenter call and `_split_segment_on_time_gaps`; pass in `.venvs/darts`; commit.

### Task 5: TimesFM

**Files:** `src/models/timesfm/{model,config}.py`, its schema, template YAML, `tests/models/test_timesfm_config.py`, `test_timesfm_patient_split.py` (deleted), `test_training_windows.py`.

The mid-training evaluation cuts 10% or 96 steps off the end of each series, so short series never train. It moves to the held-out participants. `val_patient_ratio` and `eval_temporal_frac` go; `eval_during_training` and `eval_subsample` stay.

- [ ] Tests first: the coded-glucose case; `test_a_series_of_exactly_one_window_is_trained_on`; `test_evaluation_uses_held_out_participants`; both removed settings are refused. Fail, implement with `list_windows`, pass in `.venvs/timesfm`, commit.

### Task 6: TimesFM 3

**Files:** `src/models/timesfm3/{model,config}.py`, its schema, `tests/models/timesfm3/`, `test_training_windows.py`, `experiments/metabonet_2026/hpo/timesfm3/` if it uses the window builder.

- [ ] Tests first: the case; `test_no_cap_by_default`; `test_a_cap_draws_from_all_participants`; `val_fraction` is refused. Fail, implement, pass in `.venvs/timesfm3`, commit.

### Task 7: Moirai, Moirai 2 and MetaboNet's Moirai sweeps

**Files:** `src/models/moirai/{model,config}.py`, `src/models/moirai2/model.py`, `experiments/metabonet_2026/hpo/moirai/objective.py`, tests of each.

- [ ] Tests first: the cases; a missing covariate stays masked; `split_config` is gone from `MoiraiDataConfig`; the MetaboNet training frame keeps its empty rows, and its forecaster gets `imputation_threshold_mins=30` and `early_stopping_participants=0`. Fail, implement, pass in `.venvs/moirai`, commit.

### Task 8: MOMENT

**Files:** `src/models/moment/{model,config}.py`, its schema, `experiments/nocturnal/configs/models/moment/00_baseline.yaml`, template YAML, `tests/models/test_moment_*.py`, `test_training_windows.py`.

- [ ] Tests first: the case; `test_a_missing_covariate_takes_the_last_value_then_zero`; `test_predict_does_not_use_the_training_step`; no cap by default and a cap draws from all; `data_config.split_config` is refused. Fail, implement, pass in `.venvs/moment`, commit.

### Task 9: CGM-JEPA

**Files:** `src/models/cgm_jepa/{model,config}.py`, its schema, `tests/models/test_cgm_jepa.py`, `test_training_windows.py`.

- [ ] Tests first: the case; existing tests get a table instead of `(X, Y)`; `val_fraction` is refused. Fail, implement, pass, commit.

### Task 10: TimeGrad and the Ridge baseline

**Files:** `src/models/timegrad/{model,config}.py`, `src/models/baselines/model.py`, their tests, `test_training_windows.py`.

TimeGrad needs a window and no more: its sampler fills up the lags it reads before the context.

- [ ] Tests first: both cases; TimeGrad trains on a series of one window. Fail, implement, pass (main environment, `~/.conda/envs/timegrad3.11` where it can import), commit.

### Task 11: Toto

**Files:** `src/models/toto/model.py`, `tests/models/test_toto_runtime_contract_helpers.py`, `test_training_windows.py`.

The library validates on the end of every series, drops series shorter than ten forecasts, and shortens the context to fit the shortest series.

- [ ] Tests first: the case, on the windows the library itself produces; `test_a_series_of_exactly_one_window_is_trained_on`; validation windows come from held-out participants; the context is the configured one. Fail, implement by building the module's two datasets from the two lists, pass in `.venvs/toto`, commit. If the library cannot take them, keep its split inside the training participants and say so in the model's README.

### Task 12: TTM

**Files:** `src/models/ttm/{model,config}.py`, its schema and `TTMSplitConfigSchema` (deleted), `tests/models/test_ttm_*.py`, `tests/workflows/forecasting/test_factory_settings.py`, `test_training_windows.py`.

- [ ] Tests first: the case; no window is padded; scaling statistics come from training participants only; `fewshot_percent` defaults to 100 and 20 keeps the last 20% of each participant; `split_config` is refused. Fail, implement with `ForecastDFDataset`, once per list, pass in `.venvs/ttm`, commit.

### Task 13: Experiment settings in the nocturnal sweep

**Files:** `experiments/nocturnal/hpo/_shared/{objective,study_base}.py`, sweep YAML under `experiments/nocturnal/`, `tests/experiments/nocturnal/`.

**Interfaces, produces:** `data.imputation_threshold_mins`, `data.early_stopping_participants`, `data.early_stopping_seed` in the study config, each optional with the defaults above.

- [ ] Tests first: two models in one study get the same three values; a model config or search space that sets one is a `ValueError` naming it. Fail, implement, pass, commit.

### Task 14: The workflow, and what nobody uses any more

**Files:** `src/workflows/forecasting/pipeline.py`; delete `src/data/preprocessing/imputation.py`, `tests/data/data_cleaning/test_imputation.py`, `sktime` in `pyproject.toml`; READMEs, templates, docs that name removed settings.

- [ ] Tests first: `test_workflow_does_not_fill_glucose` (step 3 returns the loader's missing values); `test_workflow_and_sweep_train_on_the_same_glucose` with a stand-in model. Fail, implement, pass.
- [ ] `grep` for every removed name in `src experiments templates docs tests scripts` → no hits outside `agent_notes/` and archives.
- [ ] Whole suite: main environment and each model environment, compared with `main`. Commit.

### Task 15: Review and pull request

- [ ] One small real fit per family that has an environment here, on two or three cached participants per dataset. Record what ran and what did not.
- [ ] Fresh reviewer on the whole branch; fix what it finds.
- [ ] Push, open the pull request: what changed for a study, removed settings, longer training for TTM, TimesFM 3 and MOMENT, open pull requests that need updating.
