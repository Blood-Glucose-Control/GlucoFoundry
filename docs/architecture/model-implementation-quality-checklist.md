# Model Implementation Quality Checklist

Status: active contributor standard for all model-family migrations and refactors.

This checklist defines the minimum quality bar for model modules under
[`src/models/`](/src/models)
and related workflow integration points.

## Purpose

Ensure model implementations are:

1. Consistent across families.
2. Easy to reason about and maintain.
3. Safe to evolve without interface drift.
4. Validated by a shared, repeatable test contract.

## Scope

Apply this checklist whenever a PR changes:

- model classes/configs in `src/models/*`,
- model factory/adapter wiring in
  [`modeling.py`](/src/workflows/forecasting/modeling.py),
- model config schemas in
  [`model_configs.py`](/src/config/schemas/model_configs.py).

## 1) Interface consistency contract

### Required public contract

Each model implementation should conform to the same public surface inherited
from the base model framework unless there is a documented, necessary exception.

- Constructor accepts a typed config object (model-specific config dataclass).
- Consistent implementation of required properties (for example:
  `training_backend`, `supports_zero_shot`, probabilistic support flag).
- Predict/fit/load/save behavior follows base-class contract semantics.
- Covariates are listed in `covariate_cols` and the target is `target_col`, in
  both the config class and the YAML schema. `covariate_cols` defaults to `[]`
  (glucose only) for every model: covariates are always an explicit choice,
  and a model never adds ones its config does not list.
- Each setting has one name in the config class, the YAML schema and the
  workflow factory: `learning_rate` (never `lr`), `forecast_length`,
  `model_path`, `interval_mins` (the sampling interval in minutes, never
  `resolution_min`). A model that does not read a setting does not declare
  it. Translate to a backend's own name (e.g. AutoGluon's `lr`)
  only where the config hands it to that backend.
- Chronos-2's learning rate, step count and batch sizes follow this rule
  (#267). They are `learning_rate`, `max_steps` (gradient steps, as in Toto),
  `batch_size` (the training batch size) and `eval_batch_size` (the prediction
  batch size of the fitted predictor; Toto uses the same name).
  `Chronos2Config.get_autogluon_hyperparameters` is the one place they become
  AutoGluon's `fine_tune_lr`, `fine_tune_steps`, `fine_tune_batch_size` and
  `batch_size`. A Chronos-2 YAML that uses AutoGluon's `fine_tune_lr`,
  `fine_tune_steps` or `fine_tune_batch_size` fails.
- These settings still have a second name. They are not deliberate
  exceptions; nobody has decided on them yet:
  - Chronos-2's `fine_tune_logging_steps` (the base config and TTM have
    `logging_steps`);
  - `max_epochs` in DeepAR, PatchTST, TFT and TiDE (`num_epochs` elsewhere);
  - Toto's `train_batch_size` (`batch_size` elsewhere);
  - TimeGrad's `freq`, a pandas string (`interval_mins` elsewhere).
- The workflow factory adds no training defaults of its own. A batch size,
  epoch count or learning rate reaches the model only when the YAML or the
  caller gives one; otherwise the model's default applies. Every setting a
  search space tunes must reach the model
  (`tests/workflows/forecasting/test_factory_settings.py`).

### Allowed deviations

Deviations are allowed only when model backend constraints require them
(for example AutoGluon-managed training internals). In that case:

1. Document the reason in module docstring and PR notes.
2. Keep external/public behavior consistent with the shared contract.
3. Add targeted tests proving parity at the public interface level.

## 2) Module structure and ordering standard

To keep modules readable and uniform, use this section order:

1. Module docstring (purpose + backend notes)
2. Imports
3. Constants/helpers (if any)
4. Config class
5. Model class
6. Public methods/properties in stable order:
   - lifecycle/init
   - required properties
   - training path
   - inference path
   - serialization/load/save helpers
   - private helpers

When reordering in existing files, preserve behavior and keep the diff focused.

The config class must import without the model's packages, so that the core test
suite can check it against its schema. If `model.py` imports those packages at
the top, the package's `__init__.py` imports only the config, as
`src/models/ttm/__init__.py` does. Import the model class from the package's
`model` module
(`tests/workflows/forecasting/test_model_config_imports.py` checks every model).

## 3) Dead code and drift control

Before merging model changes:

- Remove unused helpers/branches that no longer serve active runtime paths.
- Eliminate duplicate logic already centralized in shared bases/adapters.
- Avoid parallel legacy pathways unless explicitly transition-scoped and tracked.

## 4) OOP quality requirements

### Encapsulation

- Keep backend-specific details private/internal where possible.
- Expose only stable, intentional public methods.

### Abstraction

- Reuse base abstractions (`BaseTimeSeriesFoundationModel`, adapters, schema
  loaders) instead of duplicating workflow logic per model.

### Inheritance

- Inherit from shared base classes when behavior is shared.
- Override narrowly and intentionally; avoid copy-paste subclassing patterns.

### Polymorphism

- Model classes should be interchangeable at the workflow layer via shared
  factory and base interfaces.
- Workflow code should depend on shared contracts, not model-specific internals.

## 5) Documentation and docstring standard

- Module docstring explains:
  - backend/runtime role,
  - key behavior differences,
  - invariants/limitations that affect usage.
- Class docstring explains intended use and contract obligations.
- Method docstrings explain inputs/outputs and side effects when non-trivial.
- Keep tone concise, factual, and implementation-aligned.

## 6) Linting and static quality gates

No model PR should merge with lint warnings/errors in touched model modules.

Minimum checks for touched Python files:

```bash
ruff check <touched model + workflow/schema files>
```

If formatting hooks apply, rerun checks after formatter changes.

## 7) Required test contract for each model family

Each model family should have tests covering:

1. **Schema/config validation**
   - valid config fixture passes;
   - invalid field/type fails with actionable error;
   - a setting the schema does not declare is rejected, and no field has an
     alias: each setting has one name;
   - the config class and the YAML schema have the same defaults
     (`tests/workflows/forecasting/test_model_config_field_names.py` checks
     every model).
2. **Factory wiring**
   - the family has an entry in `MODEL_REGISTRY`;
   - every schema field given to the factory reaches the config class, and an
     undeclared one fails
     (`tests/workflows/forecasting/test_factory_settings.py` checks every
     model and every model YAML in the repo).
3. **Core public behavior**
   - required properties/method expectations are satisfied;
   - load/save/predict path assumptions tested where practical.
4. **Regression coverage**
   - at least one fixture-backed real config from
     `experiments/<name>/configs/models/<family>/` (or the
     `templates/experiment/configs/models/<family>/` baseline).
5. **Field semantics consistency**
   - parameters with similar names (for example `batch_size` vs
     `eval_batch_size`) are either intentionally distinct and documented, or
     normalized to one canonical field with tests.

## 8) PR acceptance checklist (must pass)

- [ ] Public model interface remains consistent with shared contract.
- [ ] Any required deviations are explicitly documented and justified.
- [ ] Dead/duplicate code removed from touched surfaces.
- [ ] Module/class/method ordering follows the repository standard.
- [ ] Docstrings updated to reflect actual behavior.
- [ ] Touched files pass lint with zero warnings/errors.
- [ ] Required family test contract is present and passing.
- [ ] Config schema artifacts regenerated when schema contracts changed.
- [ ] Model PR description links this checklist and states which gates were
      validated.

## 9) Enforcement strategy

Use this checklist as a gating review rubric for every model-related PR wave.
When practical, convert checklist items into automated tests (contract tests and
schema/fixture validation) so quality does not rely only on manual review.

Current automated contract entrypoint:

```bash
pytest -q tests/models/test_model_family_contract_suite.py
```
