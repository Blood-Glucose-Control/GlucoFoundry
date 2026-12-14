---
name: glucofoundry-python-quality-gates
description: Repository quality gate for Python edits. Use whenever changing Python files, especially src/models, schema adapters, workflow model wiring, or dataset loaders under src/data.
---

# GlucoFoundry Python Quality Gates

Use this skill for Python changes in this repository.

## 1) Interpreter expectations

- Use the shared `.venv` for general/core work.
- For model-family (`src/models/*`) work and model training/inference flows, use the model-specific
  environment in `.venvs/<family>/bin/python` when that family has isolated deps.
- If imports are unexpectedly unresolved in model code, verify the selected
  interpreter before concluding the code is broken.

Reference:
- `docs/contributing.md` model-family interpreter section and mapping template.

## 2) Model-change checklist requirement

If changes touch model-family code or model wiring (for example `src/models/*`,
`src/workflows/forecasting/modeling.py`, or `src/config/schemas/model_configs.py`):

1. Open and follow `docs/architecture/model-implementation-quality-checklist.md`.
2. Use its PR acceptance items as a merge gate.
3. Include checklist-driven validation in the final report.

## 2b) Dataset-change checklist requirement

If changes touch dataset loaders or their wiring (for example
`src/data/diabetes_datasets/*`, `src/data/dataset_configs.py`,
`src/data/loader_registry.py`, `src/data/utils/patient_id.py`, or
`src/data/demographics.py`):

1. Open and follow `docs/architecture/dataset-implementation-quality-checklist.md`.
2. Use its PR acceptance items as a merge gate.
3. Run `pytest -q tests/data/test_dataset_loader_contract_suite.py` and the
   dataset's own synthetic-fixture tests; report both in the final report.

## 3) Validation order

1. Implement code changes.
2. Run targeted lint/tests for touched behavior.
3. Run pre-commit/format hooks on the changed files.
4. Run the type-check final gate (below) once, at the end.
5. Report: tests/lint status + final type-check status.

## 4) Type-check final gate

Run once at the end, on touched Python files only:

1. Run Pylance diagnostics on the touched files and fix all error-severity
   diagnostics. If formatters/pre-commit modified files afterwards, rerun on
   those files only.
2. If Pylance is unavailable, the accepted fallback is
   `.venv/bin/pyright <files>`, compared against the `origin/main` baseline
   (only new errors block).
3. The pre-commit pyright hook covers only `(src|tests)/(models|workflows|configs)`;
   files outside those paths still need the gate above.
4. Don't mark work complete until the gate is clean, or explicitly document any
   approved exception.

- Use the canonical checkout root (`git rev-parse --show-toplevel`) as the
  workspace root for diagnostics, not a symlinked/aliased path.
