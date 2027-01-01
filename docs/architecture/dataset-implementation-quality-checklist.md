# Dataset Implementation Quality Checklist

Status: active contributor standard for adding or changing dataset loaders.

This checklist sets the minimum quality bar for dataset loaders under
[`src/data/diabetes_datasets/`](/src/data/diabetes_datasets) and the registry
and data-contract modules they plug into. It complements the
[Data Preparation](../user-guide/datasets/data-preparation.md) guide, which
describes the standardized data format.

## Purpose

Ensure dataset loaders are:

1. Usable: licence, access route and provenance are known and recorded.
2. Interchangeable: every loader produces the same per-patient data contract.
3. Self-describing: users can obtain the raw data and understand the outputs
   without reading the code.
4. Testable without real data: tests run in CI on synthetic fixtures.

## Scope

Apply this checklist whenever a PR:

- adds or changes a loader package under `src/data/diabetes_datasets/<name>/`;
- changes dataset configs ([`dataset_configs.py`](/src/data/dataset_configs.py)),
  the loader registry ([`loader_registry.py`](/src/data/loader_registry.py)),
  patient-ID formatting ([`patient_id.py`](/src/data/utils/patient_id.py)) or the
  demographic vocabulary ([`demographics.py`](/src/data/demographics.py)).

## 1) Admission criteria

Before writing a loader, confirm the following and record it in the dataset
README (§5):

- **Licence and terms.** The data licence or data-use terms allow research use.
  Record the licence as stated by the host (for example CC BY 4.0, CC BY-NC-SA
  4.0, or the host's data-use terms), including non-commercial or share-alike
  conditions.
- **Access.** Record how the raw files are obtained: open download,
  registration, or a data-use agreement. Raw data is never committed to the
  repository or re-hosted; users download it from the original host.
- **Provenance.** Cite the original source. When a third-party collection
  redistributes the data, prefer the original host and note any differences.
- **Cohort.** Record the participant count and population (for example type 1
  diabetes, type 2 diabetes, prediabetes, no diabetes), the CGM device(s) and
  the native sampling interval.
- **Privacy.** The data must be de-identified at the source. Private or
  proprietary datasets do not belong in this repository; register them from a
  downstream fork instead (§2).

## 2) Package layout and registration

```
src/data/diabetes_datasets/<name>/
├── __init__.py
├── <name>.py          # DatasetBase subclass (the loader)
├── data_cleaner.py    # dataset-specific raw -> standard transformations
├── register.py        # registers the dataset with the loader registry
└── README.md          # see §5
```

- `<name>` is lowercase snake_case: first author or study plus year (for
  example `aleppo_2017`), or the dataset's own name (for example `cgmacros`).
  It is the registry name, the `DatasetConfig.cache_path`, and the directory
  under `cache/data/`.
- `register.py` calls
  `register_dataset(DatasetSpec(name=..., config=..., loader_factory=...))`.
  The registry discovers every `diabetes_datasets/*/register.py` automatically,
  so core modules never import the dataset package.
- The `loader_factory` accepts the keyword arguments that `get_loader()`
  forwards (`keep_columns`, `use_cached`, `parallel`, `max_workers`,
  `load_all`) and uses the ones the loader needs.
- The `DatasetConfig` (`src/data/models.py`) records `source`
  (`DatasetSourceType`), `cache_path`, `required_files`, `url`, `description`
  and `citation`. Built-in datasets define it as a constant in
  `src/data/dataset_configs.py`.
- `required_files` lists the files or folders that must exist under
  `cache/data/<name>/raw/`. `CacheManager.ensure_raw_data` checks them and, for
  `MANUAL` sources, raises an error with download instructions when they are
  missing.
- Use `source=DatasetSourceType.URL` for open-access files that scripts can
  download, and `MANUAL` otherwise. A `URL` config lists each file and its
  SHA-256 in `downloads`; list only the files the loader reads. See
  [direct downloads](../cache-system.md#direct-downloads).
- Declare a unique patient-ID prefix of three lowercase letters as
  `patient_id_prefix` on the `DatasetSpec` in `register.py`. Registration
  rejects a malformed or duplicate prefix, so no core module needs editing.

## 3) Loader contract

- Subclass `DatasetBase`
  ([`dataset_base.py`](/src/data/diabetes_datasets/dataset_base.py)) and
  implement:
  - `dataset_name`: returns the registry name as a constant;
  - `description`: a short summary of the source, cohort and devices;
  - `load_raw()`: resolves the raw files with
    `self.cache_manager.ensure_raw_data(self.dataset_name, self.dataset_config)`
    and reads them;
  - `_process_and_cache_data()`: cleans every patient, saves the result with
    `self.cache_manager.save_full_processed_data(...)`, and returns it. The
    Parquet cache needs unique string column names, a single-level index, and
    no `object` column that mixes numbers and text. Never write into the
    processed directory yourself. A loader that needs its own
    file layout writes inside `self.cache_manager.write_snapshot(...)` (see
    [processed snapshots](../cache-system.md#processed-snapshots)).
- In `__init__`, set `use_cached`, `keep_columns`, `cache_manager`
  (`get_cache_manager()`) and `dataset_config`
  (`get_dataset_config(self.dataset_name)`), then call `self.load_data()`.
  `DatasetBase.load_data()` reads the processed cache when `use_cached=True`
  and otherwise calls `_process_and_cache_data()`.
- `processed_data` is a `dict[str, pd.DataFrame]` keyed by patient ID. Each
  frame:
  - is indexed by a `DatetimeIndex` named `datetime` on a regular grid;
  - contains `patient_id` and `bg_mM` (glucose in mmol/L). Pass native
    mmol/L through; convert mg/dL with `src.utils.unit.mg_dl_to_mmol_l`
    (divide by 18.01559). Never round glucose during cleaning, feature
    generation or storage. See [glucose units](../user-guide/datasets/data-preparation.md#glucose-units);
  - names optional inputs with the canonical names in `ColumnNames`
    (`src/data/models.py`): `msg_type` and `carbohydrate_g` for meals,
    `dose_units` for insulin, `rate` and `basal_duration_mins` for basal
    delivery, and `hr_bpm`, `step_count`, `calories` and `activity` for
    activity. The preprocessing pipeline rejects legacy names such as `food_g`.
- Build patient IDs with `format_patient_id("<name>", raw_id)`, which produces
  `<prefix>_<number>`, unless the source already provides stable, namespaced
  IDs (a documented exemption in the contract suite).
- Pass each patient through `preprocessing_pipeline`
  (`src/data/preprocessing/pipeline.py`). It validates the required columns and
  derives carbohydrate and insulin features (`cob`, `iob`, and their
  availability curves). Missing optional inputs are allowed; CGM-only datasets
  get NaN for the derived features. With `use_aggregation=True` it first puts
  the rows on a regular time grid and combines those that share a step. Without
  it, the cleaner must have built the grid: irregular rows are an error.
  When both `rate` and `dose_units` are present, pass `basal_delivery_type`:
  `"temp"` for explicit-duration basal records (with `basal_duration_mins`),
  or `"automated"` for rates that persist until the next rate-change event.
  Leave `insulin_model` and `carb_model` at their defaults: the processed
  snapshot does not record the activation model (see
  [Activation models and the processed cache](../cache-system.md#activation-models-and-the-processed-cache)).
- Raise an error when a patient cannot be processed, so a dataset with patients
  missing, or saved without their features, is never cached as complete. To try
  every patient first and name all that failed, use `raise_for_failed_patients`
  (`src/data/utils/patient_failures.py`).
- Document the native sampling interval and any resampling or sensor-selection
  choice in the README.

### Participants and columns

- **Follow the published study's exclusions.** If the study left participants out
  of its analysis, for health criteria, data quality or too little data, the
  loader leaves them out too. Check the result against the paper's participant
  counts. Don't add a rule that only one experiment needs, such as a minimum
  number of nights; that belongs in the experiment.
- **Exclude what the source can't explain.** When source data is wrong and the
  source's own documentation doesn't say how to correct it, leave the affected
  participants out. Don't apply a correction based on a guess. Report the problem
  to the dataset's authors, and look again when they publish a new version.
- **Record every exclusion.** List the participants in one constant,
  `EXCLUDED_PARTICIPANTS`, in `data_cleaner.py`. Say in the README who is left out,
  why, and how they were identified.
- **Load every usable signal the source has,** not glucose alone: insulin, meals,
  activity, sleep, meter readings, lab results and participant attributes. If a
  signal has no canonical column name, propose one in the issue, because other
  datasets will follow it. List in the README what the loader leaves out and why.
- **Don't add a script for one dataset to `scripts/`.** That folder is for tools
  that work across datasets. Evidence for a cleaning decision goes in the README or
  the pull request description.

## 4) Demographics

- Expose patient attributes with the canonical vocabulary in
  `CANONICAL_DEMOGRAPHICS` (`src/data/demographics.py`), listed under
  [Demographic fields](../user-guide/datasets/data-preparation.md#demographic-fields):
  name per-row columns
  with canonical field names, or map raw names onto them with the loader's
  `DEMOGRAPHIC_COLUMN_MAP`.
- For categorical fields (for example `diabetes_type` and `sex`), use only the
  declared categories; building the demographics tables rejects anything else.
  Translate raw codes with the loader's `DEMOGRAPHIC_VALUE_MAP`, and record in
  the README how the source labels map onto the categories.
- Take `diabetes_type` from the source's own classification, criteria or
  inclusion criterion, never from thresholds chosen by the loader. See
  [Diabetes status](../user-guide/datasets/data-preparation.md#diabetes-status)
  for the values and rules.
- If the dataset needs a field or category that the vocabulary lacks, extend
  the vocabulary in its own change instead of adding loader-specific names.
- Datasets without demographics are allowed; their demographics tables are
  empty.

## 5) Dataset README

`src/data/diabetes_datasets/<name>/README.md` starts with an H1 title and
contains these sections, in this order:

1. `## Overview`: cohort, size, duration, CGM device and interval, other
   modalities, and a `- **License**: ...` line.
2. `## Download Instructions`: download URL, the target folder
   `cache/data/<name>/raw/`, and the expected raw directory structure.
3. `## Output Columns`: every processed column with units and meaning,
   including the patient-ID format.
4. `## Citation`: the dataset or paper citation and the landing URL.

Optional sections such as `## Data Files`, `## Usage` and `## Notes` can sit
between them. The CGMacros README
([`cgmacros/README.md`](/src/data/diabetes_datasets/cgmacros/README.md)) is a
reference example.

## 6) Tests

- Add `tests/data/test_<name>*.py` (`<name>` may omit a trailing `_<year>`).
  Build small **synthetic** raw files shaped like the real ones, and never
  commit real data. Cover:
  - the data cleaner: column mapping, unit conversion, the patient-ID format,
    and edge cases the source has (missing values, duplicate timestamps, mixed
    devices);
  - the loader: process, cache and reload with `use_cached=True`, using a
    `CacheManager(cache_root=<tmp_path>)` patched into the loader module.
- Tests must not need network access or the real dataset.
- Optional: if BabelBetes covers the study, compare the loader's real output with
  it. See [Compare a loader with BabelBetes](../user-guide/datasets/babelbetes-comparison.md).
- The contract suite (§9) covers the new dataset automatically once its
  `register.py` exists.

## 7) Linting and static quality gates

- Touched files pass `ruff check` and `ruff format` (run through
  `pre-commit`; see
  [Running CI checks locally](../contributing.md#running-ci-checks-locally)).
- Touched Python files pass the repository type check (Pylance or `pyright`).

## 8) PR acceptance checklist (must pass)

- [ ] Licence or terms, access route, provenance and cohort recorded in the
      README; no raw data committed.
- [ ] Package layout and `register.py` follow §2; `DatasetConfig` and the
      patient-ID prefix added.
- [ ] Loader follows the `DatasetBase` and output contract in §3.
- [ ] Exclusions follow the published study and are recorded in the README; every
      usable signal is loaded, or listed there as left out.
- [ ] Demographics mapped onto the canonical vocabulary, or documented as
      unavailable.
- [ ] README has the required sections (§5).
- [ ] Synthetic-fixture tests added and passing.
- [ ] Check numerical reference values after processing and cache reload.
      If conversion or storage precision changes, bump `GLUCOSE_CONVERSION_POLICY`
      (see [processed-cache versioning](../cache-system.md#processed-cache-versioning)).
- [ ] `pytest -q tests/data/test_dataset_loader_contract_suite.py` passes.
- [ ] Touched files pass lint and type checks.
- [ ] PR description links this checklist and states which gates were
      validated.

## 9) Enforcement

Automated contract entry point:

```bash
pytest -q tests/data/test_dataset_loader_contract_suite.py
```

For every dataset with a `register.py`, the suite checks:

- registration and `cache_path` naming;
- compatibility with the `get_loader()` keyword arguments;
- a single concrete `DatasetBase` subclass whose `dataset_name` matches;
- the README sections and licence line;
- the patient-ID prefix;
- a dedicated test module.

The suite lists its exemptions explicitly. It fails when an exemption is no
longer needed, so each exemption is removed once its gap is fixed.
