!!! warning "Under Construction"
    This documentation is currently under active development and subject to change.
    Some sections may be incomplete or missing.

# Data Documentation

## Overview
This document describes the data sources and the standardized format that the
GlucoFoundry data pipeline produces for glucose time-series modeling.

## Historical Context
Our benchmark pipeline was originally built on the Kaggle Bristol Type 1 Diabetes Dataset, which has influenced some of our naming conventions and data structures. This historical context helps explain certain design decisions:

- Column naming convention: The `-0:00` suffix in column names (e.g., `bg-0:00`) indicates current time measurements. While we could use `+1:00` for future measurements, this is not currently utilized in our pipeline.
- Time intervals: The Kaggle dataset combines data from different types of continuous glucose monitors (CGMs):
  - Dexcom users: 5-minute intervals
  - Libre users: 15-minute intervals
- The `time` column was originally used to distinguish between these different interval types in the Kaggle dataset

## Important Implementation Notes
- The `datetime` column serves as the index for data manipulation
- While models focus on row relationships rather than timestamps, maintaining consistent intervals is crucial
- Missing data must be either filled or imputed to ensure data quality
- These requirements apply across all supported datasets

## Supported Datasets

The pipeline ships loaders for the datasets registered in
`src/data/dataset_configs.py`. Resolve the current list at runtime:

```python
from src.data.dataset_configs import list_available_datasets

list_available_datasets()
# ['aleppo_2017', 'brown_2019', 'cgmacros', 'lynch_2022',
#  'metabonet', 'tamborlane_2008']
```

## Data Format Standardization

All datasets are transformed into a standardized format for our benchmark pipeline. The following sections detail the required columns and dataset-specific features.

### Core Columns (Required for All Datasets)

| Column     | Type                   | Description                                 | Source                    | Required?    |
| ---------- | ---------------------- | ------------------------------------------- | ------------------------- | ------------ |
| `datetime` | `pd.Timestamp` (INDEX) | Primary timestamp for data manipulation     | Created during processing | **Required** |
| `patient_id`    | `str`                  | Patient identifier                          | Original dataset          | **Required** |
| `bg_mM`    | `float`                | Blood glucose measurement in mmol/L         | Original dataset          | **Required** |

### Optional Columns (Enhance Features but Don't Block Processing)

| Column                | Type    | Description                                       | Source           | Notes                    |
| --------------------- | ------- | ------------------------------------------------- | ---------------- | ------------------------ |
| `dose_units`          | `float` | Insulin dose in units                             | Original dataset | Enables IOB calculation  |
| `carbohydrate_g`      | `float` | Carbohydrate intake in grams                      | Original dataset | Enables COB calculation  |
| `msg_type`            | `str`   | Message type indicator ('ANNOUNCE_MEAL' or empty) | Derived          | -                        |
| `rate`                | `float` | Basal insulin rate in U/hr                        | Original dataset | Enables basal rollover   |
| `basal_duration_mins` | `float` | Duration of a basal rate in minutes               | Original dataset | Used with `rate`         |

Use these canonical names. The preprocessing pipeline rejects legacy names
such as `food_g`.

### Derived Physiological Features

These columns are computed by the preprocessing pipeline. If the source column is missing or all NaN, these will be set to NaN.

| Column                 | Type    | Description                              | Source                        |
| ---------------------- | ------- | ---------------------------------------- | ----------------------------- |
| `cob`                  | `float` | Carbohydrates on board in grams          | Derived from `carbohydrate_g` |
| `carb_availability`    | `float` | Estimated total carbohydrates in blood   | Derived from `carbohydrate_g` |
| `iob`                  | `float` | Insulin on board in units                | Derived from `dose_units`     |
| `insulin_availability` | `float` | Insulin in plasma                        | Derived from `dose_units`     |

!!! note "CGM-Only Datasets"
    CGM-only datasets (e.g., some Type 2 diabetes patients, pre-training scenarios) are supported. The pipeline will skip COB/IOB calculations and set those features to NaN if the source columns are missing.

### Optional Activity Metrics
These columns are included when the source records them:

| Column       | Type    | Description                              |
| ------------ | ------- | ---------------------------------------- |
| `calories`   | `float` | Calories burned                          |
| `step_count` | `float` | Number of steps taken                    |
| `hr_bpm`     | `float` | Heart rate in beats per minute           |
| `activity`   | `float` | Activity measure, as provided by source  |

### Dataset-Specific Features

Each dataset documents its additional columns in the "Output Columns" section
of its README (`src/data/diabetes_datasets/<name>/README.md`).

### Patient Demographics

Demographic fields use a shared, canonical vocabulary defined in
`src/data/demographics.py` (for example `age_years`, `sex`, `diabetes_type`,
`device`, `insulin_modality`, `hba1c_pct`). Each field declares a `kind`
(categorical or continuous) and a `temporality`:

- **Static** fields (one value per patient) are summarized by
  `DatasetBase.patient_demographics`: a `patient_id`-indexed table with one
  column per field the dataset provides.
- **Time-varying** fields (for example a mid-study pump or CGM switch, or
  repeated HbA1c measurements) are summarized by `DatasetBase.patient_attributes`:
  a long table with columns `patient_id`, `field`, `value`, `valid_from`
  (inclusive) and `valid_to` (exclusive; `NaT` means until the end of record).

Both tables are derived from per-row columns after `load_data()`, built on
first access, and cached on the loader. When the data was loaded from the
processed cache, they are also saved as Parquet under the dataset's
`processed/patient_tables/` directory and read back on later loads instead of
being rebuilt. Reprocessing the dataset discards them. Reprocess a dataset
only while no other process is loading it: the processed cache is rewritten in
place, so a concurrent load can read a mix of old and new patient files. A
loader exposes demographics by naming per-row columns with the canonical field
names, or by setting `DEMOGRAPHIC_COLUMN_MAP` to map raw column names onto
canonical ones.
Datasets without demographics return empty tables.
`dataset_info["demographics_coverage"]` reports, per field present, its
temporality and how many patients have a value.

To get each episode's demographics, use
`src.data.demographic_resolution.resolve_episode_demographics`. It joins static
fields by patient and resolves each time-varying field as of the episode's
anchor timestamp. Nocturnal evaluation runs write this per-episode snapshot to
`demographics.parquet` next to `episodes.parquet`. Join the two files on
`patient_id` and `anchor`. The file is only written when the dataset provides
demographic fields.

## Adding a Dataset

Each dataset is a self-contained package under
`src/data/diabetes_datasets/<name>/` that registers itself with the loader
registry, so no core module needs to import it:

```
src/data/diabetes_datasets/<name>/
├── __init__.py
├── <name>.py          # DatasetBase subclass (the loader)
├── data_cleaner.py    # dataset-specific raw -> standard transformations
├── register.py        # register_dataset(DatasetSpec(...))
└── README.md          # licence, download steps, output columns, citation
```

The loader reads raw files from `cache/data/<name>/raw/`, maps them onto the
columns above, runs each patient through `preprocessing_pipeline`
(`src/data/preprocessing/pipeline.py`), and caches the result under
`cache/data/<name>/processed/`. Once registered, the dataset is available by
name:

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("<name>", use_cached=False, parallel=True, max_workers=8)
```

Follow the
[Dataset Implementation Quality Checklist](../../architecture/dataset-implementation-quality-checklist.md)
for the full contract, the README and test requirements, and the PR acceptance
items. `src/data/diabetes_datasets/cgmacros/` is a compact reference
implementation.

## Future Improvements
   - Rename `bg-0:00` to `bg_mgdl-0:00` to explicitly include units
   - Evaluate the need for the `-0:00` suffix in column names
   - Standardize time interval handling across all datasets
   - Implement automated data validation checks
   - Add data quality metrics reporting
