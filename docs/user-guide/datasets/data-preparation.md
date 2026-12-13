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

| Column       | Type    | Description                                       | Source           | Notes                    |
| ------------ | ------- | ------------------------------------------------- | ---------------- | ------------------------ |
| `dose_units` | `float` | Insulin dose in units                             | Original dataset | Enables IOB calculation  |
| `food_g`     | `float` | Carbohydrate intake in grams                      | Original dataset | Enables COB calculation  |
| `msg_type`   | `str`   | Message type indicator ('ANNOUNCE_MEAL' or empty) | Derived          | -                        |
| `rate`       | `float` | Basal insulin rate in U/hr                        | Original dataset | Enables basal rollover   |

### Derived Physiological Features

These columns are computed by the preprocessing pipeline. If the source column is missing or all NaN, these will be set to NaN.

| Column                 | Type    | Description                              | Source                    |
| ---------------------- | ------- | ---------------------------------------- | ------------------------- |
| `cob`                  | `float` | Carbohydrates on board in grams          | Derived from `food_g`     |
| `carb_availability`    | `float` | Estimated total carbohydrates in blood   | Derived from `food_g`     |
| `iob`                  | `float` | Insulin on board in units                | Derived from `dose_units` |
| `insulin_availability` | `float` | Insulin in plasma                        | Derived from `dose_units` |

!!! note "CGM-Only Datasets"
    CGM-only datasets (e.g., some Type 2 diabetes patients, pre-training scenarios) are supported. The pipeline will skip COB/IOB calculations and set those features to NaN if the source columns are missing.

### Optional Activity Metrics
These columns are available but not typically used in statistical models:

| Column       | Type    | Description                            |
| ------------ | ------- | -------------------------------------- |
| `cals-0:00`  | `float` | Total calories burnt in last 5 minutes |
| `steps-0:00` | `float` | Number of steps taken                  |
| `hr-0:00`    | `float` | Heart rate                             |

### Dataset-Specific Features

#### Kaggle Dataset
| Column | Type           | Description                                                      |
| ------ | -------------- | ---------------------------------------------------------------- |
| `time` | `pd.Timestamp` | Time of day (HH:MM:SS) - Used to determine patient interval type |

#### Lynch Dataset

#### Aleppo Dataset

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

## Dataset Standardization Process

To add a new dataset to the pipeline, follow these steps:

### 1. Directory Structure
```
cache/data/{dataset_name}/
│   ├── raw/                    # Original data files
│   |   └── .gitkeep
│   └── processed/              # Processed and cached data
|   |   └── .gitkeep
src/data/diabetes_datasets/
├── ${dataset_name}/
│   ├── __init__.py             # Data initialization
│   ├── ${dataset_name}.py      # Data loader class
│   ├── data_cleaner.py         # Data cleaning functions specific ONLY to this dataset
│   └── README.md               # Instructions on how to access raw data, and where it should go.
```

### 2. Implementation Steps

#### 2.1 Create Data Loader
- Create a new file: `src/data/diabetes_datasets/${dataset_name}/${dataset_name}.py`
- Inherit from `DatasetBase` class
- Implement caching mechanism to avoid reprocessing
- Raw data should be fetchd via API of the host if available (We are thinking of just hosting a private HF datasets now)
```python
class ${DatasetName}Loader(DatasetBase):
    def __init__(self, cache=True):
        super().__init__()
        self.cache = cache
        # Implementation details...
```

#### 2.2 Data Cleaning and Transformation
Implement a data cleaner that performs the following steps in order:

1. **Column Standardization**
      - Map original column names to standardized format
      - Ensure all required columns are present
      - Ensure `datatime` column exists
      - Convert data types as needed

2. **Data Cleaning**
      - Remove duplicate entries
      - Handle missing values
      - Validate data ranges

3. **Time Series Processing**
      - Call `data_transforms.ensure_regular_time_intervals(cleaned_df)`
      - This creates missing rows to maintain consistent intervals
      - Missing data will be imputed in the benchmark pipeline

4. **Derived Features**
      - Generate carbohydrate-related features:
         ```python
         data_transforms.create_cob_and_carb_availability_cols(df)
         ```
      - Generate insulin-related features:
         ```python
         data_transforms.create_iob_and_ins_availability_cols(df)
         ```
#### 2.3 Running the loader

Invoke the loader to process and cache a dataset (run on whatever compute you
have — local or a cluster; GlucoFoundry does not prescribe a scheduler):

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader(
    data_source_name="{dataset}",
    use_cached=False,
    parallel=True,
    max_workers=30,
)
```

### 3. Documentation
Document all the changes

### 4. Reference Implementation
See `src/data/diabetes_datasets/aleppo_2017/` for a working example of dataset implementation.

## Future Improvements
   - Rename `bg-0:00` to `bg_mgdl-0:00` to explicitly include units
   - Evaluate the need for the `-0:00` suffix in column names
   - Standardize time interval handling across all datasets
   - Implement automated data validation checks
   - Add data quality metrics reporting
   - Create dataset-specific documentation templates
