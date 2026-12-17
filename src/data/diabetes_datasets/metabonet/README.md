# MetaboNet Dataset

## Overview

MetaboNet consolidates public type 1 diabetes datasets (for example the Loop Observational Study, IOBP2 RCT, PEDAP, FLAIR and DCLP studies) into one table with consistent units and column names, resampled to a uniform 5-minute grid. The public release is pre-split 85/15 into train and holdout (test) sets.

- **Participants**: People with type 1 diabetes pooled from multiple source studies (about 1,500 patient-years in the public tier)
- **Sampling**: Uniform 5-minute grid (harmonized by MetaboNet; the loader does not resample)
- **CGM/insulin**: Vary by source study; device and insulin-delivery fields, when present, are stored as covariates
- **Splits**: `train` and `test` files, loaded separately (see Usage)
- **License**: No single license. MetaboNet bundles source datasets under their own terms: some under Creative Commons licenses (listed per dataset in the site's attribution section) and some that require data use agreements. Review the terms for each source dataset at https://metabo-net.org before use.

## Download Instructions

1. Sign in at https://metabo-net.org (request access if needed) and download the pre-split public train and holdout files (named like `metabonet_public_train.parquet` and `metabonet_public_test.parquet`).
2. Rename them to `train.parquet` and `test.parquet` and place them in `cache/data/metabonet/raw/`. CSV files named `train.csv` and `test.csv` are also accepted.

Expected structure:
```
cache/data/metabonet/raw/
    train.parquet    (or train.csv)
    test.parquet     (or test.csv)
```

Each split needs a patient ID column (`patient_id` or `id`), a timestamp column (`datetime`, `date` or `timestamp`) and `source_file`. The train split also needs glucose as `bg_mM`, or in mg/dL as `bg_mg_dl`, `CGM` or `cgm`.

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("metabonet", use_cached=True, load_all=True)
train = loader.processed_data                  # dict[patient_id, DataFrame]
static = loader.static_covariates              # one row per patient
piecewise = loader.piecewise_static_covariates # time-varying covariate intervals
test = loader.load_test_data()                 # {patient_id: {segment_id: DataFrame}}
```

- Processed paths below are relative to `cache/data/metabonet/processed/<policy>/`. The train split is processed once into `patient_timeseries_parquet/` and reused when `use_cached=True`.
- With `load_all=False` (the `get_loader` default) the train data is processed and cached but `processed_data` is left empty (`{}`); only the covariate tables are loaded. Use `load_all=True` to load the per-patient frames.
- `load_test_data()` splits each test patient into segments by `row_id`, `segment_id` or `window_id` when present, otherwise returns one `full` segment. The result is cached in `nested_test_data.pkl.gz`.

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | Timestamp from the raw `datetime`, `date` or `timestamp` column |
| patient_id | `<raw id>_<source key>`, where the source key is the cleaned `source_file` stem plus a 10-character hash; no three-letter prefix |
| bg_mM | Glucose (mmol/L): `bg_mM` as provided, or mg/dL `bg_mg_dl` / `CGM` / `cgm` divided by 18.01559 without rounding |
| other raw columns | Passed through unchanged, including the mg/dL source column |

No derived features (COB, IOB, time-of-day) are added. Static covariates are split off the train time series (the default):

- `age`, `age_of_diagnosis`, `ethnicity`, `extension_date`, `gender`, `is_test`, `is_pregnant`, `randomization_date`, `source_file` and `treatment_group` are removed and stored one row per patient in `loader.static_covariates` (`static_covariates.csv`).
- `height`, `weight`, `cgm_device`, `insulin_delivery_algorithm`, `insulin_delivery_device`, `insulin_delivery_modality`, `insulin_type_basal`, `insulin_type_bolus` and `subject_split_across_traintest` are removed and stored as value intervals in `loader.piecewise_static_covariates` (`piecewise_static_covariates.parquet`; columns `patient_id`, `covariate`, `start_datetime`, `end_datetime`, `value`, `value_type`).

Test segments keep all columns. Passing `keep_columns` limits train and test frames to those columns plus `patient_id` and `bg_mM`.

## Citation

MetaboNet Contest Dataset. Wolff MK, Calhoun P, Aiello EM, Qin Y, Royston SF. MetaboNet: The Largest Publicly Available Consolidated Data Set for Type 1 Diabetes Management. Journal of Diabetes Science and Technology. 2026. doi:10.1177/19322968261441637. Landing page: https://metabo-net.org. Source datasets carry their own attribution requirements, listed on the site.
