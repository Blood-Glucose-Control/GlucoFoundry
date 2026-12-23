# Aleppo 2017 (REPLACE-BG) Dataset

## Overview

The REPLACE-BG randomized trial compared continuous glucose monitoring (CGM) used with and without routine confirmatory blood glucose monitoring (BGM) in adults with well-controlled type 1 diabetes.

- **Participants**: 226 adults with type 1 diabetes (149 CGM-only, 77 CGM + BGM control)
- **Duration**: 6 months
- **CGM**: Dexcom G4; resampled to the most common reading interval (5 minutes)
- **Insulin**: Pump bolus, basal and bolus-wizard (carb) records where uploaded; not every patient has every record type
- **License**: No named license; use is governed by the Jaeb public-dataset terms of use accepted at download (study-specific attribution required, data provided without warranty). See https://public.jaeb.org/dataset/546.

## Download Instructions

1. Download the public dataset from https://public.jaeb.org/dataset/546 (enter your name, email, institution and planned use, and accept the terms). The dataset is also listed at https://github.com/IrinaStatsLab/Awesome-CGM/wiki/Aleppo-(2017).
2. Extract the archive into `cache/data/aleppo_2017/raw/` so that `Data Tables/` sits directly under `raw/`.

Expected structure:
```
cache/data/aleppo_2017/raw/
    Data Tables/
        HDeviceBasal.txt
        HDeviceBolus.txt
        HDeviceCGM.txt
        HDeviceWizard.txt
        ...            (other pipe-separated tables)
```

The loader imports every `*.txt` table in `Data Tables/` into `cache/data/aleppo_2017/aleppo.db` (SQLite), writes one CSV per patient to `cache/data/aleppo_2017/interim/`, then processes those into `cache/data/aleppo_2017/processed/<policy>/ale_<id>_full.csv`. Only the bolus, wizard, CGM and basal tables feed the output.

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("aleppo_2017", use_cached=True)
print(f"Patients: {loader.num_patients}")
data = loader.processed_data  # dict[patient_id, DataFrame]
```

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | Synthetic timestamp on a regular 5-minute grid (see Notes) |
| patient_id | `ale_<PtID>` (e.g. `ale_140`) |
| msg_type | Source table of the first record in the bin: `cgm`, `bolus`, `basal` or `wizard` |
| bg_mM | CGM glucose (mmol/L), converted from mg/dL; CGM records only (calibrations excluded) |
| dose_units | Insulin (U): normal bolus plus basal delivery rolled over each basal duration |
| bolusType, extendedBolus | Raw pump bolus type and extended bolus units (extended units are not added to `dose_units`) |
| carbohydrate_g | Bolus-wizard carb input (g) |
| bgInput, cr, isf | Raw bolus-wizard BG input, carb ratio and insulin sensitivity |
| rate, basal_duration_mins | Basal rate (U/hr; 0 during pump suspends) and basal duration (min) |
| supr_basal_type, supr_rate | Raw suppressed-basal type and rate from the pump record |
| cob, carb_availability | Carbs on board and carb availability (derived) |
| iob, insulin_availability | Insulin on board and insulin availability (derived from `dose_units`) |
| hour_sin, hour_cos | Cyclic time-of-day features |

Records are binned to the grid: glucose is averaged, carbohydrates and insulin doses are summed, the basal columns keep the last record (the one in effect when the bin ends), and every other column keeps its first value. Passing `keep_columns` limits the output to those columns plus `patient_id` and `bg_mM`.

## Notes

- Raw tables store days from enrollment plus device time of day; the loader adds the day offset to a 2020-01-01 base date, so dates are not real calendar dates.
- Records before enrollment (the run-in period) are excluded.
- For each patient only the period where all of their record types overlap is kept, and days with more than 6 hours of consecutive missing glucose are dropped.
- Existing files in `interim/` and `processed/` are reused; delete them to rebuild from the raw tables.

## Citation

Aleppo et al. 2017. Aleppo G, Ruedy KJ, Riddlesworth TD, et al. REPLACE-BG: A Randomized Trial Comparing Continuous Glucose Monitoring With and Without Routine Blood Glucose Monitoring in Adults With Well-Controlled Type 1 Diabetes. Diabetes Care. 2017;40(4):538-545. doi:10.2337/dc16-2482. Dataset page: https://github.com/IrinaStatsLab/Awesome-CGM/wiki/Aleppo-(2017). Follow the attribution example in the dataset's ReadMe.
