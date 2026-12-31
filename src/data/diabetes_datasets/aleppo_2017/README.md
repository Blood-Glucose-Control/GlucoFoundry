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

The loader imports every `*.txt` table in `Data Tables/` into `cache/data/aleppo_2017/aleppo.db` (SQLite), writes one CSV per patient to `cache/data/aleppo_2017/interim/`, then processes those into a snapshot under `cache/data/aleppo_2017/processed/<policy>/snapshots/` (see `docs/cache-system.md`). Only the bolus, wizard, CGM and basal tables feed the output, with the upload table read for each bolus's data source.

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
| dose_units | Insulin (U): the immediate part of each bolus, the extended part spread over its delivery time (see Notes), and basal delivery rolled over each basal duration |
| bolusType, extendedBolus | Raw pump bolus type, and the recorded extended bolus units at the bolus start. These units are already in `dose_units`: do not add the two columns |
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
- BabelBetes counts the same day offsets from 2015-01-01. To [compare the two](../../../../docs/user-guide/datasets/babelbetes-comparison.md), pass `--ours-base-date 2020-01-01 --reference-base-date 2015-01-01`.
- Records before enrollment (the run-in period) are excluded.
- For each patient only the period where all of their record types overlap is kept.
- Every 5-minute step in that period has a row. A step without a CGM reading has blank `bg_mM`, however long the gap, and keeps the boluses and carbohydrates recorded in it. Training fills short gaps and splits at longer ones (`src/data/preprocessing/gap_handling.py`).
- Existing files in `interim/` and `processed/` are reused; delete them to rebuild from the raw tables. Interim files written before the loader selected bolus durations have no `bolusDurationMins` column and are rejected with an error that says to delete `interim/`.

### Extended boluses

A pump can deliver part of a bolus slowly: the extended part of a `dual/square` or `Combination` bolus, and all of a `square` bolus. After enrollment the raw `HDeviceBolus` table holds 1,075,785 U of immediate (`Normal`) and 50,111 U of extended (`Extended`) insulin; 16,374 boluses from 144 patients have an extended part, and 3,774 of them have no immediate part at all.

- The recorded (delivered) `Extended` amount is used, not `ExpectedExtended`: a cancelled bolus records what was actually delivered.
- `HDeviceBolus.Duration` is the time the delivery took. The dataset's `ReadMe.rtf` gives its unit by upload source (`HDeviceUploads.DataSource`): milliseconds for Tidepool uploads (`dual/square` and `square`) and minutes for Diasend uploads (`Combination`). The loader converts both to minutes. Every extended bolus in the release has a duration, from 6 seconds to 480 minutes (mean 66 minutes). An extended bolus with no duration, or from a source whose unit is not stated, stops processing with an error.
- The amount is split into equal shares over the whole 5-minute steps the duration covers (`floor(duration / 5)`, the count basal rollover uses, and at least one). The first share is added at the bolus time, with any immediate part, and each later share one grid step after the last, counted from the step the bolus itself falls in. A duration shorter than 10 minutes therefore delivers in the bolus's own step. Example: patient 229, 2020-01-13 18:20:27, a `dual/square` bolus of 2.50 U immediately and 0.70 U over 60 minutes gives 2.50 + 0.058 U at 18:20 and 0.058 U in each of the next eleven steps.
- Shares that fall after the step of the patient's last kept record are left out, as a basal rate stops at the end of the data. An extended bolus that starts before the kept period is left out with the other records before it.
- `extendedBolus` still holds the whole recorded amount at the bolus start.
- **`Combination` boluses are almost all treated as immediate.** Of the 1,060 `Combination` boluses after enrollment (Diasend uploads, 10 patients), only 4 record an `Extended` amount (8.96 U), and those are spread. The other 1,056 (8 patients, 3,913 U) have a `Duration` of 6 to 360 minutes but no `Extended` amount: the whole dose is in `Normal`. The dataset does not say whether `Normal` there includes a part delivered over the duration, so the loader does not split it, and the whole amount enters `dose_units` at the bolus time, as before.
- **Re-uploaded copies are counted twice.** `HDeviceBolus` holds 3,376 records after enrollment that are exact copies of another record (same patient, time, type, amounts and duration, under a different upload), carrying 7,460 U of immediate and 346 U of extended insulin (the extended copies are in 4 patients). The loader does not remove them, so the totals above and `dose_units` include them. This predates the extended-bolus handling; see #282.

## Citation

Aleppo et al. 2017. Aleppo G, Ruedy KJ, Riddlesworth TD, et al. REPLACE-BG: A Randomized Trial Comparing Continuous Glucose Monitoring With and Without Routine Blood Glucose Monitoring in Adults With Well-Controlled Type 1 Diabetes. Diabetes Care. 2017;40(4):538-545. doi:10.2337/dc16-2482. Dataset page: https://github.com/IrinaStatsLab/Awesome-CGM/wiki/Aleppo-(2017). Follow the attribution example in the dataset's ReadMe.
