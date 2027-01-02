# Lynch 2022 (IOBP2 RCT) Dataset

## Overview

Public dataset of the Insulin-Only Bionic Pancreas Pivotal Trial (IOBP2), which tested the insulin-only configuration of the iLet bionic pancreas in adults and children with type 1 diabetes. The loader reads CGM and insulin delivery from the iLet device log only.

- **Participants**: 440 adults and children (6 to 82 years old at enrollment) with type 1 diabetes; only participants with records in the iLet device table appear in the output
- **Duration**: 13 weeks
- **CGM**: Dexcom G6, read from the iLet log (`CGMVal`), 5-minute intervals
- **Insulin**: iLet bionic pancreas (automated, insulin-only); basal, bolus and meal-bolus deliveries
- **Carbs**: Meal announcements are categorical sizes, not grams
- **License**: No named license; use is governed by the Jaeb public-dataset terms of use accepted at download (study-specific attribution required, data provided without warranty). See https://public.jaeb.org/dataset/579.

## Download Instructions

1. Download from https://public.jaeb.org/dataset/579 (enter your name, email, institution and planned use, and accept the terms).
2. Create `cache/data/lynch_2022/raw/IOBP2 RCT Public Dataset/` and extract the archive into it, so that its `Data Tables/` folder sits directly inside that folder.

Expected structure:
```
cache/data/lynch_2022/raw/
    IOBP2 RCT Public Dataset/
        Data Tables/
            IOBP2DeviceiLet.txt
            IOBP2DiabScreening.txt
            IOBP2PtRoster.txt
            ...            (other pipe-separated tables, not read)
```

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("lynch_2022", use_cached=True)
print(f"Patients: {loader.num_patients}")
data = loader.processed_data  # dict[patient_id, DataFrame]
```

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | Device timestamp (`DeviceDtTm`), regular 5-minute grid |
| patient_id | `lyn_<PtID>` (e.g. `lyn_270`) |
| bg_mM | CGM glucose (mmol/L), `CGMVal / 18.01559` without rounding; sensor-low values (<= 39 mg/dL) set to 40 and sensor-high values (>= 401 mg/dL) set to 400 before conversion; two readings in one 5-minute step are averaged |
| dose_units | Insulin delivered (U): `BasalDelivPrev + BolusDelivPrev + MealBolusDelivPrev`, summed per 5-minute bin, including log rows without a CGM value |
| carbohydrate_g | Always 0 (no gram carb data) |
| meal_size_text | iLet meal announcement size (`MealSize`) as text, empty when none |
| msg_type | Always `bg` |
| hr_bpm, step_count, calories, activity | Placeholders with no data (NaN or 0) |
| age_years | Age at enrollment in whole years, from `IOBP2PtRoster.txt` (`AgeAsofEnrollDt`); the same value on every row with a glucose reading (see Notes) |
| age_at_diagnosis, sex | From `IOBP2DiabScreening.txt` (`DiagAge`, `Sex`) |
| type | Always 1 (type 1 diabetes); exposed as `diabetes_type` = `t1d` in `loader.patient_demographics` |
| insulinModality | Always 1 (automated insulin delivery) |
| device | Always `iLet CGM` |
| dataset | Always `lynch2022` |
| cob, carb_availability | Carbs on board and carb availability; 0 because `carbohydrate_g` is 0 |
| iob, insulin_availability | Insulin on board and insulin availability (derived from `dose_units`) |
| hour_sin, hour_cos | Cyclic time-of-day features |

Passing `keep_columns` limits the output to those columns plus `patient_id` and `bg_mM`.

## Notes

- `DeviceDtTm` is written like `8/14/2020 12:01:23 AM`. In the public dataset, 147 midnight values are written as the date alone (`5/20/2020`): 1 row for PtID 112, 76 for 222 and 70 for 463. The loader parses both forms and raises on any other. An explicit format keeps parsing fast: without one, pandas parses each of the 8.6M values separately, which took about 13 minutes.
- `age_years` is the age at enrollment (`EnrollDt`), not at each reading. The first iLet reading is a median of 270 days after `EnrollDt` (from 134 days before to 446 days after), so a participant can be a year older during the recording. The roster has no birth date to correct this. The 343 participants in the output are 6 to 82 years old (median 30).
- Insulin is kept on the same timestamp as the CGM reading. BabelBetes shifts it back 5 minutes because `*DelivPrev` fields record the previous step; the loader skips that shift.
- The iLet log reports the insulin delivered in each 5-minute step, and it has gaps. To [compare the loader with BabelBetes](../../../../docs/user-guide/datasets/babelbetes-comparison.md), pass `--max-basal-hold-minutes 5`.
- `babelbetes_adapter.py` provides `IOBP2Adapter`, a standalone reimplementation of the BabelBetes IOBP2 extraction for cross-checking. The loader does not use it.
- Cleaning also writes `cache/data/lynch_2022/cleaning_step/train_after_cleaning.csv`.

## Citation

Lynch et al. 2022. Lynch J, Kanapka LG, Russell SJ, et al.; Bionic Pancreas Research Group. The Insulin-Only Bionic Pancreas Pivotal Trial Extension Study: A Multi-Center Single-Arm Evaluation of the Insulin-Only Configuration of the Bionic Pancreas in Adults and Youth with Type 1 Diabetes. Diabetes Technol Ther. 2022;24(10):726-736. doi:10.1089/dia.2022.0341. Dataset page: https://github.com/IrinaStatsLab/Awesome-CGM/wiki/Lynch-(2022). Follow the attribution example in the dataset's ReadMe.
