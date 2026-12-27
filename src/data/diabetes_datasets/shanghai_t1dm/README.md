# ShanghaiT1DM Dataset

## Overview

Flash glucose monitoring from adults with type 1 diabetes at two hospitals in Shanghai (Shanghai East Hospital and Shanghai Fourth People's Hospital), with the meals, insulin and other drugs recorded during each stay. Zhao et al. 2023 published it with ShanghaiT2DM in one archive; this loader returns the type 1 cohort only. The type 2 cohort has its own loader, [`shanghai_t2dm`](../shanghai_t2dm/README.md).

- **Participants**: 12 (5 male, 7 female), aged 37–73. No one is excluded (see [Cohort and exclusions](#cohort-and-exclusions)). The paper says 10 of the 12 have latent autoimmune diabetes in adults, a subtype of type 1 diabetes; the files do not say which
- **Recording periods**: 16. A patient has one table per hospital visit: 10 patients have one period and 2 have three
- **Eligibility**: diabetes diagnosed by the 1999 WHO criteria, age over 18, and a CGM recording of at least 3 days. Excluded by the study: alcohol or drug abuse, or unable to comply
- **Duration**: 3.7 to 13.9 days per period (median 9.8). Tables are dated 2021-01-14 to 2021-10-06
- **CGM**: Abbott FreeStyle Libre H, every 15 minutes
- **Other modalities**: meal times, and pump boluses and short-acting insulin injections (`dose_units`). The source also has capillary glucose, blood ketones, weighed food, long-acting and premixed insulin, pump basal rates, intravenous insulin and tablets, which are [not loaded yet](#not-loaded-yet)
- **License**: None stated. The figshare record sets no licence (checked 2026-12-27). The paper is CC BY 4.0, which covers the article. Its abstract says the datasets were "made … publicly available for research purposes"; it gives no other terms for the data. The paper says the data are anonymous and that the study had ethics approval and informed consent.

## Download Instructions

figshare has no download that a script can rely on, so the loader does not fetch the archive.

1. Open https://figshare.com/articles/dataset/Diabetes_Datasets-ShanghaiT1DM_and_ShanghaiT2DM/20444397 and download `data.zip` (3.4 MB, version 3, SHA-256 `5ea3d97d189edc38de69a73ab5a7b653085c5cda4691b2eabe2a474295e0d05e`).
2. Unzip it into `cache/data/shanghai_t1dm/raw/`.
3. Run `get_loader("shanghai_t1dm", use_cached=False)`.

The archive unzips into one folder with a Chinese name, `2022.11子表补充中文饮食`. The zip stores that name in a legacy encoding, so most tools on Linux and macOS show it garbled, for example `2022.11╫╙▒φ▓╣│Σ╓╨╬─╥√╩│`. Leave it as it is. The loader does not use the name: it looks under `raw/` for the folder that holds both `Shanghai_T1DM/` and `Shanghai_T1DM_Summary.xlsx`.

```
cache/data/shanghai_t1dm/raw/
    2022.11子表补充中文饮食/           (or a garbled name)
        Shanghai_T1DM/                (read: 16 tables, 4 .xlsx and 12 .xls)
            1001_0_20210730.xlsx
            1002_0_20210504.xls
            1002_1_20210521.xls
            ...
        Shanghai_T1DM_Summary.xlsx    (read)
        Shanghai_T2DM/                (the other cohort; not read)
        Shanghai_T2DM_Summary.xlsx    (not read)
```

- Each of the two loaders reads its own `raw/` folder. To use both cohorts, unzip the archive in both places, or make `cache/data/shanghai_t2dm/raw` a symbolic link to `cache/data/shanghai_t1dm/raw`. Each loader reads only its own cohort from it.
- The folder also holds three `~$…` files that Excel left behind. The loader skips them.
- Most tables are `.xls`, which pandas reads with `xlrd`. `pip install -e .` installs it.
- If `raw/` is empty the loader stops with the download address. If the archive is not unzipped there, it stops and names the folder and file it looked for. It also stops if a table has no row in the summary sheet or the reverse, if a table lacks a column it reads, or if a cell it reads is not in a form it knows.

### Two uploads of the archive

The authors uploaded the data to figshare twice: `data.zip` above, and `diabetes_datasets.zip` ([21600933](https://doi.org/10.6084/m9.figshare.21600933.v5), version 5, 2023-10-30), which the paper's data citation ([collection 6310860](https://doi.org/10.6084/m9.figshare.c.6310860)) leads to. The loader reads both; the numbers in this README are for `data.zip`, and the counts hold for the later upload too.

In what this loader reads, one table differs: in `1001_0_20210730` the later upload has one pump bolus 45 minutes earlier and one 15 minutes earlier. Its `note.txt` does not mention this. The other difference is in the food text, which is not loaded.

## Data Files

| File | Rows | Used for |
|------|------|----------|
| `Shanghai_T1DM/<patient>_<period>_<date>.xls(x)` | 15,695 in 16 tables | Glucose, meal times, insulin |
| `Shanghai_T1DM_Summary.xlsx` | 16, one per table | Sex, age, BMI, diabetes duration, HbA1c |

Columns of a period table, and what happens to each:

| Source column | Filled cells | Loaded as |
|---|---|---|
| `Date` | 15,695 | `datetime` |
| `CGM (mg / dl)` | 15,695 | `bg_mM` |
| `Dietary intake` (English) and `饮食` (Chinese) | 542 | `msg_type` marks the row. The food text is not loaded |
| `CSII - bolus insulin (Novolin R, IU)` | 223 | `dose_units` |
| `Insulin dose - s.c.` | 371 | `dose_units` for short-acting insulin (270 cells). Long-acting and premixed insulin are not loaded |
| `CSII - basal insulin (Novolin R, IU / H)` | 395 | Not loaded |
| `Insulin dose - i.v.` | 19 | Not loaded |
| `CBG (mg / dl)` | 750 | Not loaded |
| `Blood Ketone (mmol / L)` | 40 | Not loaded |
| `Non-insulin hypoglycemic agents` | 144 | Not loaded |

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("shanghai_t1dm", use_cached=True)
data = loader.processed_data  # dict[patient_id, DataFrame]
```

## Output Columns

The columns are the same as in `shanghai_t2dm`.

| Column | Description |
|--------|-------------|
| datetime (index) | 15-minute grid, in the table's own calendar dates. One frame per patient, from the first reading of the first period to the last reading of the last |
| patient_id | The patient number in the file name: `1002_1_20210521` → `sho_1002`. It identifies the patient, not the period |
| bg_mM | Sensor glucose (mmol/L), `CGM / 18.01559` without rounding (see Notes) |
| dose_units | Insulin (U) given as a pump bolus or as a short-acting injection: Novolin R, Humulin R or Gansulin R. 0 on a row with none. It is not all the insulin the patient had (see [Not loaded yet](#not-loaded-yet)) |
| msg_type | `ANNOUNCE_MEAL` on a row with a dietary-intake entry, otherwise empty |
| iob, insulin_availability | Derived from `dose_units`, so they count that insulin only |
| cob, carb_availability | Always NaN: the source gives food by weight, not carbohydrate |
| hour_sin, hour_cos | Time of day |
| sex | `F` or `M` (source `Gender`: 1 is female, 2 is male) |
| diabetes_type | `t1d` for everyone: the summary sheet's `Type of Diabetes` is `T1DM` on every row |
| age_years | Age at the period (`Age (years)`) |
| bmi | `BMI (kg/m2)` at the period |
| diabetes_duration_years | `Duration of Diabetes (years)` at the period |
| hba1c_pct | HbA1c (%) from within 6 months of the period, converted back from the sheet's mmol/mol (see Notes). Missing for 1 period |
| device | `FreeStyle Libre H` |

`sex` and `diabetes_type` are on every row. The other five patient fields come from the period's own row of the summary sheet, so they sit on that period's rows and can change from one period to the next.

### Periods

A patient's periods are separate stretches of one frame, in time order. Rows between two periods keep the grid regular and hold only `patient_id`, the time features, `sex` and `diabetes_type`: glucose, insulin, `iob` and the period fields are missing there, because nothing was recorded. The two patients with three periods have breaks of 7 to 101 days, which adds 12,447 such rows to the 15,696 within periods.

Nothing in the frame names the period. Split by `patient_id` and all periods of a patient stay on the same side.

## Cohort and exclusions

The loader follows the paper and excludes no one. The paper gives enrolment criteria and no exclusions from the released data: every released table is in its counts (16 tables, 12 patients).

The paper's text says 8 patients have one period and 2 have three, which adds up to 10 patients and 14 tables. The files have 10 and 2, which gives the paper's totals of 12 patients and 16 tables.

Checks against the paper:

| | Paper | These files |
|---|---|---|
| Patients, tables | 12, 16 | 12, 16 |
| Age, years (mean ± SD) | 57.83 ± 11.12 | 57.83 ± 11.12 |
| Women | 7 | 7 |
| BMI, median | 20.95 | 20.95 |
| Diabetes duration, median years | 8.50 | 8.50 |
| HbA1c, median mmol/mol | 71 | 69.4 |
| Time in 70–180 mg/dL per table (mean ± SD) | 54.7 ± 14.5 % | 54.7 ± 15.0 % |
| Time above, time below | 37.8 ± 18.8 %, 7.5 ± 7.0 % | 37.8 ± 19.5 %, 7.5 ± 7.2 % |
| Total CGM measurements | 15,695 | 15,695 |

Patient figures use each patient's first period. The paper does not say which period it used, which may explain the HbA1c median (11 patients have a value). The SDs of time in, above and below range agree with the paper's when divided by n in place of n − 1.

## Not loaded yet

These need a column or attribute name that GlucoFoundry does not have yet (#304, #305), or cannot be placed in time.

| Source data | Amount | Why |
|---|---|---|
| Long-acting insulin injections (glargine, detemir, degludec) | 92 doses | `dose_units` feeds `iob`, which models a bolus. A basal injection needs its own column |
| Premixed insulin injections (Novolin 30R, Novolin 50R) | 11 doses | Part short-acting and part intermediate; the same reason |
| Pump basal rate | 395 entries in 11 periods | The table gives the rate at each change but not when the pump was stopped. In 8 of the 11 periods injections follow the last rate. Carrying a rate forward, as the pipeline does for `rate`, would add insulin that was not given |
| Intravenous insulin | 19 entries in 5 periods | Units in an infusion bag, with no duration |
| Capillary glucose (`CBG`) | 750 | New column name |
| Blood ketones | 40 | New column name |
| Tablets and other non-insulin agents | 144 entries | New column name |
| Food eaten, by weight, in English and Chinese | 542 entries | Free text. 135 read "data not available"; those rows are still marked as meals |
| Summary sheet: height, weight, smoking, alcohol, complications, comorbidities, drugs before admission, fasting and 2-hour glucose, C-peptide and insulin, glycated albumin, lipids, kidney function, hypoglycaemia | 16 rows | New attribute names |

Everyone in this cohort uses basal insulin, and none of it is in the frame. `dose_units` and `iob` are the bolus part of the treatment only. Every patient has at least one loaded dose.

## Notes

- **Units.** The header says mg/dL, and the values fit: they run from 39.6 to 475.2. Every one of them is a multiple of 1.8, so the source seems to have multiplied readings in mmol/L (to one decimal) by 18. The loader divides by 18.01559, as for every mg/dL source, so a reading the sensor showed as 7.7 mmol/L is stored as 7.693.
- **Sensor floor.** 156 readings in 6 patients are exactly 39.6 mg/dL (2.2 mmol/L), the lowest value the sensor reports. They are kept as stored; some may stand for a lower glucose. #282 is to settle one rule for readings at a sensor's limit.
- **Grid.** Readings are 15 minutes apart, starting at any minute. Each moves to the nearest quarter hour, at most 7 minutes. No two readings share a mark. One mark inside a period has no reading.
- **Dates.** One table starts the day before the date in its file name. The loader uses the `Date` column and does not read the name's date. The paper gives recruitment from September 2019 to March 2021 at one hospital and from June to November 2021 at the other; 4 of the 16 tables start in between, in April or May 2021. It does not say whether dates were shifted, and no file says which hospital a patient attended.
- **HbA1c.** The sheet gives mmol/mol. Every value equals `10.93 × p − 23.5` for a percentage `p` with one decimal, so the loader stores `(value + 23.5) / 10.93`, which is that percentage. A `/` in the sheet is a missing value.
- **Pump bolus column.** Two cells say the pump was suspended. They are read as no dose.
- **Injection text.** A cell reads like `Novolin R, 6 IU`, and 2 cells name two insulins. The loader accepts only the 15 spellings of insulin names found in the two cohorts and stops on anything else.

## Citation

Zhao Q, Zhu J, Shen X, Lin C, Zhang Y, Liang Y, Cao B, Li J, Liu X, Rao W, Wang C. *Chinese diabetes datasets for data-driven machine learning.* Sci Data 10, 35 (2023). https://doi.org/10.1038/s41597-023-01940-7

Data: Zhu J. *Diabetes Datasets-ShanghaiT1DM and ShanghaiT2DM.* figshare (2022), version 3. https://doi.org/10.6084/m9.figshare.20444397.v3
