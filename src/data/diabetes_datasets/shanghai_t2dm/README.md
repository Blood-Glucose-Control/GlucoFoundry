# ShanghaiT2DM Dataset

## Overview

Flash glucose monitoring from adults with type 2 diabetes at two hospitals in Shanghai (Shanghai East Hospital and Shanghai Fourth People's Hospital), with the meals, insulin and other drugs recorded during each stay. Zhao et al. 2023 published it with ShanghaiT1DM in one archive; this loader returns the type 2 cohort only. The type 1 cohort has its own loader, [`shanghai_t1dm`](../shanghai_t1dm/README.md).

- **Participants**: 100 (56 male, 44 female), aged 22–97. No one is excluded (see [Cohort and exclusions](#cohort-and-exclusions))
- **Recording periods**: 109. A patient has one table per hospital visit: 92 patients have one period, 7 have two and 1 has three
- **Eligibility**: diabetes diagnosed by the 1999 WHO criteria, age over 18, and a CGM recording of at least 3 days. Excluded by the study: alcohol or drug abuse, or unable to comply
- **Duration**: 2.6 to 13.9 days per period (median 12.7). Tables are dated 2020-09-07 to 2022-01-29
- **CGM**: Abbott FreeStyle Libre H, every 15 minutes
- **Other modalities**: meal times, and pump boluses and short- or rapid-acting insulin injections (`dose_units`). The source also has capillary glucose, blood ketones, weighed food, long-acting and premixed insulin, pump basal rates, intravenous insulin and tablets, which are [not loaded yet](#not-loaded-yet)
- **License**: None stated. The figshare record sets no licence (checked 2026-12-27). The paper is CC BY 4.0, which covers the article. Its abstract says the datasets were "made … publicly available for research purposes"; it gives no other terms for the data. The paper says the data are anonymous and that the study had ethics approval and informed consent.

## Download Instructions

figshare has no download that a script can rely on, so the loader does not fetch the archive.

1. Open https://figshare.com/articles/dataset/Diabetes_Datasets-ShanghaiT1DM_and_ShanghaiT2DM/20444397 and download `data.zip` (3.4 MB, version 3, SHA-256 `5ea3d97d189edc38de69a73ab5a7b653085c5cda4691b2eabe2a474295e0d05e`).
2. Unzip it into `cache/data/shanghai_t2dm/raw/`.
3. Run `get_loader("shanghai_t2dm", use_cached=False)`.

The archive unzips into one folder with a Chinese name, `2022.11子表补充中文饮食`. The zip stores that name in a legacy encoding, so most tools on Linux and macOS show it garbled, for example `2022.11╫╙▒φ▓╣│Σ╓╨╬─╥√╩│`. Leave it as it is. The loader does not use the name: it looks under `raw/` for the folder that holds both `Shanghai_T2DM/` and `Shanghai_T2DM_Summary.xlsx`.

```
cache/data/shanghai_t2dm/raw/
    2022.11子表补充中文饮食/           (or a garbled name)
        Shanghai_T2DM/                (read: 109 tables, 20 .xlsx and 89 .xls)
            2000_0_20201230.xlsx
            2001_0_20201102.xlsx
            2001_1_20201117.xlsx
            ...
        Shanghai_T2DM_Summary.xlsx    (read)
        Shanghai_T1DM/                (the other cohort; not read)
        Shanghai_T1DM_Summary.xlsx    (not read)
```

- Each of the two loaders reads its own `raw/` folder. To use both cohorts, unzip the archive in both places, or make `cache/data/shanghai_t1dm/raw` a symbolic link to `cache/data/shanghai_t2dm/raw`. Each loader reads only its own cohort from it.
- Most tables are `.xls`, which pandas reads with `xlrd`. `pip install -e .` installs it.
- If `raw/` is empty the loader stops with the download address. If the archive is not unzipped there, it stops and names the folder and file it looked for. It also stops if a table has no row in the summary sheet or the reverse, if a table lacks a column it reads, or if a cell it reads is not in a form it knows. Any of these means the archive is not one of the two below.

### Two uploads of the archive

The authors uploaded the data to figshare twice. The loader reads both; the numbers in this README are for the first.

| | `data.zip` | `diabetes_datasets.zip` |
|---|---|---|
| figshare record | [20444397](https://doi.org/10.6084/m9.figshare.20444397.v3), version 3, 2022-11-20 | [21600933](https://doi.org/10.6084/m9.figshare.21600933.v5), version 5, 2023-10-30 |
| Cited by | issue #213 | the paper's data citation ([collection 6310860](https://doi.org/10.6084/m9.figshare.c.6310860)) |
| Top folder | Chinese name | none. Also holds `note.txt`, the paper's notebook and macOS `__MACOSX/` copies |
| Type 2 table rows | 112,379 | 112,475, the "total CGM measurements" in the paper's Table 3 |
| Type 2 readings | 112,287 | 112,462 |

In what this loader reads, two tables differ. `note.txt` in the later upload says so:

- `2003_0_20210615` has 84 more rows at the end.
- `2029_0_20210526` has 104 more rows at the end, 13 of them without a reading because the sensor was replaced. In `data.zip` this table ends with 92 rows that have no date; the loader drops them (one holds a pump basal rate, the rest are empty).

The other differences are edits to the food text, which is not loaded.

## Data Files

| File | Rows | Used for |
|------|------|----------|
| `Shanghai_T2DM/<patient>_<period>_<date>.xls(x)` | 112,379 in 109 tables | Glucose, meal times, insulin |
| `Shanghai_T2DM_Summary.xlsx` | 109, one per table | Sex, age, BMI, diabetes duration, HbA1c |

Columns of a period table, and what happens to each:

| Source column | Filled cells | Loaded as |
|---|---|---|
| `Date` | 112,287 | `datetime` |
| `CGM (mg / dl)` | 112,287 | `bg_mM` |
| `Dietary intake` (English) and `饮食` (Chinese) | 3,802 | `msg_type` marks the row. The food text is not loaded |
| `CSII - bolus insulin (Novolin R, IU)` | 551 | `dose_units` |
| `Insulin dose - s.c.` | 827 | `dose_units` for short- and rapid-acting insulin (175 cells). Long-acting and premixed insulin are not loaded |
| `CSII - basal insulin (Novolin R, IU / H)` | 1,084 | Not loaded |
| `Insulin dose - i.v.` | 10 | Not loaded |
| `CBG (mg / dl)` | 3,262 | Not loaded |
| `Blood Ketone (mmol / L)` | 18 | Not loaded |
| `Non-insulin hypoglycemic agents` | 2,166 | Not loaded |

A few tables spell a header differently: two have `CGM` with no unit, three name the Chinese food column `进食量`, and some pump headers lack the unit or are in Chinese. The loader matches on the start of the header.

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("shanghai_t2dm", use_cached=True)
data = loader.processed_data  # dict[patient_id, DataFrame]
```

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | 15-minute grid, in the table's own calendar dates. One frame per patient, from the first reading of the first period to the last reading of the last |
| patient_id | The patient number in the file name: `2014_1_20210317` → `sht_2014`. It identifies the patient, not the period |
| bg_mM | Sensor glucose (mmol/L), `CGM / 18.01559` without rounding (see Notes) |
| dose_units | Insulin (U) given as a pump bolus or as a short- or rapid-acting injection: Novolin R, Humulin R, Gansulin R, insulin aspart or insulin glulisine. 0 on a row with none. It is not all the insulin the patient had (see [Not loaded yet](#not-loaded-yet)) |
| msg_type | `ANNOUNCE_MEAL` on a row with a dietary-intake entry, otherwise empty |
| iob, insulin_availability | Derived from `dose_units`, so they count that insulin only |
| cob, carb_availability | Always NaN: the source gives food by weight, not carbohydrate |
| hour_sin, hour_cos | Time of day |
| sex | `F` or `M` (source `Gender`: 1 is female, 2 is male) |
| diabetes_type | `t2d` for everyone: the summary sheet's `Type of Diabetes` is `T2DM` on every row |
| age_years | Age at the period (`Age (years)`) |
| bmi | `BMI (kg/m2)` at the period |
| diabetes_duration_years | `Duration of diabetes (years)` at the period |
| hba1c_pct | HbA1c (%) from within 6 months of the period, converted back from the sheet's mmol/mol (see Notes). Missing for 8 periods |
| device | `FreeStyle Libre H` |

`sex` and `diabetes_type` are on every row. The other five patient fields come from the period's own row of the summary sheet, so they sit on that period's rows and can change from one period to the next.

### Periods

A patient's periods are separate stretches of one frame, in time order. Rows between two periods keep the grid regular and hold only `patient_id`, the time features, `sex` and `diabetes_type`: glucose, insulin, `iob` and the period fields are missing there, because nothing was recorded. Nine pairs of periods are 2 hours to 154 days apart, which adds 28,827 such rows.

Nothing in the frame names the period. Split by `patient_id` and both periods of a patient stay on the same side.

The period number in a file name is not the time order: for patients 2017 and 2055, period 1 was recorded before period 0. The loader orders periods by their first reading.

## Cohort and exclusions

The loader follows the paper and excludes no one. The paper gives enrolment criteria and no exclusions from the released data: every released table is in its counts (109 tables, 100 patients).

- Three periods are shorter than the 3 days the criteria ask for (2.56, 2.92 and 2.99 days). They are loaded: the paper counts them, and its Table 3 gives the range as 3–14 days.
- The paper's text says 94 patients have one period, 6 have two and 1 has three, which adds up to 101 patients. The files have 92, 7 and 1, which gives the paper's totals of 100 patients and 109 tables.

Checks against the paper, on `data.zip`:

| | Paper | These files |
|---|---|---|
| Patients, tables | 100, 109 | 100, 109 |
| Age, years (mean ± SD) | 60.17 ± 13.71 | 60.17 ± 13.71 |
| Women | 44 | 44 |
| BMI, median | 23.69 | 23.68 |
| Diabetes duration, median years | 7.00 | 7.00 |
| HbA1c, median mmol/mol | 69 | 69.4 |
| Time in 70–180 mg/dL per table (mean ± SD) | 77.7 ± 18.1 % | 77.7 ± 18.2 % |
| Time above, time below | 20.0 ± 18.4 %, 2.4 ± 7.2 % | 20.0 ± 18.5 %, 2.4 ± 7.2 % |
| Total CGM measurements | 112,475 | 112,287 (see [Two uploads](#two-uploads-of-the-archive)) |

Patient figures use each patient's first period.

## Not loaded yet

These need a column or attribute name that GlucoFoundry does not have yet (#304, #305), or cannot be placed in time.

| Source data | Amount | Why |
|---|---|---|
| Long-acting insulin injections (glargine, detemir, degludec) | 242 doses | `dose_units` feeds `iob`, which models a bolus. A basal injection needs its own column |
| Premixed insulin injections (insulin aspart 70/30, Humulin 70/30, Novolin 30R, Gansulin 40R, SciLin M30) | 424 doses | Part short-acting and part intermediate; the same reason |
| Pump basal rate | 1,084 entries in 34 periods | The table gives the rate at each change but not when the pump was stopped. In 22 of the 34 periods injections follow the last rate. Carrying a rate forward, as the pipeline does for `rate`, would add insulin that was not given |
| Intravenous insulin | 10 entries in 6 periods | Units in an infusion bag, with no duration |
| Capillary glucose (`CBG`) | 3,262 | New column name |
| Blood ketones | 18 | New column name |
| Tablets and other non-insulin agents | 2,166 entries | New column name |
| Food eaten, by weight, in English and Chinese | 3,802 entries | Free text. 742 read "data not available"; those rows are still marked as meals |
| Summary sheet: height, weight, smoking, alcohol, complications, comorbidities, drugs before admission, fasting and 2-hour glucose, C-peptide and insulin, glycated albumin, lipids, kidney function, hypoglycaemia | 109 rows | New attribute names |

So `dose_units` is 0 throughout for a patient whose only insulin was premixed or long-acting, and 44 periods have no insulin entry of any kind. 36 of the 100 patients have at least one loaded dose.

## Notes

- **Units.** The header says mg/dL, and the values fit: they run from 39.6 to 468.0. Every one of them is a multiple of 1.8, so the source seems to have multiplied readings in mmol/L (to one decimal) by 18. The loader divides by 18.01559, as for every mg/dL source, so a reading the sensor showed as 7.7 mmol/L is stored as 7.693. Two tables give no unit in the header; the loader accepts them and rejects a table whose values all lie below 30.
- **Sensor floor.** 329 readings in 13 patients are exactly 39.6 mg/dL (2.2 mmol/L), the lowest value the sensor reports. They are kept as stored; some may stand for a lower glucose. #282 is to settle one rule for readings at a sensor's limit.
- **Grid.** Readings are 15 minutes apart, starting at any minute. Each moves to the nearest quarter hour, at most 7 minutes. No two readings share a mark. 14 marks inside periods have no reading.
- **Dates.** The date in a file name is not always the table's first day: three tables start on another day, one of them a year earlier. The loader uses the `Date` column and does not read the name's date. The paper gives recruitment from September 2019 to March 2021 at one hospital and from June to November 2021 at the other; 32 of the 109 tables start outside those months. It does not say whether dates were shifted, and no file says which hospital a patient attended.
- **HbA1c.** The sheet gives mmol/mol. Every value equals `10.93 × p − 23.5` for a percentage `p` with one decimal, so the loader stores `(value + 23.5) / 10.93`, which is that percentage. A `/` in the sheet is a missing value.
- **Pump bolus column.** One cell holds the name of a tablet in place of a number. It is read as no dose. Cells that say the pump was suspended are read the same way.
- **Injection text.** A cell reads like `Novolin R, 6 IU`, and 14 cells name two insulins. The loader accepts only the 15 spellings of insulin names found in the two cohorts and stops on anything else.
- **Meals.** `msg_type` marks 3,802 rows; every patient has some.

## Citation

Zhao Q, Zhu J, Shen X, Lin C, Zhang Y, Liang Y, Cao B, Li J, Liu X, Rao W, Wang C. *Chinese diabetes datasets for data-driven machine learning.* Sci Data 10, 35 (2023). https://doi.org/10.1038/s41597-023-01940-7

Data: Zhu J. *Diabetes Datasets-ShanghaiT1DM and ShanghaiT2DM.* figshare (2022), version 3. https://doi.org/10.6084/m9.figshare.20444397.v3
