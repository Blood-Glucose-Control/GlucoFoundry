# DuBose 2022 Dataset (CGMND young children)

## Overview

Blinded CGM from healthy children aged 1 to 6 without diabetes, collected at the Barbara Davis Center (University of Colorado) to give reference glucose ranges for young children. Jaeb lists it as "A Study to Assess Continuous Glucose Sensor Profiles in Healthy Non-Diabetic Participants Aged <7 Years". It is the companion of the Shah 2019 dataset (`shah_2019`, ages 7 to 80), and the two loaders share code (`../cgmnd.py`).

- **Participants**: 39 loaded, aged 1–6 (20 female, 19 male): the 39 the paper analysed. The source holds sensor data for 45; 6 are excluded (see [Excluded participants and readings](#excluded-participants-and-readings))
- **Eligibility**: age 1 to under 7, point-of-care HbA1c below 5.7%, BMI between the 10th and 90th percentile for age and sex, no chronic illness or medication affecting glucose. 36 of the 39 have a parent or sibling with type 1 diabetes
- **Duration**: up to 10 days per wear. Loaded participants have 3.3 to 17.7 days of glucose (median 7.8). Six have two wears, 3.6 to 6.9 months apart
- **CGM**: Dexcom G6 Pro in blinded mode, every 5 minutes, no calibration
- **Other modalities**: none loaded. The source also has a daily log of wake time, bedtime and naps kept by the caregiver (see [Not loaded yet](#not-loaded-yet))
- **License**: No named license; use is governed by the Jaeb public-dataset terms of use accepted at download (study-specific attribution required, data provided without warranty). See https://public.jaeb.org/dataset/593.

The terms bind the person who downloads the data and anyone who uses that copy. The release's `ReadMe.rtf` requires this attribution in any publication, presentation or communication:

> The source of the data is: A study to assess continuous glucose sensor profiles in healthy non-diabetic participants aged <7 years, but the analyses, content and conclusions presented herein are solely the responsibility of the authors and have not been reviewed or approved by the Jaeb Center for Health Research.

## Download Instructions

The Jaeb Center releases the files only through a form, so the loader can't download them.

1. Open https://public.jaeb.org/dataset/593, enter your name, email, institution and planned use, accept the terms and download `CGMNDYoungChildren.zip`.
2. Unzip it into `cache/data/dubose_2022/raw/`. The archive has no top-level folder, so its two folders and three documents sit directly under `raw/`:

```
cache/data/dubose_2022/raw/
    Data Tables/
        CGMNDDeviceCGM.txt       (read)
        CGMNDScreening.txt       (read)
        CGMNDTestResults.txt     (read)
        CGMNDSleepWakeLog.txt
        CGMNDAdverseEvent.txt
    Case Report Forms/           (four .docx forms)
    DataGlossary.rtf             (column glossary, one table per file)
    ReadMe.rtf                   (attribution, contents, how dates were de-identified)
    Nondiabetic Sensor Young Children Protocol V1.1 19Jan2021.pdf
```

3. Run `get_loader("dubose_2022", use_cached=False)`.

If one of the three files marked "read" is missing, the loader stops with these instructions. It also stops if a file lacks a column it reads, if the sensor file has a row that is not a usable `CGM` reading in mg/dL, if readings start before the participant's first visit, or if a participant with readings lacks an HbA1c value or an islet autoantibody status. Any of these means Jaeb has replaced the release; this loader was written for the one downloaded in December 2026 (data tables dated 2023-02-24; SHA-256 of the zip `1d74b1835f793cfc9484c64955b91cd2108cc0bc3c548d14a6924616f483eb42`).

## Data Files

The tables are pipe-delimited text with Windows line ends. A missing value is `.`, `NA` or empty.

| File | Rows | Used for |
|------|------|----------|
| CGMNDDeviceCGM.txt | 117,130 sensor readings from 45 participants, in 57 uploads: one for each of 56 wears, and a second one for the only wear of participant 26 | Glucose |
| CGMNDScreening.txt | 65: a first visit for each of 54 screened children (45 enrolled, 9 screen failures) and a second visit for 11 | Age, sex, race, ethnicity, BMI; the sensor lot placed at each visit |
| CGMNDTestResults.txt | 45, one per enrolled participant | Laboratory HbA1c; islet autoantibody status |
| CGMNDSleepWakeLog.txt | 430 log days from 40 participants | Not read |
| CGMNDAdverseEvent.txt | 7 | Not read |

Columns of the sensor file: `DeidentID`, `RecID`, `ParentRDeviceUploadsID` (the upload a reading came from), `DeviceDtTm` (`3/9/2000 1:07:42 PM`), `RecordType` (always `CGM`), `Value`, `Units` (always `mg/dL`), `SortOrd`, `Unusable` (always `False`) and `UnusableReason` (always empty; the data rows leave the field off).

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("dubose_2022", use_cached=True)
data = loader.processed_data  # dict[patient_id, DataFrame]
```

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | 5-minute grid. Dates are the source's, which are shifted (see Notes) |
| patient_id | Source `DeidentID`: 25 → `dub_25` |
| bg_mM | Sensor glucose (mmol/L), `Value / 18.01559` without rounding. The out-of-range code is missing (see Notes) |
| age_years | Age at the first visit, whole years (`Age`) |
| sex | Source `Gender`: `Female` or `Male`. The demographics tables give `F` or `M` |
| bmi | Source `BMI` at the first visit (kg/m², one decimal). Missing for `dub_41`, aged 1, for whom the source gives none |
| hba1c_pct | Laboratory HbA1c (%) at the first visit (`Hba1cValue`). The point-of-care value used for eligibility is not loaded |
| ethnicity | Source `Race` and `Ethnicity` joined, for example `White, Not Hispanic or Latino`. Labels are kept as written: one is `White, Unkown/Not reported` |
| diabetes_type | `normoglycemic` for everyone (see below) |
| device | `Dexcom G6 Pro` |
| cob, carb_availability, iob, insulin_availability | Always NaN (no meals or insulin) |
| hour_sin, hour_cos | Time of day |

`diabetes_type` follows the study's own rule: children were enrolled with a point-of-care HbA1c below 5.7%, and the study counted them as healthy only if the laboratory HbA1c was also below 5.7% and no islet autoantibody was positive. Every loaded participant meets all three.

Age, sex, BMI and HbA1c were recorded at the first visit only. For the second wear, 3.8 to 7.6 months later, the rows carry the first-visit values.

## Excluded participants and readings

The loader follows the paper's exclusions. The paper screened 54 children; 9 failed the BMI criterion, which leaves the 45 in the sensor file. It then says: "A further 6 individuals were excluded from the analysis for having a laboratory HbA1c greater than or equal to 5.7%, positive diabetes autoantibodies, or for having an insufficient number of usable CGM hours. Therefore, the analysis cohort included 39 participants." The paper does not name the 6, but the files give what its rules need, so `select_cohort` in `data_cleaner.py` applies the rules; it holds no list of participants.

**Excluded readings.** The paper says: "one CGM lot number was identified as having substantially higher mean glucose than the others. Therefore, all sensor readings associated with this lot number were excluded from the analysis. In addition, one sensor wear period during which the mean glucose was 151 mg/dL (8.4 mmol/L) was excluded." It names neither. The public file still has these readings, and its `Unusable` flag is `False` on every row. They were identified from the files:

| What | Identified by | Readings |
|------|---------------|----------|
| Lot `5277574` (`EXCLUDED_CGM_LOT`) | `CGMLotNumber` in the screening file. The 8 wears with this lot have a mean of 113.5 mg/dL (mean of the wear means); the 19 uploads of lot `5277031` have 105.2 and the 30 of lot `5277032` have 105.7 | 14,496, from the first wear of participants 1, 8, 18, 27, 31, 32, 42 and 43 |
| Upload `143` (`EXCLUDED_UPLOADS`) | The first wear of participant 23 has a mean of 151.2 mg/dL. The highest of the wears that are kept is 118.7 | 1,976 |

The lot number is recorded per visit. An upload belongs to the latest visit on or before its first reading.

**Excluded participants (6).**

| Paper's rule | Participants |
|--------------|--------------|
| "participants with less than 72 total hours of CGM data (or < 24 hours overnight)", after the readings above are taken out. Night is 10 pm to 5:59 am | 8 and 32: all of their readings are from the excluded lot |
| "Only participants with no islet autoantibodies and a laboratory HbA1c level less than 5.7% … were included" | 13 (HbA1c 5.7%); 18, 42 and 52 (a `Positive` status for at least one of IAA, IA-2, GAD65 and ZnT8). 18 and 42 also have no usable readings |

Participants 1, 23, 27, 31 and 43 lose their first wear and are loaded with their second wear only.

**Check.** The result matches the paper wherever it can be compared. From the usable readings of the 39, with a reading counted as 5 minutes:

| | Loader | Paper |
|---|---|---|
| Participants | 39 | 39 |
| Participants with two usable wears | 6 | 6 |
| Hours of CGM data, mean ± SD (range) | 205.6 ± 68.6 (79.5–425.1) | 205.6 ± 68.6 (79.5–425.1) |
| Night hours | 69.4 ± 23.1 (24.0–144.0) | 69.4 ± 23.1 (24.0–144.0) |
| Mean glucose, mean ± SD of participants | 103 ± 8 mg/dL | 103 ± 8 mg/dL |
| Time below 70 mg/dL, median (quartiles) | 0.44% (0.13–1.02) | 0.44% (0.13–1.02) |
| Time above 140 mg/dL, median (quartiles) | 3.35% (2.20–6.15) | 3.35% (2.20–6.15) |
| Age, mean ± SD; aged 1–3 and 4–6 | 4.4 ± 1.4; 10 and 29 | 4.4 ± 1.4; 10 and 29 |
| Sex | 20 female, 19 male | 20 female, 19 male |
| Race and ethnicity | 33 White not Hispanic, 1 White with ethnicity not reported, 2 Black, 2 Hispanic, 1 more than one race | 34 White not Hispanic, 2 Black, 2 Hispanic, 1 more than one race |
| Laboratory HbA1c, mean ± SD (range) | 5.0 ± 0.2 (4.6–5.4) | 5.0 ± 0.2 (4.6–5.4) |

The quartiles use the default percentile definition of SAS, the program the paper used; pandas' default gives slightly different ones. The paper's glucose figures count the out-of-range code 39 as a reading of 39 mg/dL, and so does this table; the loader makes it missing (see Notes).

## Not loaded yet

The source has more than glucose. These need column or attribute names that the project has not settled (#305 decides them for the Shah loader, which has the same kinds of data), so they are not loaded yet. Counts are for the 39 loaded participants.

| Data | Source | Amount |
|------|--------|--------|
| Wake time, bedtime and naps | `CGMNDSleepWakeLog.txt`: `Wake_Time`, `Sleep_Time`, `Nap_SleepTime`, `Nap_WakeTime`, each also in 24-hour form (`*_Tm`) | 410 log days from 38 participants (`dub_41` has none): 362 wake times, 368 bedtimes, 65 naps in 15 participants |
| Islet autoantibodies | `CGMNDTestResults.txt`: value and `Positive` or `Negative` status for IAA, IA-2, GAD65 and ZnT8 | All 39, all negative |
| Family history of type 1 diabetes | `CGMNDScreening.txt`: `T1DBioFam`, and which relative | Yes for 36: a parent for 15, a sibling for 22 |
| BMI percentile | `BMIPercentile` | 38 of 39 |
| Weight and height | `Weight_kg`, `Height_cm` | All 39 at the first visit, and 11 at the second |
| Point-of-care HbA1c | `Hba1c_POC` | All 39 at the first visit, and 11 at the second |
| Sensor site and lot | `Sensor_Location` (free text, 10 spellings), `CGMLotNumber` | Every wear |
| Pre-existing conditions and medications | `PreExistCond1`–`3`, `Med1`–`3` (free text) | 4 conditions in 4 participants; 11 medications in 7 |
| Adverse events | `CGMNDAdverseEvent.txt` | 5 (pain or bleeding at insertion) |

About the log, for whoever loads it:

- Days are dated with the same shifted dates as the sensor, and `Study_Day` restarts at 1 for a second wear.
- 44 of the 410 log days belong to the excluded first wears of participants 1, 23, 27, 31 and 43, so no loaded glucose goes with them.
- 326 of the 368 bedtimes are before 10 pm, and 4 are between midnight and 6 am, written on the row of the day that was ending. One wake time is after noon.
- The log and the sensor do not always cover the same days. 9 more log days have no sensor reading (participants 14, 25 and 49), and 15 sensor days have no log row (participants 14, 21, 26, 27, 43 and 54; participant 21 has no log for the second wear).
- The log is handwritten wall-clock time and the release has nothing to check it against the sensor's clock.

## Notes

- **Dates are shifted.** The release says dates were de-identified with "a random offset of up to 365 days to each participant's set of treatment dates". Every date falls in 2000. The spacing between one participant's readings is real, including the months between two wears. Weekdays, seasons and the order of participants in time are not. Time of day looks real: every upload starts between 9 am and 8 pm, and 38 of the 39 participants have lower mean glucose between midnight and 6 am than between 8 am and 8 pm.
- **Two wears stay in one series.** Six participants (7, 15, 21, 38, 41 and 49) have two usable wears 108 to 211 days apart. They keep one series, with missing glucose in between, as the Hall 2018 loader does: 272,792 of the 368,880 rows are these empty rows. Split on gaps before windowing. There is no other gap of more than a day; the longest is 22 hours.
- **Clocks and days.** The sensor is the only device, so there is no second clock to compare, and no visit after the placement visit to compare day numbers with. What can be checked holds: within every upload the readings are in order and 5 minutes apart (at most one second more or less), apart from gaps, and no upload runs past 10 days. Participant 26's only wear is in two uploads with 22 hours between them; both have the lot number of the one visit. Three wears do not start on the visit date:
  - Participant 41: the first wear starts 62 days after the first visit. There is no log to compare. The paper kept this wear (its hours match only with it), so the loader does.
  - Participant 14: the readings start 4 days after the visit. The log starts on the visit date and is empty on its fourth day, so the sensor was probably replaced; the files do not say.
  - Participant 37: the readings and the log both start 3 days after the visit.
- **Out-of-range code.** The sensor reports 40–400 mg/dL. The file stores readings below it as 39 (32 among the loaded participants); they become missing values, so the lowest glucose is slightly underrepresented. The Shah file also uses 401 for readings above the range; this file has none (its highest value is 372), and the loader would treat 401 the same way. The glossary does not describe the code. #282 is to settle one rule for the Jaeb loaders.
- **Readings that share a 5-minute mark are averaged.** Readings are assigned to the nearest 5-minute mark. This affects one wear: 2,192 of the 2,194 readings of participant 38's second wear are stamped exactly half-way between two marks (`:02:30`, `:07:30`), and the shared resampling step rounds half-way times to the even mark, so they land two to a mark. On the grid that wear has 1,099 values, 1,095 of them the mean of two readings 5 minutes apart, and every second step is missing. The other 94,029 readings each have a step of their own. The Shah loader has the same effect on 0.2% of its readings. It is a fault of the shared step (`ensure_regular_time_intervals_with_aggregation`), not of the source, and this loader does not work around it; rebuild the cache when it is fixed.
- **Age bins.** Every participant falls in the first default `age_years` band (0–13), and in the first default `hba1c_pct` band. The default `bmi` bands are the adult ones: all 38 values (14.1–18.3) fall below 18.5, although every child was between the 10th and 90th BMI percentile for age and sex. Use the BMI percentile, not `bmi`, to group children.
- **HbA1c.** The laboratory value is from the University of Colorado Hospital Clinical and Reference Laboratory, measured at the first visit.

## Citation

DuBose SN, Kanapka LG, Bradfield B, Sooy M, Beck RW, Steck AK. *Continuous Glucose Monitoring Profiles in Healthy, Nondiabetic Young Children.* J Endocr Soc 6(6): bvac060 (2022). https://doi.org/10.1210/jendso/bvac060

Data: Jaeb Center for Health Research, *A Study to Assess Continuous Glucose Sensor Profiles in Healthy Non-Diabetic Participants Aged <7 Years*, public datasets. https://public.jaeb.org/dataset/593
