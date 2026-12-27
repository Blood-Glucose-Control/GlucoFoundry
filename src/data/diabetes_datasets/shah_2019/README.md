# Shah 2019 Dataset (CGMND)

## Overview

Blinded CGM from healthy children and adults without diabetes, collected at 12 T1D Exchange clinics to give reference glucose ranges for a current sensor. Jaeb lists it as "Glucose Sensor Profiles in Healthy Non-Diabetic Subjects" (T1D Exchange protocols O and P).

- **Participants**: 152 loaded, aged 7–80 (52 male, 100 female). The source holds sensor data for 169 participants; 17 are excluded (see [Excluded participants](#excluded-participants)). The paper analysed 153, and the loader has all of them but one
- **Eligibility**: age 6 or older, point-of-care HbA1c below 5.7%, non-obese BMI, no chronic illness or medication affecting glucose, not pregnant
- **Duration**: up to 10 days. Loaded recordings span 4.6 to 16.6 days (median 9.3)
- **CGM**: Dexcom G6 in blinded mode, every 5 minutes, calibrated once a day with a study meter
- **Other modalities**: none loaded. The source also has meter readings and a daily paper log of meal, exercise and sleep times
- **License**: No named license; use is governed by the Jaeb public-dataset terms of use accepted at download (study-specific attribution required, data provided without warranty). See https://public.jaeb.org/dataset/559.

The terms bind the person who downloads the data and anyone who uses that copy. They require this attribution in any publication, presentation or communication, filled in for the study:

> The source of the data is [Author/Rightsholder. (Year). Title of data set (Version number) [Description of form]. Retrieved from http://…]. The analyses, content and conclusions presented herein are solely the responsibility of the authors and have not been reviewed or approved by [study group, sponsor or project name].

## Download Instructions

The Jaeb Center releases the files only through a form, so the loader can't download them.

1. Open https://public.jaeb.org/dataset/559, enter your name, email, institution and planned use, accept the terms and download the zip.
2. Unzip it into `cache/data/shah_2019/raw/`. The archive has no top-level folder, so the files sit directly under `raw/`:

```
cache/data/shah_2019/raw/
    NonDiabDeviceCGM.csv        (read)
    NonDiabPtRoster.csv         (read)
    NonDiabScreening.csv        (read)
    NonDiabSampleResults.csv    (read)
    NonDiabDeviceBGM.csv
    NonDiabParticipantLogs.csv
    ... 8 more NonDiab*.csv tables
    ReadMe.rtf                  (table and column glossary)
    T1DX CRFs.pdf               (case report forms)
```

3. Run `get_loader("shah_2019", use_cached=False)`.

If one of the four files marked "read" is missing, the loader stops with these instructions. It also stops if a file lacks a column it reads, or if a participant with sensor data has no central-lab HbA1c below 5.7%. Either means Jaeb has replaced the release; this loader was written for the one downloaded in January 2026 (file dates 2018-11-08 to 2020-03-11).

## Data Files

| File | Rows | Used for |
|------|------|----------|
| NonDiabDeviceCGM.csv | 385,292 (383,117 sensor readings, 2,175 calibrations) | Glucose |
| NonDiabPtRoster.csv | 201 (169 completed, 32 screen failures or withdrawals) | Age at enrolment |
| NonDiabScreening.csv | 171 | Sex, race, ethnicity, weight, height |
| NonDiabSampleResults.csv | 862 | Central-lab HbA1c |

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("shah_2019", use_cached=True)
data = loader.processed_data  # dict[patient_id, DataFrame]
```

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | 5-minute grid. Day 0 (enrolment) is the made-up date 2020-01-01 (see Notes) |
| patient_id | Source `PtID`: 25 → `sha_25` |
| bg_mM | Sensor glucose (mmol/L), `Value / 18.01559` without rounding. Out-of-range codes are missing (see Notes) |
| age_years | Age at enrolment, whole years (`AgeAsOfEnrollDt`) |
| sex | `F` or `M` (source `Gender`) |
| bmi | Weight (kg) / height (m)², from the screening visit. The source gives weight and height, not BMI |
| hba1c_pct | Central-laboratory HbA1c (%) at baseline. The point-of-care value used for eligibility is not loaded |
| ethnicity | Source `Race` and `Ethnicity` joined, for example `White, Not Hispanic or Latino` |
| diabetes_type | `normoglycemic` for everyone (see below) |
| device | `Dexcom G6` |
| cob, carb_availability, iob, insulin_availability | Always NaN (no meals or insulin) |
| hour_sin, hour_cos | Time of day |

`diabetes_type` follows the study's own rule: participants were enrolled with a point-of-care HbA1c below 5.7%, and the study counted them as healthy only if the central-lab HbA1c was also below 5.7% and no islet autoantibody was positive. Every loaded participant meets all three.

## Excluded participants

`EXCLUDED_PARTICIPANTS` in `data_cleaner.py` lists 17 source IDs that are not loaded: the 16 participants the paper left out of its analysis, and one with misdated readings.

The loader follows the paper's exclusions. The paper screened 201 people; 30 failed screening and 2 withdrew before any sensor data, which leaves the 169 in the file. It left 16 of them out of its analysis and analysed 153. The paper does not name the 16 and the files do not flag them, so they were identified from the two rules the paper states.

**Not in the study's healthy cohort (12).** The paper says: "Only participants with no islet autoantibodies and a central laboratory HbA1c level <5.7% were included in the analysis." These were identified from `NonDiabSampleResults.csv`:

| Reason | Participants |
|--------|--------------|
| Central-lab HbA1c of 5.7% | 13, 159, 160 |
| GAD antibody of 28.0 or more | 12, 13, 17, 68, 70, 109, 139, 170, 189 |
| Insulin autoantibody of 0.046 | 93 |

The files do not give the laboratory's cut-offs for a positive antibody. These participants were picked out by a gap in the values: among everyone else the highest GAD result is 16.3 and the highest insulin autoantibody result is 0.007. No ZnT8 result stands apart. One IA-2 result does: participant 136 has 4.2 and the next highest is 1.1. Participant 136 is loaded all the same, because the paper's own numbers say the study kept them: leaving 136 out as well gives 17 exclusions, not 16, and leaving 136 out in place of participant 109 (the lowest GAD result in the table above) moves one participant between age groups (30 and 25 where the paper has 29 and 26).

**Too little data (4).** The paper says: "Only participants with ≥72 total hours of CGM data (with at least 24 hours overnight) were included in the analysis", and it counts midnight to 5:59 am as night. Participants 43, 127, 156 and 190 have 81 to 95 hours of readings each, but under 24 hours between midnight and 6 am.

**Check.** Taking out these 16 leaves 153 participants who match Table 1 of the paper on age group (27, 30, 29, 41 and 26), sex (52 male), race and ethnicity.

**Misdated readings (1).** Participant 157 has 1,522 readings dated 30 to 21 days before enrolment, with no calibration, meter reading or log entry near them, and 976 dated on days 0 to 9. Moved forward by exactly 31 days, the early readings fit into the gaps between the later ones without a single clash; a shift of 29, 30 or 32 days gives hundreds. So they look like one wear, with the receiver's month set wrong for part of it. The source has not confirmed this, so the participant is excluded and the dates are not repaired. Participant 157 is one of the 153 the paper analysed, which is why the loader has 152.

## Notes

- The source gives days from enrolment and a time of day, but no dates. Day 0 is 2020-01-01 for every participant, the same made-up date the Aleppo loader uses. Time of day and the order of days are real; dates, weekdays and the order of participants in time are not.
- Time of day is the sensor receiver's clock. Against the calibration times that participants wrote in their paper logs, it agrees within 10 minutes (median) for 123 of the 145 loaded participants who logged a calibration on a day the sensor recorded one. For participants 30 and 117 it is one hour behind both the log and the study meter. Nothing is corrected.
- For participants 30, 38 and 66 the sensor's day numbers run past the last visit (participant 30 has readings on days 37 to 46, and a last visit on day 12). The receiver's date was wrong. All of the participant's readings share the error, so the spacing between them is right.
- The file stores readings outside the sensor's 40–400 mg/dL range as 39 and 401. They become missing values (181 of 39 and 2 of 401 among the loaded participants), so the lowest glucose is slightly underrepresented. The existing Jaeb loaders each treat these codes differently; #282 is to settle one rule.
- `Calibration` rows are meter values entered into the sensor, not sensor readings, and are not loaded.
- Readings are assigned to the nearest 5-minute mark, and readings that share a mark are averaged: 654 of 350,943 (0.2%).
- Nine participants have a gap of more than a day, for example where a sensor was replaced. They keep one series, with missing glucose in the gap.
- Not loaded, because there is no standard column for them: meter readings, the daily log (meal, snack, exercise, alcohol and sleep times), islet autoantibodies, family history of type 1 diabetes, medications and pre-existing conditions.

## Citation

Shah VN, DuBose SN, Li Z, Beck RW, Peters AL, Weinstock RS, Kruger D, Tansey M, Sparling D, Woerner S, Vendrame F, Bergenstal R, Tamborlane WV, Watson SE, Sherr J. *Continuous Glucose Monitoring Profiles in Healthy Nondiabetic Participants: A Multicenter Prospective Study.* J Clin Endocrinol Metab 104(10): 4356–4364 (2019). https://doi.org/10.1210/jc.2018-02763

Data: T1D Exchange, *Glucose Sensor Profiles in Healthy Non-Diabetic Subjects*, Jaeb Center for Health Research public datasets. https://public.jaeb.org/dataset/559
