# Breton 2020 Dataset (DCLP5)

## Overview

CGM and insulin from children with type 1 diabetes in the DCLP5 trial, which compared a hybrid closed-loop system (a Tandem t:slim X2 pump with Control-IQ) with sensor-augmented pump therapy for 16 weeks. A 12-week extension followed, in which the control group used the closed-loop system too. The trial is registered as NCT03844789.

- **Participants**: 101 loaded, everyone who was randomised (78 closed loop, 23 control). Aged 6 to 13 at enrolment (50 female, 51 male)
- **Eligibility**: age 6 to 13 years, type 1 diabetes for at least a year and insulin treatment for at least 6 months, body weight of 25 to 140 kg, at least 10 units of insulin a day
- **Duration**: 14 to 418 days per participant (median 218)
- **CGM**: Dexcom G6, every 5 minutes, loaded on a 5-minute grid
- **Insulin**: from the log of a Tandem t:slim X2 pump, which 100 participants used. During the 16 weeks that is all 78 participants of the closed-loop group and 11 of 23 controls
- **Carbohydrates**: none. The release has a carbohydrate column for the blood glucose meter, and it is empty
- **License**: No named license; use is governed by the Jaeb public-dataset terms of use accepted at download (study-specific attribution required, data provided without warranty). See https://public.jaeb.org/dataset/535.

The terms bind the person who downloads the data and anyone who uses that copy. They require this attribution in any publication, presentation or communication, filled in for the study:

> The source of the data is [Author/Rightsholder. (Year). Title of data set (Version number) [Description of form]. Retrieved from http://…]. The analyses, content and conclusions presented herein are solely the responsibility of the authors and have not been reviewed or approved by [study group, sponsor or project name].

MetaboNet (`metabonet`) also contains DCLP5, in both its training and its test part. Do not train on one and test on the other.

## Download Instructions

The Jaeb Center releases the files only through a form, so the loader can't download them.

1. Open https://public.jaeb.org/dataset/535, enter your name, email, institution and planned use, accept the terms and download the zip.
2. Unzip it into `cache/data/breton_2020/raw/`. The archive has no top-level folder, so its contents sit directly under `raw/`:

```
cache/data/breton_2020/raw/
    PtRoster.txt                                  (read)
    DiabScreening.txt                             (read)
    DiabPhysExam.txt                              (read)
    VisitInfo.txt                                 (read)
    SampleResults.txt                             (read)
    DexcomClarityCGM.txt                          (read)
    OtherCGM.txt                                  (read)
    DCLP5TandemCGMDATAGXB_b.txt                   (read)
    DCLP5TandemBASALRATECHG_b.txt                 (read)
    DCLP5TandemBolus_Completed_Combined_b.txt     (read)
    ... 28 more tables
    DataGlossary_Dits.rtf                         (table and column glossary)
    DCLP5 v2.4_Pediatric_Clinical Protocol_Clean_01Apr2019.pdf
    DCLP5 CRFs 30APR2019.zip
```

3. Run `get_loader("breton_2020", use_cached=False)`. It takes about a minute.

The loader was written for the **release of 2022-01-20** (`DCLP5_Dataset_2022-01-20-…zip`). It stops if a file or a column it reads is missing.

## Data Files

| File | Rows | Used for |
|------|------|----------|
| PtRoster.txt | 101 | Dates of enrolment, randomisation and extension, treatment arm (not loaded as a column), age |
| DiabScreening.txt | 101 | Sex, race, ethnicity, diagnosis, insulin modality before the trial |
| DiabPhysExam.txt | 300 | Weight and height at screening, 16 and 28 weeks |
| VisitInfo.txt | 1,983 | Visit dates |
| SampleResults.txt | 617 | Central-laboratory HbA1c |
| DCLP5TandemCGMDATAGXB_b.txt | 5,536,760 | Glucose, as logged by the pump |
| DexcomClarityCGM.txt | 3,780,007 | Glucose of 93 participants, uploaded from Dexcom Clarity |
| OtherCGM.txt | 103,245 | Glucose of 16 participants, from other uploads |
| DCLP5TandemBASALRATECHG_b.txt | 2,531,963 | Basal rate, logged when it changes |
| DCLP5TandemBolus_Completed_Combined_b.txt | 226,685 | Boluses |

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("breton_2020", use_cached=True)
data = loader.processed_data  # dict[patient_id, DataFrame]

# Rows with insulin data
with_pump = data["bre_1"].dropna(subset=["dose_units"])
```

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | 5-minute grid, local device time (see [Notes](#notes)) |
| patient_id | Source `PtID`: 25 → `bre_25` |
| bg_mM | Sensor glucose (mmol/L), mg/dL divided by 18.01559 without rounding. Out-of-range codes are missing |
| dose_units | All insulin delivered in the step (U): `bolus` plus `rate` × 5/60 |
| rate | Basal rate (U/h), averaged over the step |
| bolus | Bolus insulin logged in the step (U): given by the user or by Control-IQ, extended boluses included |
| extendedBolus | The part of `bolus` that was an extended bolus (U). It is already in `bolus` and `dose_units`: don't add it |
| iob, insulin_availability | Insulin on board and its availability, from `dose_units` |
| cob, carb_availability | Always missing: the release has no carbohydrates |
| period | `1. Baseline` (before the day of randomisation), `2. Post Randomization` (the 16 weeks) or `3. Extension` (from the day the extension starts) |
| age_years | Age at enrolment, whole years |
| sex | `F` or `M` |
| ethnicity | Source `Race` and `Ethnicity` joined, for example `White, Not Hispanic or Latino` |
| diabetes_type | `t1d` for everyone, by the trial's inclusion criteria |
| age_at_diagnosis | Whole years |
| diabetes_duration_years | At enrolment. Known for the 21 participants with a diagnosis date |
| insulin_modality | `pump` or `MDI`, as reported at screening, then `pump` and `closed_loop` as the study pump takes over (see [Notes](#notes)) |
| hba1c_pct | Central-laboratory HbA1c (%), held from each visit to the next. The baseline value also covers earlier days. A later value is never carried back |
| bmi | Weight (kg) / height (m)² at screening, 16 and 28 weeks, held in the same way |
| device | `Dexcom G6` |
| hour_sin, hour_cos | Time of day |

Insulin columns are **missing, not zero**, where there is no pump data: what the child was given there is unknown. A zero means the pump was in use and gave nothing. The on-board columns are also missing until the pump has been in use for a whole action window.

## Excluded participants

The paper excluded nobody: it analysed all 101 randomised participants by intention to treat. The loader follows it. One control participant (`bre_14`) withdrew early and has 14 days of glucose and no insulin.

**Check.** Computed from the loaded data, against the paper (mean ± SD):

| | Closed loop: loaded | Paper | Control: loaded | Paper |
|---|---|---|---|---|
| Randomised | 78 | 78 | 23 | 23 |
| Female | 38 | 38 | 12 | 12 |
| Aged 6 to 9 | 21 | 21 | 8 | 8 |
| HbA1c at randomisation (%) | 7.6 ± 1.0 | 7.6 ± 1.0 | 7.9 ± 0.9 | 7.9 ± 0.9 |
| *14 days before randomisation* | n = 77 | n = 77 | n = 23 | n = 23 |
| Time in 70–180 mg/dL (%) | 54 ± 17 | 53 ± 17 | 52 ± 16 | 51 ± 16 |
| Mean glucose (mg/dL) | 180 ± 31 | 183 ± 34 | 185 ± 30 | 189 ± 34 |
| *The 16 weeks* | n = 78 | n = 78 | n = 22 | n = 22 |
| Hours of CGM | 2606 ± 138 | 2637 ± 134 | 2541 ± 205 | 2609 ± 128 |
| Time in 70–180 mg/dL (%) | 68 ± 9 | 67 ± 10 | 56 ± 13 | 55 ± 13 |
| Mean glucose (mg/dL) | 161 ± 17 | 162 ± 18 | 177 ± 24 | 179 ± 26 |
| Time above 250 mg/dL (%, median) | 7.7 | 7.8 | 18.0 | 18.4 |
| Time below 70 mg/dL (%, median) | 1.7 | 1.6 | 1.8 | 1.8 |

The loaded glucose leaves out readings beyond the sensor's range. Counted as 39 and 401 mg/dL, they bring mean glucose to 183 ± 34 and 189 ± 34 before randomisation and to 162 ± 19 and 179 ± 26 in the 16 weeks, and hours of CGM to 2623 and 2570. Most of what the control group still lacks is one participant's 25 days of glucose with a wrong clock (see [Notes](#notes)).

## Notes

**Glucose**

- The same sensor readings can be in the release up to three times: in the pump's own log, in Clarity and in `OtherCGM.txt`. The pump's log comes first, which puts glucose and insulin on one clock. A reading from Clarity counts only if the pump has none within 10 minutes, and one from `OtherCGM.txt` only if neither has. After the corrections below the clocks are at most 9 minutes apart, so a closer reading may be the same one.
- By source, 5,536,723 readings come from the pump, 736,834 from Clarity and 17,363 from the other uploads.
- `OtherCGM.txt` is not used for participants 41, 69 and 70 (21,941 readings). On some days its clock is a day off from the pump or Clarity, and the table has no corrected time.
- Readings outside the sensor's 40–400 mg/dL range are missing. The pump logs them as 0 with a high or low flag (34,982 high and 3,275 low), Clarity as 39 and 401 (2,278 and 30,160) and the other uploads as 40 and 400. The highest and lowest glucose is therefore slightly underrepresented.
- Readings are assigned to the nearest 5-minute mark, and a reading exactly half-way goes to the later one. Readings that share a mark are averaged.

**Times**

- The Jaeb Center corrected device times that were wrong. The loader reads the corrected time where there is one: 65,190 basal, 6,122 bolus, 165,513 pump glucose and 2,313 Clarity records.
- The pump tables whose names end in `_b` have these corrected times. The glossary doesn't explain the `_b`. `DCLP5TandemCGMDATAGXB_b.txt` holds the rows of `TandemCGMDATAGXB.txt` without 216 unusable ones, some of them dated 2007, so only the `_b` table is read.
- Time is the device's local clock. Clock changes, such as daylight saving, are not corrected.
- Dates look shifted: the paper reports randomisation from 21 June to 30 August 2019, and the roster has 13 July 2018 to 4 August 2019, weekends included. Don't rely on calendar dates or on the order of participants in time.

**Insulin**

- **Basal.** The pump logs the basal rate when it changes, so a rate holds until the next record, as long as the pump is worn. The pump counts as worn between two signs of wear, a CGM reading or a bolus in its log, that are at most 24 hours apart. There is no other limit: steady rates with full CGM coverage last up to 47 hours. Without the 24-hour rule, rates would be held for up to 358 hours without a sign that the pump was worn, which would add 900 U (0.2%).
- When the pump is put on, the rate in effect is the last one logged in the 24 hours before.
- **Extended boluses.** The table has completed boluses, with no duration. An extended bolus is logged when it ends, and all of its insulin is placed there, although it was given in the minutes or hours before. This concerns 3,169 of 226,685 rows and 7,020 of 485,250 U (1.4%).
- Unlike in the other loaders except `wadwa_2023`, `dose_units` is not rounded to 0.01 U. Rounding would change a step without a bolus by 4% (median).
- At 4 steps a bolus is known and the basal rate is not. There `bolus` has a value and `dose_units` is missing.
- Pump records of closed-loop participants from before they enrolled are left out, because they got the study pump after that: 37 glucose readings (participant 93), one bolus of 2 U (participant 42) and 306 basal records. Seven control participants had their own t:slim X2 before enrolment. Their records are kept.
- 12 of 23 control participants have no insulin data in the 16 weeks, since they used another pump or injections. 74 participants have none before randomisation.
- Four boluses are above 25 U. The source doesn't say that they are wrong, and they are loaded as logged.
- `rate` is what the pump commanded. It is not the programmed profile.

**Attributes**

- `insulin_modality` starts with what was reported at screening. Participants on injections got a study pump without closed loop for a run-in period, so they are `pump` from its first use. `closed_loop` starts with the first use of a pump from the day of randomisation (closed-loop group) or the first day of the extension (control group). After that it is `unknown` where the pump is not used for more than a day, and after its last use. Closed loop could be switched off; the median participant had it on 93% of the time (paper).
- The pumps of some control participants suspended insulin when low glucose was predicted. They count as `pump`.
- The laboratory table repeats most HbA1c results two or three times, always with one value.

**Not loaded yet**, because there is no standard column for them:

- the treatment arm. `insulin_modality` shows when the closed-loop system was in use, but not who was assigned to it
- the type of each bolus other than extended
- fingerstick glucose from the study meter (12,429) and Clarity (1,120), and ketone readings (1,685)
- HbA1c measured at the clinics, C-peptide and laboratory glucose
- pump settings at visits
- trial site, adverse events, medical history, medications, insulin types and socioeconomic data

**BabelBetes.** Reading the `_b` pump tables with the corrected times follows [BabelBetes](https://github.com/nudgebg/babelbetes). See [`NOTICE`](/NOTICE). This loader differs from it in these ways: BabelBetes sets out-of-range readings to 40 and 400 mg/dL, uses only the pump's glucose, takes the highest of several basal rates or boluses with one time, holds a basal rate until the next record with no limit, and guesses when an extended bolus started from the standard bolus before it.

The rules that DCLP5 shares with other trials that used this pump are in [`jaeb_tandem.py`](/src/data/diabetes_datasets/jaeb_tandem.py).

## Citation

Breton MD, Kanapka LG, Beck RW, et al. *A Randomized Trial of Closed-Loop Control in Children with Type 1 Diabetes.* N Engl J Med 383(9): 836–845 (2020). https://doi.org/10.1056/NEJMoa2004736

Data: *DCLP5*, release of 2022-01-20, Jaeb Center for Health Research public datasets. https://public.jaeb.org/dataset/535
