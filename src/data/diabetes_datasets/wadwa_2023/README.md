# Wadwa 2023 Dataset (PEDAP)

## Overview

CGM, insulin and carbohydrates from young children with type 1 diabetes in the Pediatric Artificial Pancreas (PEDAP) trial, which compared a hybrid closed-loop system with standard care for 13 weeks. An extension followed, in which the standard-care group could use the closed-loop system too. The trial is registered as NCT04796779.

- **Participants**: 102 loaded, everyone who was randomised (68 closed loop, 34 standard care). Aged 2 to 5 at enrolment (52 female, 50 male)
- **Eligibility**: age 2 to under 6 years, type 1 diabetes and insulin treatment for at least 6 months, body weight of at least 9.1 kg, at least 5 units of insulin a day
- **Duration**: 49 to 481 days per participant (median 316)
- **CGM**: Dexcom G6, every 5 minutes, loaded on a 5-minute grid
- **Insulin and carbohydrates**: from the study pump only, a Tandem t:slim X2 with Control-IQ. 99 participants used it. There is no insulin data before the trial, or for the standard-care group during its 13 weeks
- **License**: No named license; use is governed by the Jaeb public-dataset terms of use accepted at download (study-specific attribution required, data provided without warranty). See https://public.jaeb.org/dataset/599.

The terms bind the person who downloads the data and anyone who uses that copy. They require this attribution in any publication, presentation or communication, filled in for the study:

> The source of the data is [Author/Rightsholder. (Year). Title of data set (Version number) [Description of form]. Retrieved from http://…]. The analyses, content and conclusions presented herein are solely the responsibility of the authors and have not been reviewed or approved by [study group, sponsor or project name].

MetaboNet (`metabonet`) also contains PEDAP. Do not train on one and test on the other.

## Download Instructions

The Jaeb Center releases the files only through a form, so the loader can't download them.

1. Open https://public.jaeb.org/dataset/599, enter your name, email, institution and planned use, accept the terms and download the zip.
2. Unzip it into `cache/data/wadwa_2023/raw/`. The archive has no top-level folder, so its contents sit directly under `raw/`:

```
cache/data/wadwa_2023/raw/
    Data Files/
        PtRoster.txt                     (read)
        PEDAPDiabScreening.txt           (read)
        PEDAPDiabPhysExam.txt            (read)
        PEDAPFollowUpCTV.txt             (read)
        PEDAPVisitInfo.txt               (read)
        STASampleResults.txt             (read)
        PEDAPDexcomClarityCGM.txt        (read)
        PEDAPOtherCGM.txt                (read)
        PEDAPTandemCGMDATAGXB.txt        (read)
        PEDAPTandemBASALDELIVERY.txt     (read)
        PEDAPTandemBolusDelivered.txt    (read)
        ... 28 more tables
    DataGlossary.rtf                     (table and column glossary, change history)
    PEDAP Protocol v11.0 Clean.pdf
    Case Report Forms/
    Participant Questionnaires/
```

3. Run `get_loader("wadwa_2023", use_cached=False)`. It takes about 2 minutes.

The loader was written for **Release 5 (2025-05-12)**; `DataGlossary.rtf` lists the releases. Use that one or a newer one:

- Release 3 (2024-09-25) and older hold only the first 13 days of basal data for the closed-loop group. The loader recognises them by their basal file, `PEDAPTandemBASALRATECHG.txt`, and refuses them.
- Release 4 (2025-04-10) still has duplicate and unusable basal records that Release 5 removed. The loader can't tell the two apart.

It also stops if a file or a column it reads is missing.

## Data Files

| File | Rows | Used for |
|------|------|----------|
| PtRoster.txt | 109 (102 randomised) | Who was randomised and when, age at enrolment |
| PEDAPDiabScreening.txt | 105 | Sex, race, ethnicity, diagnosis, insulin modality before the trial |
| PEDAPDiabPhysExam.txt | 105 | Weight and height at screening |
| PEDAPFollowUpCTV.txt | 1,258 | Weight and height at 13 and 26 weeks |
| PEDAPVisitInfo.txt | 2,417 | Visit dates |
| STASampleResults.txt | 363 | Central-laboratory HbA1c |
| PEDAPDexcomClarityCGM.txt | 7,232,665 | Glucose, uploaded from Dexcom Clarity |
| PEDAPOtherCGM.txt | 32,137 | Glucose for 5 participants, from other uploads |
| PEDAPTandemCGMDATAGXB.txt | 6,623,237 | Glucose, as logged by the study pump |
| PEDAPTandemBASALDELIVERY.txt | 6,817,048 | Basal rate, logged every 5 minutes |
| PEDAPTandemBolusDelivered.txt | 263,080 | Boluses and announced carbohydrates |

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("wadwa_2023", use_cached=True)
data = loader.processed_data  # dict[patient_id, DataFrame]

# Rows with insulin and carbohydrate data
with_pump = data["wad_1"].dropna(subset=["dose_units"])
```

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | 5-minute grid, local device time (see [Notes](#notes)) |
| patient_id | Source `PtID`: 25 → `wad_25` |
| bg_mM | Sensor glucose (mmol/L), mg/dL divided by 18.01559 without rounding. Out-of-range codes are missing |
| dose_units | All insulin delivered in the step (U): `bolus` plus `rate` × 5/60 |
| rate | Basal rate (U/h) |
| bolus | Bolus insulin delivered in the step (U): given by the user or by Control-IQ, with extended boluses spread over the time they ran |
| extendedBolus | Units of an extended bolus given over time, at the step where that part starts. They are already in `bolus` and `dose_units`: don't add them |
| carbohydrate_g | Carbohydrates entered in the pump with a bolus (g) |
| msg_type | `ANNOUNCE_MEAL` where carbohydrates were entered, else empty |
| iob, insulin_availability | Insulin on board and its availability, from `dose_units` |
| cob, carb_availability | Carbohydrates on board and their availability |
| period | `1. Baseline` (before randomisation), `2. Post Randomization` (the 13 weeks) or `3. Extension` (from the day of the extension-training visit) |
| age_years | Age at enrolment, whole years |
| sex | `F` or `M` |
| ethnicity | Source `Race` and `Ethnicity` joined, for example `White, Not Hispanic or Latino` |
| diabetes_type | `t1d` for everyone, by the trial's inclusion criteria |
| age_at_diagnosis | Whole years |
| diabetes_duration_years | At enrolment. Known for the 85 participants with a diagnosis date |
| insulin_modality | `pump` or `MDI`, as reported at screening, until the study pump starts, then `closed_loop`. `unknown` where the study pump is not used for more than a day, and after its last use |
| hba1c_pct | Central-laboratory HbA1c (%), held from each visit to the next. The baseline value also covers earlier days. A later value is never carried back |
| bmi | Weight (kg) / height (m)² at screening, 13 and 26 weeks, held in the same way |
| device | `Dexcom G6` |
| hour_sin, hour_cos | Time of day |

Insulin and carbohydrate columns are **missing, not zero**, where the study pump was not in use: what the child was given there is not in the data. A zero means the pump was in use and gave nothing. The four on-board columns are also missing until the pump has been in use for a whole action window.

## Excluded participants

The paper excluded nobody: it analysed all 102 randomised participants by intention to treat. The loader follows it. The roster holds 7 more who enrolled but were not randomised. They have no treatment group and are not loaded.

**Check.** Computed from the loaded data, against Tables 1 and 2 of the paper (mean ± SD):

| | Closed loop: loaded | Paper | Standard care: loaded | Paper |
|---|---|---|---|---|
| Randomised | 68 | 68 | 34 | 34 |
| Aged 2 to under 4 | 31 | 31 | 16 | 16 |
| Participants with CGM before randomisation | 67 | 67 | 34 | 34 |
| Hours of CGM in the 13 weeks | 2072 ± 238 | 2067 ± 236 | 1944 ± 289 | 1941 ± 289 |
| Time in 70–180 mg/dL in the 13 weeks (%) | 69.7 ± 10.7 | 69.3 ± 11.1 | 56.1 ± 12.4 | 55.9 ± 12.6 |
| Mean glucose in the 13 weeks (mg/dL) | 153 | 155 | 173 | 174 |
| HbA1c at baseline (%) | 7.6 ± 1.2 (n = 64) | 7.5 ± 1.2 (n = 64) | 7.7 ± 0.9 (n = 33) | 7.7 ± 0.9 (n = 32) |

The loaded glucose leaves out readings beyond the sensor's range. Counted as 39 and 401 mg/dL, they bring time in range to 69.3 ± 11.1% and 55.7 ± 12.7%, and mean glucose to 155 and 174 mg/dL.

Race and ethnicity differ from the paper for one participant: the files give 15 Hispanic or Latino participants and 4 non-Hispanic participants of more than one race, the paper 16 and 3.

## Notes

**Glucose**

- The release holds the same sensor readings twice: from Clarity, for everyone and the whole study, and from the pump's own log, while the pump was in use. The two clocks differ by more than 5 minutes in 816 of 3,054 participant-weeks and by more than 30 minutes in 64. So each step takes its glucose from one source: the pump's log where the pump was in use, which puts glucose and insulin on the same clock, and Clarity elsewhere. `PEDAPOtherCGM.txt` fills steps for which Clarity has no row.
- By source, 6,606,902 steps have a row in the pump's log, 1,691,290 come from Clarity and 30,188 from the other uploads. At 24,402 steps Clarity has a reading and the pump, though in use, has none. These stay missing.
- Where the source changes, the series can jump or repeat by the difference between the clocks.
- Readings outside the sensor's 40–400 mg/dL range are missing. Clarity codes them as 39 and 401, the pump as 0 with a high or low flag. In the raw files that is 40,442 high and 8,364 low readings in Clarity, and 35,247 and 7,246 in the pump's log. The highest and lowest glucose is therefore slightly underrepresented.
- Readings are assigned to the nearest 5-minute mark, and readings from one source that share a mark are averaged.

**Insulin and carbohydrates**

- The pump counts as in use where it logged a basal rate and was worn. It counts as worn between two signs of wear, a CGM reading or a bolus in its log, that are at most 24 hours apart. This leaves out 18,001 of 6,817,048 basal records (26 U in total), just over half of them logged before the pump was first put on or after it was last taken off.
- One missing 5-minute basal record is filled with the rate before it. A longer gap stays missing.
- The pump logs a bolus when it completes. The extended part of a bolus is spread evenly from the end of the part given at once to its own logged end. 451 extended parts have no part given at once; they are taken to have run for the requested duration.
- An extended bolus with two rows repeats its carbohydrates on both. They are counted once.
- Four bolus rows without a time are left out (no insulin amount, 73 g of carbohydrates).
- Unlike in the other loaders, `dose_units` is not rounded to 0.01 U. Half of the basal deliveries here are below 0.016 U per step, and rounding would change them by 10% (median).
- 28 carbohydrate entries are above 150 g, implausibly large for this age. They are probably typing errors, but the source doesn't say so, and they are loaded as logged.
- Three participants (two closed loop, one standard care) have no study-pump data, only glucose.
- `rate` is what the pump delivered. It is not the programmed profile.

**Dates and attributes**

- Dates look shifted: the paper reports randomisation from 28 April 2021 to 13 January 2022, and the roster has 9 June 2020 to 10 November 2021. The glossary doesn't mention it. Don't rely on calendar dates or on the order of participants in time.
- Time is the device's local clock. Clock changes, such as daylight saving, are not corrected.
- One standard-care participant changed from injections to a pump of their own during the study. `insulin_modality` keeps the value from screening.
- One participant weighs far more and uses far more insulin than the others. Both are consistent across visits, so they are loaded.

**Not loaded yet**, because there is no standard column for them:

- the treatment arm. `insulin_modality` shows when the closed-loop system was in use, but not who was assigned to it
- the type of each bolus (given by the user, by Control-IQ, or extended)
- pump activity modes (sleep, exercise) and pump settings at visits
- ketone readings and CGM calibrations
- the meal and exercise challenge log (105 sessions)
- trial site, adverse events, medical history, medications, insulin types, socioeconomic data and parent questionnaires

**BabelBetes.** Two rules follow [BabelBetes](https://github.com/nudgebg/babelbetes): the assumed duration of extended boluses without a part given at once, and leaving out boluses without a time. See [`NOTICE`](/NOTICE). This loader differs from it in three ways: BabelBetes sets out-of-range readings to 40 and 400 mg/dL, uses only the pump's data, and starts every extended part its requested duration before its logged end.

The rules that PEDAP shares with other trials that used this pump are in [`jaeb_tandem.py`](/src/data/diabetes_datasets/jaeb_tandem.py).

## Citation

Wadwa RP, Reed ZW, Buckingham BA, et al. *Trial of Hybrid Closed-Loop Control in Young Children with Type 1 Diabetes.* N Engl J Med 388(11): 991–1001 (2023). https://doi.org/10.1056/NEJMoa2210834

Data: *PEDAP*, Release 5 (2025-05-12), Jaeb Center for Health Research public datasets. https://public.jaeb.org/dataset/599
