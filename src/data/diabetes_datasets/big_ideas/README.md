# BIG IDEAs Dataset

## Overview

CGM, food logs and wearable signals from adults at risk of prediabetes, collected by the BIG IDEAs Lab at Duke University.

- **Participants**: 16 adults aged 35–65 (9 female, 7 male), recruited with HbA1c 5.2–6.4%
- **Duration**: 8–10 days per participant
- **CGM**: Dexcom G6, every 5 minutes
- **Other modalities**: food logs. The project also has Empatica E4 wristband signals, which this loader does not download or read. There is no insulin data
- **License**: ODC-By 1.0

## Download Instructions

The loader downloads the files it needs from PhysioNet the first time it runs (33 files, about 2.4 MB) and checks their SHA-256. The full project is about 34 GB because of the wristband signals, so avoid downloading all of it.

To add the files by hand, get them from https://physionet.org/content/big-ideas-glycemic-wearable/1.1.3/ and keep this structure:

```
cache/data/big_ideas/raw/
    Demographics.csv
    001/
        Dexcom_001.csv
        Food_Log_001.csv
    ...
    016/
```

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("big_ideas", use_cached=True)
data = loader.processed_data  # dict[patient_id, DataFrame]
```

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | Timestamp on a 5-minute grid, date-shifted by the source |
| patient_id | Participant number: `001` → `big_1` |
| bg_mM | Glucose (mmol/L), converted from mg/dL |
| carbohydrate_g | Logged carbohydrates (g), 0 between meals; NaN throughout for `big_15` and `big_16` (see Notes) |
| msg_type | `ANNOUNCE_MEAL` on rows with logged food, including items with 0 g |
| cob, carb_availability | Derived from `carbohydrate_g` |
| iob, insulin_availability | Always NaN (no insulin data) |
| hour_sin, hour_cos | Time of day |
| sex, hba1c_pct | From `Demographics.csv` |
| diabetes_type | From HbA1c, see below |

`diabetes_type` applies the groups defined by Bent et al. 2021: HbA1c 5.2–5.6% ("elevated blood glucose in the normal range") is `normoglycemic` and 5.7–6.4% is `prediabetes`, giving 8 participants in each.

## Notes

- Only rows with `Event Type` `EGV` in the Dexcom export are glucose readings. The rest are metadata, alerts and exercise events.
- Readings and food items are assigned to the nearest 5-minute mark. Items on the same mark are added up. Food logged before the first or after the last glucose reading is dropped.
- The food logs of participants 015 and 016 don't match their glucose, so these participants' carbohydrates are unknown (NaN). Their glucose is loaded as published. See [Participants 015 and 016](#participants-015-and-016).
- Participant 003's food log has no header and fewer columns. Its columns were identified from foods that also appear in other logs.
- The project description mentions OGTT data, which was not released.

## Participants 015 and 016

The loader ignores the food logs of 015 and 016 and leaves their carbohydrates as NaN. PhysioNet does not list this problem: its page says "There are no known limitations with this dataset". It only notes "Updated misaligned food log dates in version 1.1.3".

All numbers below come from `scripts/data_processing/big_ideas_food_log_check.py`, which reads the v1.1.3 files the loader downloads.

### Step 1: 015's log does not overlap their glucose at all

| Participant | Glucose | Food log (v1.1.3) | Meals inside the glucose recording |
|---|---|---|---|
| 001–014 | — | same dates as glucose | 93–100% |
| 015 | 19–27 July 2020 | 5–13 July 2020 | 0% |
| 016 | 16–24 July 2020 | 16–23 July 2020 | 92% |

016's dates look fine, so dates alone don't show a problem there.

### Step 2: what the releases changed

Food logs were first released in v1.1.0. Older releases stay downloadable under `https://physionet.org/files/big-ideas-glycemic-wearable/<version>/`. Comparing the files of v1.1.0, v1.1.1, v1.1.2 and v1.1.3:

- The Dexcom files of 015 and 016 are byte-identical in all four releases.
- Twelve food logs are byte-identical in all four. Four changed: 007, 013, 015 and 016. In each, only the dates moved; the foods, times of day and amounts are the same.
- v1.1.1 moved all four to dates without glucose (October 2019 to February 2020).
- v1.1.3 moved 007 and 013 back to their v1.1.0 dates, which match their glucose. It gave 015 and 016 new dates instead.
- In v1.1.0, 015's log was dated 16–24 July, which is 016's glucose recording. 016's log was dated 20–27 July, which is 015's. These are the v1.1.3 logs moved forward by 11 days (015) and 4 days (016).

So the "misaligned food log dates" that v1.1.3 corrected include these two logs, and the correction left them not matching.

### Step 3: a test that tells whether a log belongs to a glucose recording

Glucose rises after carbohydrate. For every meal with at least 20 g of carbohydrate, take the mean glucose 30–60 minutes after the meal minus the mean over the 15 minutes before it, and average over meals.

- For all 14 participants 001–014, with their own log as published, the rise is between +8.8 and +30.5 mg/dL.
- For all 14, moving the log by 1, 2 or 3 days in either direction gives a smaller rise. The test can therefore tell a correct placement from a wrong one.
- For 007 and 013, whose dates v1.1.3 corrected, the published placement also gives the highest rise (+24.7 and +23.3).

### Step 4: apply the test to 015's and 016's logs

| Food log | Glucose recording | Placement | Rise (mg/dL) | Meals |
|---|---|---|---|---|
| 015 | 015 | as published (v1.1.3) | — | 0 |
| 015 | 015 | +14 days (fits the calendar) | +1.2 | 18 |
| 015 | 016 | +11 days (the v1.1.0 dates) | **+22.9** | 27 |
| 016 | 016 | as published (v1.1.3) | −1.1 | 21 |
| 016 | 015 | +4 days (the v1.1.0 dates) | −2.0 | 17 |

- 015's log fits 016's glucose at its v1.1.0 dates, with a rise in the range of 001–014. No other whole-day shift on either recording comes close: the next best is +8.6. The fit is sharp: moved 2 hours either way, the rise drops to +1.4 and −10.1.
- 016's log has no clear placement on either recording. Its highest rise is +14.3 at +5 days on its own recording, but over only 11 meals, as most of the log then falls after the recording ends. The neighbouring shifts give +7.0 and +12.6, not a single clear peak. Its owner is unknown.

### Why the carbohydrates are left unknown

- 015's glucose: no log fits it.
- 016's glucose: its own log doesn't fit as published. 015's log fits it, but only at dates the source has since withdrawn.
- Wristband heart rate doesn't settle it. 015's covers 5–7 July and 19–25 July.
- It is not known whether food logs or glucose files are misplaced. If the glucose files are, `sex` and `hba1c_pct` are also wrong for these two participants.

Using 015's log as 016's carbohydrates would rest on this analysis, not on the source, so the loader doesn't do it. Glucose for both participants is unaffected and loaded as published.

## Citation

Cho P, Kim J, Bent B, Dunn J. *BIG IDEAs Lab Glycemic Variability and Wearable Device Data* (version 1.1.3). PhysioNet. https://doi.org/10.13026/aw6y-fc44. https://physionet.org/content/big-ideas-glycemic-wearable/1.1.3/

Bent B, Cho PJ, Henriquez M, et al. *Engineering digital biomarkers of interstitial glucose from noninvasive smartwatches.* npj Digit Med 4, 89 (2021). https://doi.org/10.1038/s41746-021-00465-w
