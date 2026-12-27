# BIG IDEAs Dataset

## Overview

CGM, food logs and wearable signals from adults at risk of prediabetes, collected by the BIG IDEAs Lab at Duke University.

- **Participants**: 16 adults aged 35–65 (9 female, 7 male), recruited with HbA1c 5.2–6.4%. The loader includes 14 (8 female, 6 male): 015 and 016 are excluded, see [Participants 015 and 016 are excluded](#participants-015-and-016-are-excluded)
- **Duration**: 8–10 days per participant
- **CGM**: Dexcom G6, every 5 minutes
- **Other modalities**: food logs, and Empatica E4 wristband heart rate on request (see [Wristband signals](#wristband-signals)). There is no insulin data. See [Not loaded yet](#not-loaded-yet) for the rest of the project
- **License**: ODC-By 1.0

## Download Instructions

The loader downloads the files it needs from PhysioNet the first time it runs and checks their SHA-256. What it downloads depends on the `wristband` option:

| Option | Files | Download size |
|---|---|---|
| default | 29: glucose and food log of 14 participants, `Demographics.csv` | 2.2 MB |
| `wristband=True` | the same 29, plus 14 heart rate files (`HR_0NN.csv`) | 2.2 MB + 222 MB |

The full project is about 34 GB because of the wristband signals, so avoid downloading all of it.

PhysioNet is slow: in December 2026 it sent 0.2 to 0.3 MB per second, so the heart rate files took about 15 minutes. A download that is interrupted is not started again. The bytes received stay in `cache/data/big_ideas/partial-downloads/`, and the next run asks PhysioNet for the rest and checks the SHA-256 of the whole file.

To add the files by hand, get them from https://physionet.org/content/big-ideas-glycemic-wearable/1.1.3/ and keep this structure:

```
cache/data/big_ideas/raw/
    Demographics.csv
    001/
        Dexcom_001.csv
        Food_Log_001.csv
        HR_001.csv          (only for wristband=True)
    ...
    014/
```

015 and 016 are not downloaded.

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("big_ideas", use_cached=True)
data = loader.processed_data  # dict[patient_id, DataFrame]
```

With the wristband signals:

```python
from src.data.diabetes_datasets.big_ideas.big_ideas import BigIdeasDataLoader

loader = BigIdeasDataLoader(wristband=True)
```

`get_loader` has no argument for this option, so it always returns the frames without the wristband columns.

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | Timestamp on a 5-minute grid, date-shifted by the source |
| patient_id | Participant number: `001` → `big_1` |
| bg_mM | Glucose (mmol/L), converted from mg/dL |
| carbohydrate_g | Logged carbohydrates (g), 0 between meals |
| msg_type | `ANNOUNCE_MEAL` on rows with logged food, including items with 0 g |
| hr_bpm | Only with `wristband=True`. Mean wristband heart rate (beats per minute) around the mark; NaN where the wristband recorded nothing |
| cob, carb_availability | Derived from `carbohydrate_g` |
| iob, insulin_availability | Always NaN (no insulin data) |
| hour_sin, hour_cos | Time of day |
| sex, hba1c_pct | From `Demographics.csv` |
| diabetes_type | From HbA1c, see below |

`diabetes_type` applies the groups defined by Bent et al. 2021: HbA1c 5.2–5.6% ("elevated blood glucose in the normal range") is `normoglycemic` and 5.7–6.4% is `prediabetes`. That gives 8 participants in each group in the source, and 6 normoglycemic and 8 prediabetes among the 14 the loader includes.

## Notes

- Only rows with `Event Type` `EGV` in the Dexcom export are glucose readings. The rest are metadata, alerts and exercise events.
- Readings and food items are assigned to the nearest 5-minute mark. Items on the same mark are added up. Food logged before the first or after the last glucose reading is dropped.
- Participant 003's food log has no header and fewer columns. Its columns were identified from foods that also appear in other logs.
- The project description mentions OGTT data, which was not released.

## Wristband signals

Each participant wore an Empatica E4 wristband during the glucose recording. `BigIdeasDataLoader(wristband=True)` adds its signals to the 5-minute grid. Without the option the loader downloads and returns exactly what it did before the option existed.

| Signal | Source file | Source rate | Column | Reduction to the 5-minute grid |
|---|---|---|---|---|
| Heart rate | `HR_0NN.csv` (`datetime, hr`) | 1 per second | `hr_bpm` | Mean of the samples nearest the mark: from 2.5 minutes before it to just under 2.5 minutes after it |

- A mark with no samples is NaN. A mark with only some of its 300 samples, at the start or end of a wristband session, is the mean of the samples it has. This is how the shared resampling combines `hr_bpm`.
- Wristband samples before the first or after the last glucose reading are dropped, like the food log.
- The loader does not detect when the wristband was off the wrist. Bent et al. 2021 describe no such step and exclude no wristband data, and the files have no wear indicator.
- `HR_001.csv` gives its times to the minute (`2/13/20 15:29`), with 60 rows in each full minute. The loader does not rebuild the seconds, so each of 001's marks covers the five minutes that start 2 minutes before it, 30 seconds later than for the other participants.

### Files are needed once

The reduced signals are stored in `cache/data/big_ideas/interim/wristband_5min_v1/` (one small Parquet file per participant and signal, 0.5 MB in total). A source file is downloaded and read only when its reduced file is missing. Once the reduced files exist you can delete the `HR_0NN.csv` files from `raw/`; the loader will not ask for them again, also when it rebuilds the processed cache.

A processed cache built with the option also serves a loader without it (the wristband columns are dropped). A processed cache built without the option is rebuilt the first time a loader asks for the wristband.

### Coverage

All 14 participants have a heart rate file, and none is unusable. The recordings are not continuous: each file has 5 to 18 breaks longer than a minute, 9 to 101 hours in total. Rows are the 5-minute marks of the glucose grid:

| Participant | Rows | Rows with `hr_bpm` | Share |
|---|---|---|---|
| 001 | 2,599 | 2,098 | 81% |
| 002 | 2,287 | 2,049 | 90% |
| 003 | 2,314 | 1,400 | 61% |
| 004 | 2,257 | 1,454 | 64% |
| 005 | 2,572 | 2,407 | 94% |
| 006 | 2,847 | 1,644 | 58% |
| 007 | 2,286 | 2,146 | 94% |
| 008 | 2,564 | 2,208 | 86% |
| 009 | 2,307 | 2,099 | 91% |
| 010 | 2,280 | 2,163 | 95% |
| 011 | 2,856 | 2,170 | 76% |
| 012 | 2,205 | 1,972 | 89% |
| 013 | 1,979 | 1,883 | 95% |
| 014 | 2,240 | 1,559 | 70% |
| All | 33,593 | 27,252 | 81% |

### The wristband clock against the Dexcom clock

The glucose times come from the Dexcom export and the wristband times from the E4 files. Neither the PhysioNet page nor Bent et al. 2021 says which clock or time zone the wristband times are in, or how the two devices were aligned. No event is recorded by both devices, so the clocks can only be compared indirectly. Checked on the v1.1.3 files in December 2026:

- **Start of the recordings.** A Dexcom G6 gives its first reading 2 hours after it is started. For 11 of the 14 participants the wristband's first sample is 1.0 to 2.3 hours before the first glucose reading, as expected if both devices were started at the same visit. The other three: 003 (wristband starts 7.3 hours after the first reading), 005 (4 minutes after) and 014 (30.1 hours after).
- **End of the recordings.** For 8 participants (001, 003, 006, 007, 008, 009, 010, 012) the last wristband sample is within 1 hour of the last glucose reading, for 5 of them within 6 minutes. For 002, 004, 005, 011 and 014 the wristband runs 1.9 to 4.8 hours longer, and for 013 36.7 hours longer.
- **Time of day.** For every participant the five hours with the lowest mean heart rate start between 00:00 and 04:00 on the wristband clock. Only 46 of the 1,300 food-log entries fall in a participant's five hours (none for 6 participants, at most 19 of 152, for 012). Glucose peaks 35 to 70 minutes after logged meals of 20 g or more for every participant, so the Dexcom clock agrees with the food log. A wristband clock on UTC would be 4 or 5 hours ahead of local time at Duke (North Carolina).

Result: no participant's clocks disagree, and no wristband data is excluded or shifted. The limits of the check:

- 12 participants have a start or an end that matches. 005 and 014 have neither, so for them only the time of day supports the clock.
- A difference of less than about an hour would not show in any of these checks. `hr_bpm` is good for relating heart rate to glucose over tens of minutes. Do not use it to time events to the minute.
- The source shifted the dates, so it is not known whether a daylight-saving change falls inside a recording. The checks say nothing about one.

## Not loaded yet

- **Accelerometer** (`ACC_0NN.csv`, 32 samples per second, 11.8 GB for the 14 participants): the second part of [#269](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/269).
- **Other wristband signals**: skin conductance (`EDA_0NN.csv`), skin temperature (`TEMP_0NN.csv`), time between heartbeats (`IBI_0NN.csv`) and the raw pulse signal (`BVP_0NN.csv`). They have no column in the schema yet.
- **Food log**: only carbohydrates are read. Calories, sugar, protein, fat and fibre are in the log.
- **Exercise events**: `Dexcom_014.csv` has two (`Event Type` `Exercise`). No other participant has any.

## Participants 015 and 016 are excluded

The loader leaves out participants 015 and 016 entirely, and does not download their files. In v1.1.3 it is not clear which food log belongs to which of them:

| Participant | Glucose (`Dexcom_0NN.csv`) | Food log (`Food_Log_0NN.csv`) | Food-log entries inside the glucose recording |
|---|---|---|---|
| 001–014 | — | same days as glucose | 95–100% |
| 015 | 19–27 July 2020 | 5–13 July 2020 | 0% |
| 016 | 16–24 July 2020 | 16–23 July 2020 | 93% |

- **015's food log** ends six days before their glucose recording starts. No glucose recording in the dataset covers its dates.
- **016's food log** has plausible dates, but it may not be 016's. In v1.1.0, the first release with food logs, `Food_Log_015.csv` was dated 16–24 July (016's recording) and `Food_Log_016.csv` 20–27 July (inside 015's). The two logs may be filed under each other's numbers. v1.1.3 then moved both ("Updated misaligned food log dates in version 1.1.3").

Why exclude instead of fixing:

- Any fix, such as swapping the two logs or restoring their v1.1.0 dates, assumes how the error happened. The source doesn't say, and its page lists no known limitations.
- If the glucose files rather than the food logs are misfiled, `sex` and `hba1c_pct` would also be wrong for these two participants.
- Data included under a wrong assumption would mislead every analysis that uses it. Leaving out 2 of 16 participants loses data but misleads none.

We reported this to the dataset's authors in December 2026. When PhysioNet publishes a new version, check these two participants again before moving the loader to it, and update or remove this exclusion (`EXCLUDED_PARTICIPANTS` in `data_cleaner.py`).

## Participant 011's breakfast on 2020-04-14 may be logged wrong

The loader keeps this entry exactly as logged. Check it before you use `carbohydrate_g` or `cob` for `big_11` on that morning.

`Food_Log_011.csv` has three items at 08:00 on 2020-04-14, which the loader adds up to 463 g of carbohydrate on that mark:

| Item (as logged) | Amount | Carbohydrate |
|---|---|---|
| Sausage Biscuit | 3.0 (no unit) | 100 g |
| (Pillsbury) Cinammon Rolls | 24.0 ounce | 363 g |
| Diet Mountain Dew | 8.0 ounce | 0 g |

The glucose rise after it is small for 463 g of carbohydrate:

- 107 mg/dL (5.9 mmol/L) just before 08:00
- a peak of 146 mg/dL (8.1 mmol/L) at 09:20, a rise of 39 mg/dL (2.2 mmol/L)
- back to 107 mg/dL by 10:15

This suggests a logging error, such as the wrong amount of cinnamon rolls (24 oz is logged as 2,245 kcal), or a meal logged at the wrong time: glucose rises again to 129 mg/dL (7.2 mmol/L) at 11:40, and no food is logged between 08:00 and 15:00. The source doesn't say which, so the loader does not change the entry.

## Citation

Cho P, Kim J, Bent B, Dunn J. *BIG IDEAs Lab Glycemic Variability and Wearable Device Data* (version 1.1.3). PhysioNet. https://doi.org/10.13026/aw6y-fc44. https://physionet.org/content/big-ideas-glycemic-wearable/1.1.3/

Bent B, Cho PJ, Henriquez M, et al. *Engineering digital biomarkers of interstitial glucose from noninvasive smartwatches.* npj Digit Med 4, 89 (2021). https://doi.org/10.1038/s41746-021-00465-w
