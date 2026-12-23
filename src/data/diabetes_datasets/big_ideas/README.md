# BIG IDEAs Dataset

## Overview

CGM, food logs and wearable signals from adults at risk of prediabetes, collected by the BIG IDEAs Lab at Duke University.

- **Participants**: 16 adults aged 35–65 (9 female, 7 male), recruited with HbA1c 5.2–6.4%. The loader includes 14 (8 female, 6 male): 015 and 016 are excluded, see [Participants 015 and 016 are excluded](#participants-015-and-016-are-excluded)
- **Duration**: 8–10 days per participant
- **CGM**: Dexcom G6, every 5 minutes
- **Other modalities**: food logs. The project also has Empatica E4 wristband signals, which this loader does not download or read. There is no insulin data
- **License**: ODC-By 1.0

## Download Instructions

The loader downloads the files it needs from PhysioNet the first time it runs (29 files, about 2.2 MB) and checks their SHA-256. The full project is about 34 GB because of the wristband signals, so avoid downloading all of it.

To add the files by hand, get them from https://physionet.org/content/big-ideas-glycemic-wearable/1.1.3/ and keep this structure:

```
cache/data/big_ideas/raw/
    Demographics.csv
    001/
        Dexcom_001.csv
        Food_Log_001.csv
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

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | Timestamp on a 5-minute grid, date-shifted by the source |
| patient_id | Participant number: `001` → `big_1` |
| bg_mM | Glucose (mmol/L), converted from mg/dL |
| carbohydrate_g | Logged carbohydrates (g), 0 between meals |
| msg_type | `ANNOUNCE_MEAL` on rows with logged food, including items with 0 g |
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
