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
- The food logs of participants 015 and 016 don't match their glucose, so the loader ignores both logs and these participants' carbohydrates are unknown. Their glucose is loaded as published.
    - 015's food log is dated 5–13 July 2020, but their glucose covers 19–27 July. Their wristband heart rate doesn't settle the dates: it covers 5–7 July and 19–25 July.
    - Moving 015's log forward 14 days fits the calendar but not the glucose: the average change 30–60 minutes after meals with at least 20 g of carbohydrate is −0.1 mg/dL, against +8 to +36 for participants 001–014. Moved 11 days onto 016's glucose, the same log gives +23.
    - 016's own log, as published, gives −1.2 mg/dL.
    - The files look mixed up, but it is not known whether the food logs or the glucose files are misplaced. If it is the glucose files, `sex` and `hba1c_pct` are also wrong for these two participants.
- Participant 003's food log has no header and fewer columns. Its columns were identified from foods that also appear in other logs.
- The project description mentions OGTT data, which was not released.

## Citation

Cho P, Kim J, Bent B, Dunn J. *BIG IDEAs Lab Glycemic Variability and Wearable Device Data* (version 1.1.3). PhysioNet. https://doi.org/10.13026/aw6y-fc44. https://physionet.org/content/big-ideas-glycemic-wearable/1.1.3/

Bent B, Cho PJ, Henriquez M, et al. *Engineering digital biomarkers of interstitial glucose from noninvasive smartwatches.* npj Digit Med 4, 89 (2021). https://doi.org/10.1038/s41746-021-00465-w
