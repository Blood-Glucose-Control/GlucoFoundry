# Sugimoto 2025 Dataset

## Overview

CGM recordings from a study of CGM-derived indices for detecting decreased glucose handling. Also known as the Kuroda lab dataset, after the senior author.

- **Participants**: 64 adults without a previous diabetes diagnosis, from Kobe University Hospital
- **Duration**: 72 hours per participant
- **CGM**: Medtronic iPro, every 5 minutes
- **Other modalities**: none; no meals, insulin or demographics
- **License**: CC BY 4.0 (Zenodo record 15067145)

## Download Instructions

The loader downloads `CGM_data.csv` from Zenodo the first time it runs (201 KB) and checks its SHA-256. To add it by hand, get it from https://zenodo.org/records/15067145 and place it at `cache/data/sugimoto_2025/raw/CGM_data.csv`.

The authors' GitHub repository has an identical file but no licence, so use the Zenodo record as the source.

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("sugimoto_2025", use_cached=True)
data = loader.processed_data  # dict[patient_id, DataFrame]
```

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | 5-minute grid starting at a made-up time (see Notes) |
| patient_id | Participant number: `13` → `sug_13` |
| bg_mM | Glucose (mmol/L), converted from mg/dL |
| diabetes_type | `no_diagnosis` for everyone |
| hour_sin, hour_cos | Always NaN, because the time of day is unknown |
| cob, carb_availability, iob, insulin_availability | Always NaN (no meals or insulin) |

## Notes

- The source gives only the minutes since each recording started. Every recording is placed at 2000-01-01 00:00. **Neither the date nor the time of day is real**, so don't select nights or meal times by the clock, and don't derive time features from the index.
- The file doesn't state the glucose unit. The values range from 53 to 266, so they are mg/dL.
- The paper tested glucose tolerance and found some participants with impaired tolerance or type 2 diabetes. Those results are not released per participant (the Zenodo `SourceData.xlsx` has none), so the loader can't assign a more specific status.
- The paper uses Hall et al. 2018 (`hall_2018`) as its validation set. Don't count the two as independent cohorts.

## Citation

Sugimoto H, Hironaka K, Nakamura T, et al., Kuroda S. *Improved detection of decreased glucose handling capacities via continuous glucose monitoring-derived indices.* Commun Med 5, 103 (2025). https://doi.org/10.1038/s43856-025-00819-5

Data: https://doi.org/10.5281/zenodo.15067145
