# BUT CGM Dataset

## Overview

CGM recordings from the Brno University of Technology Continuous Glycaemia, ECG, Activity and Food Intake Database.

- **Participants**: 60 healthy, mostly physically active adults aged 19–45. 58 of them have CGM data, in 63 recordings
- **Duration**: about 10 days per recording
- **CGM**: Dexcom G7, every 5 minutes
- **Other modalities**: the project also has meals, heart rate, steps, activities, sleep, ECG and accelerometry, which this loader does not download or read. There is no insulin data
- **License**: CC BY 4.0

## Download Instructions

The loader downloads the files it needs from PhysioNet the first time it runs (64 files, about 4.4 MB) and checks their SHA-256. The full project is about 60 GB because of the ECG and accelerometer signals, so avoid downloading all of it.

To add the files by hand, get them from https://physionet.org/content/but-cgm/1.0.0/ and keep this structure:

```
cache/data/but_cgm/raw/
    subject-info.csv
    101001/
        101001_CGM.csv
    ...
```

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("but_cgm", use_cached=True)
data = loader.processed_data  # dict[patient_id, DataFrame]
```

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | Timestamp on a 5-minute grid, date-shifted by the source (see Notes) |
| patient_id | Participant, not record: records `154001`–`154004` → `but_154` |
| bg_mM | Glucose (mmol/L), as provided |
| age_years, sex, bmi | From `subject-info.csv` |
| diabetes_type | `no_diagnosis` for everyone. The study recruited healthy volunteers and did no glycemic testing |
| cob, carb_availability, iob, insulin_availability | Always NaN (meals are not loaded; no insulin data) |
| hour_sin, hour_cos | Time of day |

## Notes

- The files don't state the glucose unit. The values range from 2.2 to 17.0, so they are mmol/L and are not converted.
- The first three digits of a record ID are the participant and the last three the session. Participants 154 (4 sessions) and 155 (3 sessions) were recorded repeatedly. Their sessions form one series, with missing glucose for the weeks in between, so that one person can't end up in both the training and test sets.
- Records `150001` and `158001` have no CGM file, so those participants are not in the output.
- The source shifts dates into the years 2100–2199 by whole weeks. Clock time and day of week are real.
- Readings are assigned to the nearest 5-minute mark, and averaged where two fall on the same mark.

## Citation

Šaclová L, Nemcova A, Goldschmidt T, et al. *Brno University of Technology Continuous Glycaemia, ECG, Activity and Food Intake Database (BUT CGM)* (version 1.0.0). PhysioNet. https://doi.org/10.13026/hv8f-3w60. https://physionet.org/content/but-cgm/1.0.0/
