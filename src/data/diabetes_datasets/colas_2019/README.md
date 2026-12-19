# Colás 2019 Dataset

## Overview

Short CGM recordings from a study of whether glucose variability predicts type 2 diabetes in patients at risk.

- **Participants**: 208 outpatients aged 29–88 with essential hypertension and no prior diabetes diagnosis. 17 were diagnosed with type 2 diabetes during follow-up (median 33 months)
- **Duration**: 24 hours (17 participants) or 48 hours (191)
- **CGM**: Medtronic iPro, every 5 minutes
- **Other modalities**: none; no meals or insulin
- **License**: CC BY 4.0 (article and supporting information)

## Download Instructions

The loader downloads the archive from the journal the first time it runs (688 KB) and checks its SHA-256. To add it by hand, download [Supporting Information S1](https://doi.org/10.1371/journal.pone.0225817.s001) and unpack it into `cache/data/colas_2019/raw/`:

```
cache/data/colas_2019/raw/
    S1/
        case  1.csv      (two spaces in the name)
        ...
        case  208.csv
        clinical_data.txt
        readme.txt
```

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("colas_2019", use_cached=True)
data = loader.processed_data  # dict[patient_id, DataFrame]
```

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | 5-minute grid starting on a made-up date (see Notes) |
| patient_id | Case number: `case  12.csv` → `col_12` |
| bg_mM | Glucose (mmol/L), converted from mg/dL |
| age_years, sex, bmi, hba1c_pct | At inclusion. HbA1c is missing for 8 participants and BMI for 1 |
| diabetes_type | `no_diagnosis` for everyone, by the inclusion criterion |
| t2d_at_follow_up | Whether type 2 diabetes was diagnosed during follow-up (source column `T2DM`) |
| follow_up_days | Length of follow-up (days); missing for 12 participants |
| cob, carb_availability, iob, insulin_availability | Always NaN (no meals or insulin) |
| hour_sin, hour_cos | Time of day |

`t2d_at_follow_up` is an outcome that was unknown at the time of the recording. Don't use it as an input feature or as the participant's status.

## Notes

- The source gives the time of day but no date. Every recording starts on 2000-01-01, and the day advances when the clock goes back past midnight. Time of day is real; dates, weekdays and the order of participants in time are not.
- The participants were never classified as normoglycemic or prediabetic, so the loader does not derive a status from HbA1c or basal glucose.
- 659 glucose cells are blank in the source and stay missing.
- Clinical rows are matched to case files by position, as the source's readme describes. The row labels in `clinical_data.txt` skip 79 and run to 209, so matching by label would give every participant from case 79 on the wrong clinical data.
- Readings are assigned to the nearest 5-minute mark. In 26 recordings the interval between readings is irregular in places.
- The basal glucose value (`glycaemia`) has no canonical name and is not loaded.

## Citation

Colás A, Vigil L, Vargas B, Cuesta-Frau D, Varela M. *Detrended Fluctuation Analysis in the prediction of type 2 diabetes mellitus in patients at risk: Model optimization and comparison with other metrics.* PLoS ONE 14(12): e0225817 (2019). https://doi.org/10.1371/journal.pone.0225817
