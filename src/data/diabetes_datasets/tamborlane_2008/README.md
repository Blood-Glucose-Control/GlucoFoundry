# Tamborlane 2008 (JDRF CGM RCT) Dataset

## Overview

The JDRF Continuous Glucose Monitoring randomized trial studied continuous glucose monitoring with intensive treatment of type 1 diabetes. The loader uses the CGM tables only.

- **Participants**: 451 people with type 1 diabetes, age 8 and older (322 in the 7-10% HbA1c cohort, 129 in the <7% HbA1c cohort)
- **Duration**: 6 months
- **CGM**: FreeStyle Navigator, DexCom SEVEN and Medtronic Paradigm sensors
- **Insulin/carbs**: Not used by the loader (CGM-only output)
- **License**: No named license; use is governed by the Jaeb public-dataset terms of use accepted at download (study-specific attribution required, data provided without warranty). See https://public.jaeb.org/dataset/563.

## Download Instructions

1. Open https://public.jaeb.org/datasets/diabetes and download "JDRF Continuous Glucose Monitoring (JDRF CGM RCT)" (`RT_CGM_Randomized_Clinical_Trial.zip`). You must enter your name, email, institution and planned use, and accept the terms. The dataset is also listed at https://github.com/IrinaStatsLab/Awesome-CGM/wiki/Tamborlane-(2008).
2. Extract the archive into `cache/data/tamborlane_2008/raw/`.

Expected structure:
```
cache/data/tamborlane_2008/raw/
    RT-CGM Randomized Clinical Trial/
        DataTables/
            tblADataRTCGM_Blind_Baseline.csv
            tblADataRTCGM_Blind_ControlGroup.csv
            tblADataRTCGM_Unblinded_ControlGroup_1.csv ... _5.csv
            tblADataRTCGM_Unblinded_RTCGMGroup_1.csv ... _12.csv
            ...            (other tables, not read)
```

The loader searches `raw/` recursively for CSV files whose names contain `DataRTCGM` and concatenates them, so the folder names above are not significant.

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("tamborlane_2008", use_cached=True)
print(f"Patients: {loader.num_patients}")
data = loader.processed_data  # dict[patient_id, DataFrame]
```

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | Clock-aligned 5-minute bins from `DeviceDtTm`; bins without a reading are NaN |
| patient_id | `tam_<PtID>` (e.g. `tam_100`) |
| record_id | Raw `RecID` (first reading in the bin) |
| DeviceDtTm | Original device timestamp, passed through unchanged |
| bg_mg_dl | Glucose (mg/dL), the bin mean |
| bg_mM | Glucose (mmol/L), `bg_mg_dl / 18.01559` without rounding |
| msg_type | Always `cgm` |
| cob, carb_availability, iob, insulin_availability | Always NaN (no carb or insulin data) |
| hour_sin, hour_cos | Cyclic time-of-day features |
| glucose_roc | Change in `bg_mM` from the previous row |
| glucose_1h_mean, glucose_1h_std, glucose_3h_mean, glucose_3h_std | Centered rolling mean/std of `bg_mM` |
| glucose_cv | `glucose_1h_std / glucose_1h_mean` |
| in_range, below_range, above_range | 0/1 flags for 3.9-10.0 mmol/L, below and above; missing where glucose is unobserved |
| hypo_mild, hypo_severe, hyper_mild, hyper_severe | Non-overlapping 0/1 flags for 3.0 to < 3.9, < 3.0, > 10.0 to 13.9 and > 13.9 mmol/L (mild + severe = below_range / above_range); missing where glucose is unobserved |
| hour, day_of_week, is_weekend, time_of_day | Calendar features; `time_of_day` is night / morning / afternoon / evening |

The columns from `glucose_roc` onward come from CGM feature extraction, which `get_loader` always enables. Passing `keep_columns` limits the output to those columns plus `patient_id` and `bg_mM`.

## Notes

- Timestamps come from `DeviceDtTm`, the single device-time column in the public release files. Its fractional-second precision differs between files, so it is parsed per value. Readings are rounded to clock-aligned 5-minute bins (readings sharing a bin are averaged), so device-clock drift does not drop readings, real gaps stay as empty bins, and the time-of-day and calendar features follow device time.
- If raw files mix native mmol/L and mg/dL readings, native values are kept and only missing ones are converted.
- Readings that are missing, zero, or outside 20-600 mg/dL (inclusive, compared after exact conversion to mmol/L) are dropped.

## Citation

Tamborlane et al. 2008. Continuous Glucose Monitoring and Intensive Treatment of Type 1 Diabetes. N Engl J Med. 2008;359(14):1464-1476. doi:10.1056/NEJMoa0805017. Dataset page: https://github.com/IrinaStatsLab/Awesome-CGM/wiki/Tamborlane-(2008). Follow the attribution example in the dataset's ReadMe.
