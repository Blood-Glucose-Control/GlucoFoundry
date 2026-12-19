# CGMacros Dataset

## Overview

CGMacros pairs CGM data with Fitbit activity and logged meals (macronutrients and photos) for personalized nutrition research.

- **Participants**: 45 adults (15 normal, 16 prediabetes, 14 type 2 diabetes); no type 1 diabetes and no insulin data
- **Duration**: ~10 days per participant
- **CGM**: Dexcom G6 Pro (5-minute) and FreeStyle Libre Pro (15-minute), worn together
- **License**: CC BY-NC-SA 4.0

## Download Instructions

1. Download the ZIP from https://physionet.org/content/cgmacros/1.0.0/
2. Extract to `cache/data/cgmacros/raw/`

Expected structure:
```
cache/data/cgmacros/raw/
    CGMacros/
        CGMacros-001/
            CGMacros-001.csv
            photos/
        ...
        CGMacros-049/
        bio.csv
```

Participant numbers run to 049 with gaps (024, 025, 037 and 040 are missing).

## Data Files

| File | Description |
|------|-------------|
| CGMacros-XXX.csv | Per-minute CGM (both sensors), Fitbit and meal log, one per participant |
| photos/ | Meal photos, referenced by the `Image path` column |
| bio.csv | Demographics and lab values, one row per participant (see [Demographics](#demographics)) |

## Usage

```python
from src.data.diabetes_datasets import CGMacrosDataLoader

# Load with default settings
loader = CGMacrosDataLoader(use_cached=True)

# Access data
print(f"Patients: {loader.num_patients}")
data = loader.processed_data  # dict[patient_id, DataFrame]

# Load fresh (ignore cache)
loader = CGMacrosDataLoader(use_cached=False)
```

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | Timestamp (5-min intervals) |
| patient_id | Patient ID (`CGMacros-001` → `cgm_1`) |
| bg_mM | Blood glucose (mmol/L), from Dexcom |
| bg_mgdL_dexcom, bg_mgdL_libre | Both sensors (mg/dL): the real reading taken in each 5-min bin, else NaN |
| carbohydrate_g | Meal carbs (g), 0 outside meals |
| msg_type | `ANNOUNCE_MEAL` on meal rows |
| meal_type | breakfast / lunch / dinner / snack |
| meal_calories, protein_g, fat_g, fiber_g | Meal macros (meal rows only) |
| amount_consumed | Raw value; scale is inconsistent (0.75, 100, 300...) |
| image_path | Meal photo path, relative to the participant folder (`;`-separated in the rare bin with two meals) |
| unlabeled_image_paths | Photos with no meal label, on the row where they were taken (usually leftovers; sometimes a drink or unlogged food), `;`-separated if more than one |
| hr_bpm | Heart rate |
| calories, step_count, mets, activity_intensity | Fitbit activity; which ones exist varies by participant |
| cob, iob | Carbs/insulin on board; iob is always NaN (no insulin data) |
| age_years, sex, bmi, hba1c_pct, ethnicity, diabetes_type | Demographics, constant per participant (see [Demographics](#demographics)) |

## Demographics

| `bio.csv` column | Output column | Notes |
|------------------|---------------|-------|
| `Age` | age_years | 18–69 |
| `Gender` | sex | `M` / `F` |
| `BMI` | bmi | kg/m² |
| `A1c PDL (Lab)` | hba1c_pct | %. The data dictionary says mmol/mol, but the values (4.6–8.5) are percentages |
| `Self-identify` | ethnicity | As reported. `African American` and `Black, African American` are separate labels in the source |
| (derived) | diabetes_type | From HbA1c, see below |

The source has no diabetes-status column. It defines its groups by HbA1c (Das et
al. 2025), and the loader applies the same rule: below 5.7% is `normoglycemic`
(15 participants), 5.7–6.4% is `prediabetes` (16) and above 6.4% is `t2d` (14).

## Notes

- The raw CSVs have both sensors linearly interpolated to 1 minute. The loader recovers the real readings (where the interpolated line bends) and drops the interpolated values. Dexcom fills ~90% of rows, Libre ~33% (it reads every 15 min). Most empty Dexcom rows are where only Libre was recording, before Dexcom started or after it ended. The two sensors read at different times.
- Timestamps are date-shifted by the dataset authors for privacy.

## Citation

Das A, et al. *CGMacros: a pilot scientific dataset for personalized nutrition and diet monitoring.* Sci Data 12, 1557 (2025). doi:10.1038/s41597-025-05851-7

Data: *CGMacros: a scientific dataset for personalized nutrition and diet monitoring* (version 1.0.0). PhysioNet. doi:10.13026/3z8q-x658. https://physionet.org/content/cgmacros/1.0.0/
