# Hall 2018 Dataset

## Overview

CGM recordings from the "Glucotypes" study, which looked for glucose dysregulation in people without a diabetes diagnosis.

- **Participants**: 57 adults aged 25–76 without a prior diabetes diagnosis. The study's screening tests (HbA1c, fasting glucose, OGTT) classified 38 as normoglycemic, 14 as prediabetic and 5 as type 2 diabetic
- **Duration**: the released readings cover about 5.5–8.2 days per participant
- **CGM**: Dexcom G4, every 5 minutes
- **Other modalities**: none; no meals or insulin
- **License**: CC BY 4.0 (article and supporting information)

## Download Instructions

The loader downloads both files from the journal the first time it runs, and checks their SHA-256. To add them by hand, download them from the paper's [Supporting Information](https://doi.org/10.1371/journal.pbio.2005143) and rename them as shown:

| File in `cache/data/hall_2018/raw/` | Source |
|-------------------------------------|--------|
| `pbio.2005143.s010.tsv.gz` | [S1 Data](https://doi.org/10.1371/journal.pbio.2005143.s010), CGM readings |
| `pbio.2005143.s014.db` | [S5 Data](https://doi.org/10.1371/journal.pbio.2005143.s014), clinical table (SQLite) |

Use these files and not third-party copies of the dataset.

## Usage

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("hall_2018", use_cached=True)
data = loader.processed_data  # dict[patient_id, DataFrame]
```

## Output Columns

| Column | Description |
|--------|-------------|
| datetime (index) | Local time (`DisplayTime`) on a 5-minute grid |
| patient_id | All digits of the source ID: `2133-001` → `hal_2133001`, `1636-69-001` → `hal_163669001` |
| bg_mM | Glucose (mmol/L), converted from mg/dL |
| age_years, bmi, hba1c_pct | From the clinical table; HbA1c is missing for 2 participants |
| diabetes_type | The study's `diagnosis`: `non-diabetic` → `normoglycemic`, `pre-diabetic` → `prediabetes`, `diabetic` → `t2d` |
| cob, carb_availability, iob, insulin_availability | Always NaN (no meals or insulin) |
| hour_sin, hour_cos | Time of day |

`diabetes_type` appears in `patient_demographics` with the canonical values. The per-row column keeps the source's label.

## Notes

- Nine readings are the text `Low` (below the sensor's 40 mg/dL range). They become missing values, so the lowest glucose in this dataset is slightly underrepresented.
- Readings are assigned to the nearest 5-minute mark. Where two fall on the same mark (71 cases) they are averaged.
- Some participants have more than one recording, up to 14 months apart. They stay in one series with missing glucose between recordings, so split on gaps before windowing.
- `InternalTime` is not used, because the receiver's own clock is wrong for some participants.
- The source has no sex or ethnicity. Its other clinical fields (fasting glucose, OGTT, SSPG, lipids) have no canonical name and are not loaded.
- Sugimoto et al. 2025 uses this dataset for validation. Don't count the two as independent cohorts.

## Citation

Hall H, Perelman D, Breschi A, Limcaoco P, Kellogg R, McLaughlin T, Snyder M. *Glucotypes reveal new patterns of glucose dysregulation.* PLoS Biol 16(7): e2005143 (2018). https://doi.org/10.1371/journal.pbio.2005143
