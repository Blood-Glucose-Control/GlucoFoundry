!!! warning "Under Construction"
    This documentation is currently under active development and subject to change.
    Some sections may be incomplete or missing.

# Data Documentation

## Overview
This document describes the data sources and the standardized format that the
GlucoFoundry data pipeline produces for glucose time-series modeling.

## Historical Context
Our benchmark pipeline was originally built on the Kaggle Bristol Type 1 Diabetes Dataset, which has influenced some of our naming conventions and data structures. This historical context helps explain certain design decisions:

- Column naming convention: The `-0:00` suffix in column names (e.g., `bg-0:00`) indicates current time measurements. While we could use `+1:00` for future measurements, this is not currently utilized in our pipeline.
- Time intervals: The Kaggle dataset combines data from different types of continuous glucose monitors (CGMs):
  - Dexcom users: 5-minute intervals
  - Libre users: 15-minute intervals
- The `time` column was originally used to distinguish between these different interval types in the Kaggle dataset

## Important Implementation Notes
- The `datetime` column serves as the index for data manipulation
- While models focus on row relationships rather than timestamps, maintaining consistent intervals is crucial
- Missing data must be either filled or imputed to ensure data quality
- These requirements apply across all supported datasets

## Glucose units

Store `bg_mM` in mmol/L without rounding. For glucose, the
[NIST molar mass](https://webbook.nist.gov/cgi/cbook.cgi?ID=C50997) of
180.1559 g/mol gives 18.01559 mg/dL per mmol/L. Use
`src.utils.unit.mg_dl_to_mmol_l(values)` to divide by that factor and
`mmol_l_to_mg_dl(values)` to multiply. Pass a scalar, array or Series (select
the column first), and leave native mmol/L unchanged. Round only for display.

Physical conversion does not define event labels. The conventional pairs
54 mg/dL and 3.0 mmol/L, and 70 mg/dL and 3.9 mmol/L, are not equal:
54 and 70 convert to approximately 2.997404 and 3.885524 mmol/L. Nocturnal
alarm and Brier observations use strict `<` in mmol/L (default 3.9), over
any step in an episode and per step, respectively. Equality is excluded;
`<=` would include it. Do not substitute an mg/dL cutoff for an mmol/L cutoff.

CGM-JEPA retains its existing adapter convention: multiply DataFrame mmol/L
by 18.018 for the mg/dL array interface and divide predictions by 18.018.
This preserves model compatibility; the pretrained checkpoint's dependence
on that exact factor has not been established. Do not use it for ingestion.

## Supported Datasets

The pipeline ships loaders for the datasets registered in
`src/data/dataset_configs.py`. Resolve the current list at runtime:

```python
from src.data.dataset_configs import list_available_datasets

list_available_datasets()
# ['aleppo_2017', 'big_ideas', 'brown_2019', 'but_cgm', 'cgmacros',
#  'colas_2019', 'hall_2018', 'lynch_2022', 'metabonet', 'shah_2019',
#  'sugimoto_2025', 'tamborlane_2008']
```

For the cohorts without type 1 diabetes (type 2, prediabetes and no diabetes),
including ones not loaded yet, see the [Dataset Catalog](dataset-catalog.md).

## Data Format Standardization

All datasets are transformed into a standardized format for our benchmark pipeline. The following sections detail the required columns and dataset-specific features.

### Core Columns (Required for All Datasets)

| Column     | Type                   | Description                                 | Source                    | Required?    |
| ---------- | ---------------------- | ------------------------------------------- | ------------------------- | ------------ |
| `datetime` | `pd.Timestamp` (INDEX) | Primary timestamp for data manipulation     | Created during processing | **Required** |
| `patient_id`    | `str`                  | Patient identifier                          | Original dataset          | **Required** |
| `bg_mM`    | `float`                | Blood glucose measurement in mmol/L         | Original dataset          | **Required** |

### Optional Columns (Enhance Features but Don't Block Processing)

| Column                | Type    | Description                                       | Source           | Notes                    |
| --------------------- | ------- | ------------------------------------------------- | ---------------- | ------------------------ |
| `dose_units`          | `float` | Insulin dose in units                             | Original dataset | Enables IOB calculation  |
| `carbohydrate_g`      | `float` | Carbohydrate intake in grams                      | Original dataset | Enables COB calculation  |
| `msg_type`            | `str`   | Message type indicator ('ANNOUNCE_MEAL' or empty) | Derived          | -                        |
| `rate`                | `float` | Basal insulin rate in U/hr                        | Original dataset | Enables basal rollover   |
| `basal_duration_mins` | `float` | Duration of a basal rate in minutes               | Original dataset | Used with `rate`         |

Use these canonical names. The preprocessing pipeline rejects legacy names
such as `food_g`.

### Derived Physiological Features

These columns are computed by the preprocessing pipeline. If the source column is missing or all NaN, these will be set to NaN.

| Column                 | Type    | Description                              | Source                        |
| ---------------------- | ------- | ---------------------------------------- | ----------------------------- |
| `cob`                  | `float` | Carbohydrates on board in grams          | Derived from `carbohydrate_g` |
| `carb_availability`    | `float` | Carbohydrates in the second gut compartment, in grams (Hovorka model only) | Derived from `carbohydrate_g` |
| `iob`                  | `float` | Insulin on board in units                | Derived from `dose_units`     |
| `insulin_availability` | `float` | Insulin in plasma (Hovorka model only)   | Derived from `dose_units`     |

!!! note "CGM-Only Datasets"
    CGM-only datasets (e.g., some Type 2 diabetes patients, pre-training scenarios) are supported. The pipeline will skip COB/IOB calculations and set those features to NaN if the source columns are missing.

### Activation Models for IOB and COB

An activation model turns each dose or meal into a curve of how much is still
on board. `preprocessing_pipeline` and `create_physiological_features` take
`insulin_model` and `carb_model`; the two feature functions,
`create_iob_and_ins_availability_cols` and
`create_cob_and_carb_availability_cols`, take `model`. The default for both is
`hovorka`, and every dataset loader uses it. An unknown name or a parameter the
model does not take raises `ValueError`.

```python
from src.data.physiological.carb_model.carb_model import CarbActivationModel
from src.data.physiological.insulin_model.insulin_model import InsulinActivationModel
from src.data.preprocessing.pipeline import preprocessing_pipeline

# The default: Hovorka for insulin and carbohydrate
processed = preprocessing_pipeline(patient_id, df)

# A named preset, or explicit parameters in minutes
loop = InsulinActivationModel("exponential", preset="loop_rapid_acting_adult")
custom = InsulinActivationModel("exponential", peak_min=60, dia_min=330)
meals = CarbActivationModel("piecewise_linear", absorption_min=180, delay_min=10)
processed = preprocessing_pipeline(patient_id, df, insulin_model=loop, carb_model=meals)
```

Insulin models (`src/data/physiological/insulin_model/`):

| Model | Parameters | Source |
| ----- | ---------- | ------ |
| `hovorka` (default) | None. `TMAX = 55` min, `KE = 0.138` per min. | Hovorka 2004 compartment model, solved exactly. A dose is followed until less than 1% is on board (373 minutes). |
| `bilinear` | `dia_min` (default 180, at least 180). | OpenAPS oref0 `iobCalcBilinear`: activity rises in a line to its peak and falls in a line to the end, 75 and 180 minutes at a 3-hour DIA; other DIAs stretch the curve. IOB is oref0's two quadratics, not the exact integral of that triangle (they differ by up to 0.028 of the dose). |
| `exponential` | `preset`, or `peak_min` and `dia_min` (`dia_min > 2 * peak_min`); `delay_min` (default 0). | The exponential curve of Loop and OpenAPS (oref0 `iobCalcExponential`, LoopKit `ExponentialInsulinModel`). |
| `walsh` | `dia_min`: 180, 240, 300 or 360; `delay_min` (default 0). | Fourth-order polynomial fits of John Walsh's IOB curves, from LoopKit `WalshInsulinModel` and GlucoDyn. |

Exponential presets, in minutes:

| `preset` | Peak | DIA | Delay | Source |
| -------- | ---- | --- | ----- | ------ |
| `openaps_rapid_acting` | 75 | 300 | 0 | oref0 `rapid-acting` curve (Novolog, Novorapid, Humalog, Apidra) |
| `openaps_ultra_rapid` | 55 | 300 | 0 | oref0 `ultra-rapid` curve (Fiasp) |
| `loop_rapid_acting_adult` | 75 | 360 | 10 | LoopKit `rapidActingAdult` |
| `loop_rapid_acting_child` | 65 | 360 | 10 | LoopKit `rapidActingChild` |
| `loop_fiasp` | 55 | 360 | 10 | LoopKit `fiasp` |
| `loop_lyumjev` | 55 | 360 | 10 | LoopKit `lyumjev` |
| `loop_afrezza` | 29 | 300 | 10 | LoopKit `afrezza` |

There is no `loop_openaps` model: Loop and OpenAPS use the same exponential
formula and differ only in these parameters, so each is a preset of
`exponential`. `delay_min` keeps the dose fully on board before the curve
starts, as Loop does; the peak then falls `delay_min + peak_min` after the dose.
The formulas, the numbers and links to the sources at a fixed commit are in
`src/data/physiological/insulin_model/curves.py`.

Things to know when choosing a model:

- `insulin_availability` is plasma insulin, which only the Hovorka model has.
  With `bilinear`, `exponential` or `walsh` the column is NaN.
- The curve models end exactly at the DIA (plus the delay). In every kernel
  `activity[t] = iob[t-1] - iob[t]`, and the activity of a curve model adds up
  to the whole dose.
- The bilinear and Walsh curves are used as their sources give them. They are
  not exact at the ends: the Walsh fits start between 0.993 and 0.9995 of the
  dose and still hold 0.1% to 0.7% when they are cut to 0 at the DIA, and the
  bilinear IOB reaches 0 about 5 minutes before a 3-hour DIA. The 5- and 6-hour
  Walsh fits also rise in their first 10 minutes, by up to 0.0025 of the dose.
  Activity is never negative, so it is 0 while IOB rises and the kernel's
  activity adds up to as much as 1.0025 instead of 1.
- The Walsh fits exist for four DIAs only. Loop also scales them to other DIAs;
  that is not implemented. Loop's Walsh model waits 10 minutes before the curve
  starts and GlucoDyn's does not; pass `delay_min=10` for Loop's.
- These curves are for rapid-acting insulin. `dose_units` holds bolus and
  rolled-over pump basal; long-acting basal injections need another curve.

Carbohydrate models (`src/data/physiological/carb_model/`):

| Model | Parameters | Source |
| ----- | ---------- | ------ |
| `hovorka` (default) | None. `CARB_TMAX = 40` min, 80% absorbed. | Two gut compartments, solved exactly. A meal is followed until less than 1% is on board (266 minutes). |
| `linear` | `absorption_min`; `delay_min` (default 0). | Constant absorption rate. LoopAlgorithm `LinearAbsorption`. |
| `piecewise_linear` | `absorption_min`; `delay_min` (default 0). | The rate rises until 15% of the absorption time, holds until 50% and falls to 0. LoopAlgorithm `PiecewiseLinearAbsorption`. |
| `parabolic` | `absorption_min`; `delay_min` (default 0). | The rate rises to its peak at half the absorption time and falls to 0. GlucoDyn `cob`, and LoopKit 3.0 `ParabolicAbsorption`. |

The curves need an absorption time, because the sources tie it to the meal:
Loop uses 180 minutes when an entry has none, plus a 10-minute delay, and
GlucoDyn uses 90, 180 and 240 minutes for high-, medium- and low-GI
carbohydrate. One absorption time applies to every meal in the data. The
formulas and links are in `src/data/physiological/carb_model/curves.py`.

- `hovorka` counts 80% of a meal, so COB starts at 0.8 of its grams. The curves
  count the whole meal, so their COB starts at 1.0 of it.
- `carb_availability` is the Hovorka model's second gut compartment. With the
  curves the column is NaN.
- Loop also adapts absorption to the glucose it observes, and OpenAPS works
  that way only. Neither is a fixed curve, so neither is offered here.

A dataset loader keeps the defaults; see
[Activation models and the processed cache](../../cache-system.md#activation-models-and-the-processed-cache)
before giving a loader a model option.

### Optional Activity Metrics
These columns are included when the source records them:

| Column       | Type    | Description                              |
| ------------ | ------- | ---------------------------------------- |
| `calories`   | `float` | Calories burned                          |
| `step_count` | `float` | Number of steps taken                    |
| `hr_bpm`     | `float` | Heart rate in beats per minute           |
| `activity`   | `float` | Activity measure, as provided by source  |

### Dataset-Specific Features

Each dataset documents its additional columns in the "Output Columns" section
of its README (`src/data/diabetes_datasets/<name>/README.md`).

### Patient Demographics

Demographic fields use a shared, canonical vocabulary defined in
`src/data/demographics.py`. Each field declares a `kind` (categorical or
continuous) and a `temporality`:

- **Static** fields (one value per patient) are summarized by
  `DatasetBase.patient_demographics`: a `patient_id`-indexed table with one
  column per field the dataset provides.
- **Time-varying** fields (for example a mid-study pump or CGM switch, or
  repeated HbA1c measurements) are summarized by `DatasetBase.patient_attributes`:
  a long table with columns `patient_id`, `field`, `value`, `valid_from`
  (inclusive) and `valid_to` (exclusive; `NaT` means until the end of record).

Both tables are derived from per-row columns after `load_data()`, built on
first access, and cached on the loader. When the data was loaded from the
processed cache, they are also saved as Parquet inside the
[processed snapshot](../../cache-system.md#processed-snapshots) they were built
from (`snapshots/<id>/patient_tables/`) and read back on later loads instead of
being rebuilt. Reprocessing publishes a new snapshot without tables, so they
are rebuilt from the new data, and a concurrent load reads either the old or
the new data, never a mix. A
loader exposes demographics by naming per-row columns with the canonical field
names, or by setting `DEMOGRAPHIC_COLUMN_MAP` to map raw column names onto
canonical ones.
Datasets without demographics return empty tables.

Categorical values are stored as string labels. Fields with a declared
vocabulary (`sex`, `diabetes_type`, `insulin_modality`) accept only its values,
and building the tables raises a `ValueError` for anything else. A loader
translates raw codes with `DEMOGRAPHIC_VALUE_MAP`, which maps a canonical field
to `{raw value: canonical value}`. Whole-number codes are matched as integers,
so `1` and `1.0` both match the key `"1"`. For example, a source that stores
diabetes type as `1` declares `{"diabetes_type": {"1": "t1d"}}`.

#### Demographic fields

The canonical fields are listed below. Categorical fields either declare their
allowed values or are open (any label). Continuous fields give their unit, and
the default bin edges used when a field is grouped for subgroup analysis. Bands are
half-open: each includes its lower edge and excludes its upper edge, so an age of
18.0 falls in the 18–40 band.

| Field | Kind | Temporality | Values or unit | Default bins | Meaning |
| ----- | ---- | ----------- | -------------- | ------------ | ------- |
| `sex` | categorical | static | `F`, `M`, `other`, `unknown` | — | Reported sex |
| `age_years` | continuous | time-varying | years | 0, 13, 18, 40, 65, 120 | Age as of the episode |
| `age_at_diagnosis` | continuous | static | years | — | Age at diabetes diagnosis |
| `diabetes_duration_years` | continuous | time-varying | years | — | Years since diagnosis as of the episode |
| `diabetes_type` | categorical | static | `t1d`, `t2d`, `prediabetes`, `normoglycemic`, `no_diagnosis`, `other`, `unknown` | — | Diabetes status as classified by the source study; see [Diabetes status](#diabetes-status) |
| `hba1c_pct` | continuous | time-varying | % | 0, 7, 8, 9, 20 | Most recent HbA1c as of the episode |
| `bmi` | continuous | time-varying | kg/m^2 | 0, 18.5, 25, 30, 70 | Body-mass index as of the episode |
| `device` | categorical | time-varying | open | — | CGM sensor or device in use |
| `insulin_modality` | categorical | time-varying | `MDI`, `pump`, `closed_loop`, `unknown` | — | Insulin delivery modality |
| `ethnicity` | categorical | static | open | — | Reported ethnicity or race |

#### Diabetes status

`diabetes_type` records each participant's status **as classified by the source
study**:

| Value | Meaning |
| ----- | ------- |
| `t1d` | Diagnosed type 1 diabetes |
| `t2d` | Diagnosed type 2 diabetes, or meets the source's diagnostic criteria for it |
| `prediabetes` | Meets the source's prediabetes criteria |
| `normoglycemic` | Tested by the source and below its prediabetes criteria |
| `no_diagnosis` | Recruited without a diabetes diagnosis, but glycemic status was never classified |
| `other` | Another diabetes type (for example monogenic or gestational) |
| `unknown` | The source does not report status |

Sources report status in one of three ways, and each loader applies its
source's own rule:

- **A per-participant label.** Map the source's labels onto the values above.
- **Per-participant criteria defined by the source** (for example HbA1c
  ranges), with the measurements released. Apply the source's thresholds
  exactly. Thresholds differ between studies, so GlucoFoundry does not apply
  its own.
- **A cohort-level inclusion criterion**, such as "adults with type 2 diabetes"
  or "no previous diagnosis of diabetes". Give every participant the
  corresponding value. A cohort recruited only for having no diagnosis gets
  `no_diagnosis`, not `normoglycemic`: screening such cohorts often finds undiagnosed
  prediabetes or diabetes.

Each dataset README states where its labels come from.
`dataset_info["demographics_coverage"]` reports, per field present, its
temporality and how many patients have a value.

To get each episode's demographics, use
`src.data.demographic_resolution.resolve_episode_demographics`. It joins static
fields by patient and resolves each time-varying field as of the episode's
anchor timestamp. Nocturnal evaluation runs write this per-episode snapshot to
`demographics.parquet` next to `episodes.parquet` when the dataset provides
demographic fields. To read episode metrics with any available demographic
columns, use `experiments.nocturnal.significance.load_episode_metrics`:

```python
from experiments.nocturnal.significance import load_episode_metrics

episodes = load_episode_metrics(run_dirs, metric="rmse", include_demographics=True)
```

The reader joins within each run on `patient_id` and `anchor`. Runs without a
sidecar and episodes without a match retain their metric rows. Invalid sidecars
cause the reader to warn and skip the affected run. Without
`include_demographics=True`, the reader returns metric data only. For
per-subgroup results, see the
[nocturnal subgroup report](../benchmarking/statistical-analysis.md#nocturnal-subgroup-report).

## Adding a Dataset

Each dataset is a self-contained package under
`src/data/diabetes_datasets/<name>/` that registers itself with the loader
registry, so no core module needs to import it:

```
src/data/diabetes_datasets/<name>/
├── __init__.py
├── <name>.py          # DatasetBase subclass (the loader)
├── data_cleaner.py    # dataset-specific raw -> standard transformations
├── register.py        # register_dataset(DatasetSpec(...))
└── README.md          # licence, download steps, output columns, citation
```

The loader reads raw files from `cache/data/<name>/raw/`, maps them onto the
columns above, runs each patient through `preprocessing_pipeline`
(`src/data/preprocessing/pipeline.py`), and caches the result as a snapshot
under `cache/data/<name>/processed/<policy>/snapshots/`. Once registered, the dataset is available by
name:

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader("<name>", use_cached=False, parallel=True, max_workers=8)
```

Follow the
[Dataset Implementation Quality Checklist](../../architecture/dataset-implementation-quality-checklist.md)
for the full contract, the README and test requirements, and the PR acceptance
items. `src/data/diabetes_datasets/cgmacros/` is a compact reference
implementation.

## Future Improvements
   - Rename `bg-0:00` to `bg_mgdl-0:00` to explicitly include units
   - Evaluate the need for the `-0:00` suffix in column names
   - Standardize time interval handling across all datasets
   - Implement automated data validation checks
   - Add data quality metrics reporting
