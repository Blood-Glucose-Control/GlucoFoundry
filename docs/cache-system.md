# Centralized Cache System

GlucoFoundry caches each dataset's raw and processed data under a consistent
layout and resolves raw data from the dataset's configured source on first use.
Fetching is **automatic for HuggingFace and local sources**; the bundled study
datasets require a one-time **manual download** — the cache manager raises a
clear error telling you where to put the files.

## Cache structure

```
cache/
└── data/
    └── <dataset_name>/
        ├── raw/          # original downloaded or copied files
        └── processed/
            └── glucose-v1/  # cleaned outputs and derived tables
```

## Glucose policy migration

`CacheManager.get_absolute_path_by_type(name, "processed")` includes
`src.utils.unit.GLUCOSE_CONVERSION_POLICY`. Loaders ignore unversioned
files and other versions, even with `use_cached=True`. Metabonet sweeps take
the **parent** `processed/` as `processed_path` and append the policy to it
and to the feature-cache root.

1. Retain the raw sources and archive prior outputs separately. Never copy
   old CSVs into the new directory or invert rounded values: lost precision
   cannot be recovered. Run the loader from raw sources with an empty current
   policy directory, without concurrent readers or writers. For Aleppo, use
   a fresh raw-only workspace to regenerate the intermediate database and
   patient CSVs too. If a rebuild is interrupted, set aside the incomplete
   directory before retrying.
2. Regenerate splits, features, episodes, trained checkpoints, predictions
   and reports in new output locations. Record the source revision and
   check `loader_glucose_conversion_policy` in each run manifest against
   the processed directory. Config snapshots alone do not identify loader
   changes. The field describes the loader, not arbitrary imported artifacts;
   keep legacy and unknown-policy results separate.
3. Before comparing benchmarks, run the previous and current pipelines from
   the **same raw inputs**, matching patients, timestamps, splits, seeds,
   thresholds and comparison operators. Compare event counts at each cutoff,
   RMSE and Brier score on matched windows. Report any changes in eligible
   windows separately. Do not treat old and rebuilt results as interchangeable.

Some migrations also change timestamp provenance or resampling. For example,
legacy Tamborlane processed data used a synthetic five-minute timeline beginning
in 2008, while the rebuilt loader uses the device timestamps and averages
readings into clock-aligned five-minute bins. Consequently, a legacy-versus-new
event-count comparison over accepted readings is not a matched-time benchmark:
timestamps, gaps, time-derived features, and same-bin reading counts can differ.
For time-based metric comparisons, run both variants from the same raw files
with the same timestamp source and cadence, then compare only matched patient-
time windows.

## How raw data is resolved

`CacheManager.ensure_raw_data(dataset_name, dataset_config)` checks the cache and,
if the raw files are missing, fetches them based on the dataset's `source`
(declared in `src/data/dataset_configs.py`):

| Source | Behavior |
|---|---|
| **HuggingFace** | Auto-downloaded via the `datasets` library using the config's `hf_dataset_id`. |
| **Local** | Copied from the configured local `cache_path`. |
| **Study datasets** (for example `aleppo_2017`, `lynch_2022`, `brown_2019`, `metabonet`, `cgmacros`) | Require a **manual download**: the manager raises a `RuntimeError` with instructions. See each dataset's `README.md` under `src/data/diabetes_datasets/<name>/`. |

## Usage

Data access normally goes through the dataset loader, which uses the cache
manager internally:

```python
from src.data.diabetes_datasets.data_loader import get_loader

loader = get_loader(data_source_name="aleppo_2017", use_cached=True)
data = loader.processed_data
```

### Cache management

```python
from src.data.cache_manager import get_cache_manager

cache = get_cache_manager()

# Path to a dataset's cache directory
path = cache.get_dataset_cache_path("aleppo_2017")

# Clear one dataset's cache, or all of it
cache.clear_cache("aleppo_2017")
cache.clear_cache()
```

## Adding a dataset

1. Add the loader package under `src/data/diabetes_datasets/<name>/`, with a
   `register.py` that registers a `DatasetSpec` (name, `DatasetConfig`, loader
   factory). The registry discovers it automatically.
2. In its `DatasetConfig`, set the `source` (`DatasetSourceType`),
   `required_files`, and, depending on the source, a `hf_dataset_id`
   (HuggingFace) or `cache_path` (local). Built-in datasets define the config in
   `src/data/dataset_configs.py`.

See [Data Preparation](user-guide/datasets/data-preparation.md) for the data
format, and the
[Dataset Implementation Quality Checklist](architecture/dataset-implementation-quality-checklist.md)
for the full loader contract.

## Troubleshooting

- **Manual-download error**: the dataset's `source` requires you to place its
  `required_files` under `cache/data/<dataset>/raw/` yourself; follow the path in
  the raised error and the dataset's `README.md`.
- **Corrupted cache**: clear it with `cache.clear_cache("<dataset>")` (or
  `cache.clear_cache()` for everything), then re-run; check disk space and
  directory permissions.
