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
            └── glucose-v1/              # one glucose conversion policy
                ├── CURRENT              # id of the snapshot loaders read
                ├── snapshots/
                │   └── <snapshot_id>/   # one complete processed dataset
                │       ├── manifest.json
                │       └── ...          # patient files (layout named in the manifest)
                └── patient_tables/      # derived demographics tables
```

## Processed-cache versioning

Processed outputs live under `processed/<policy>/`, where `<policy>` is
`src.utils.unit.GLUCOSE_CONVERSION_POLICY`. Loaders only read the current
policy directory, so `use_cached=True` never loads processed data written
under a different glucose conversion or stored precision; the dataset is
rebuilt from raw instead. Bump the policy whenever conversion or stored
glucose precision changes. Metabonet sweeps take the parent `processed/` as
`processed_path`, read the current snapshot under the policy directory, and key
their feature cache by policy and snapshot id.

## Processed snapshots

Each processing run publishes a new snapshot rather than rewriting files in
place:

1. `CacheManager.write_snapshot(dataset)` hands the writer a private
   `snapshots/<id>.tmp/` directory.
2. When the `with` block exits without error, it writes `manifest.json`
   (format version, layout, glucose policy, patient count, column dtypes,
   creation time, git commit and any writer-specific `extra` options), renames
   the directory to `snapshots/<id>/` and atomically replaces `CURRENT`.
3. If the block raises, the temporary directory is removed and `CURRENT` is
   unchanged.

Loaders resolve `CURRENT` once (`CacheManager.current_snapshot`) and read only
that snapshot, so a load that overlaps a reprocessing run reads either the old
or the new dataset, never a mix. Snapshot ids sort by creation time. A
superseded snapshot stays on disk until it is deleted.

Writers:

- `save_full_processed_data(dataset, data)` writes one CSV per patient
  (`<patient_id>_full.csv`, layout `patient_csv`). It does not cache empty
  data, and it rejects patient ids that cannot be file names.
- Loaders with their own layout, such as Metabonet's per-patient Parquet
  fragments plus static-covariate tables, write under `writer.path`, set
  `writer.patient_count`, and record their options in `writer.extra`. Metabonet
  reprocesses when `split_static_covariates` differs from the snapshot's.

No code outside `CacheManager` builds a processed path;
`tests/cache_manager/test_processed_snapshots.py` scans `src/`, `experiments/`
and `scripts/` to enforce this.

A processed directory without `CURRENT` counts as missing. That includes a
cache written before snapshots existed: the loader logs a warning naming the
old files and reprocesses into a snapshot. The old files are not deleted, so
remove them by hand once the snapshot exists. A snapshot whose manifest has
another format version, or whose patient files don't match its patient count,
also counts as missing.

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
- **Reprocessing a dataset**: load it with `use_cached=False`; the new
  snapshot replaces the old one for later loads.
- **Corrupted cache**: clear it with `cache.clear_cache("<dataset>")` (or
  `cache.clear_cache()` for everything), then re-run; check disk space and
  directory permissions.
