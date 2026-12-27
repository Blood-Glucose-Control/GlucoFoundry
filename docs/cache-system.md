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
                ├── .lock                # held while processing (flock)
                └── snapshots/
                    └── <snapshot_id>/   # one complete processed dataset
                        ├── manifest.json
                        ├── patients/        # batch-00000.parquet, ... (default layout)
                        ├── patient_tables/  # derived demographics tables
                        └── SUPERSEDED_AT    # only once a newer snapshot is current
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
or the new dataset, never a mix. Snapshot ids sort by creation time.

### Processing lock

Processing a dataset holds an exclusive lock on `processed/<policy>/.lock`
(`CacheManager.processing_lock`, an `fcntl.flock`). A loader that finds no
usable snapshot takes the lock, checks whether a new snapshot was published
meanwhile, and processes only if not. When several jobs start on a cold cache
at once, the first one processes and the rest wait (logging "Waiting for
another process…"), then release the lock and load the snapshot it published,
so waiters do not take turns reading the whole dataset. If that snapshot cannot
be read, the loader starts over, so it still processes only when no newer one
has appeared. Reprocessing with `use_cached=False` also takes the lock, so two
writers never run at the same time. Reading a snapshot does not take the lock.

The lock is reentrant within a thread, so `write_snapshot` can be called while
the loader already holds it. `flock` is released when the process exits, even
if it crashes, so a killed job does not leave the dataset locked. Worker
processes forked while it is held do not share it, so workers that outlive a
killed job do not keep the dataset locked either. It needs a
filesystem that supports `flock` across the processes that share the cache; on
platforms without `fcntl` the lock only serialises threads in one process.

### Garbage collection

Publishing a snapshot writes a `SUPERSEDED_AT` timestamp into the snapshot it
replaced (atomically; an unreadable marker is rewritten), then runs `CacheManager.collect_snapshots(dataset)` under the lock.
Collection:

- deletes snapshots superseded more than `SNAPSHOT_RETENTION_SECONDS`
  (24 hours) ago, which leaves a long-running reader of an old snapshot time to
  finish;
- deletes `*.tmp` directories left by writers that died mid-write (safe because
  no writer can be running while collection holds the lock);
- marks any other snapshot that is not current and has no marker, so its
  retention period starts then;
- never touches the current snapshot.

A reader that keeps an old snapshot open for longer than the retention period
can find its files gone. Collection failures are logged and do not fail the
publish.

Writers:

- `save_full_processed_data(dataset, data)` writes the `patient_parquet`
  layout (below). It raises on empty data, and it rejects patient ids that
  cannot be file names.
- `save_patient_tables(snapshot, key, ...)` and `load_patient_tables(snapshot,
  key)` store the derived demographics and attribute tables under
  `<snapshot>/patient_tables/<key>/`. Tables live with the snapshot they were
  built from, so reprocessing (a new snapshot) never serves stale tables and GC
  removes them together with their snapshot.
- Loaders with their own layout, such as Metabonet's per-patient Parquet
  fragments plus static-covariate tables, write under `writer.path`, set
  `writer.patient_count`, and record their options in `writer.extra`. Metabonet
  reprocesses when `split_static_covariates` differs from the snapshot's.

### Batched Parquet layout

`patient_parquet` stores patients back to back in a few Parquet files under
`patients/`, sorted by patient. A file is closed once it holds about a million
rows. Each row carries `__index__` (the frame's index) and `__patient_id__`, so
the files can be queried directly, for example with DuckDB or
`pd.read_parquet`. The file metadata lists each patient's row count, columns
and dtypes. A cached load reads each file once and splits it back into one
frame per patient, so:

- each patient keeps its own columns, column order and dtypes; a column missing
  for one patient is not added to it;
- an integer, boolean or all-missing column that a file stores in a wider type
  because of another patient is cast back, and so are nullable pandas dtypes
  (`Int8`, `boolean`, `Float64`, ...), which Arrow reads back as NumPy ones;
- text columns come back in the running pandas version's string dtype
  (`object` under pandas 2, `str` under pandas 3);
- the index is a `DatetimeIndex` named `datetime`;
- patients come back sorted by `<patient_id>_full.csv`, so `p10` comes before
  `p1`. Patient holdout selection samples from this order, and every dataset's
  holdout patients were drawn from it.

Two patients whose shared column has incompatible types (numbers in one, text
in the other) go into separate files. The writer rejects frames it cannot store
faithfully: non-string or duplicate column names, a `MultiIndex`, the reserved
names above, and `object` columns that mix numbers and text.

With `keep_columns`, only those columns (plus the index) are read from disk.

At 100k synthetic patients (`scripts/data_processing/bench_loader_scaling.py`),
a save takes 37 s and a load 23 s, in 30 files (248 MB). The one-CSV-per-patient
layout this replaced (#240) took 137 s and 218 s, in 100,001 files (1.8 GB).

No code outside `CacheManager` builds a processed path;
`tests/cache_manager/test_processed_snapshots.py` scans `src/`, `experiments/`
and `scripts/` to enforce this.

A processed directory without `CURRENT` counts as missing: the loader
reprocesses into a snapshot. Patient files left in the directory from before
snapshots existed are never read and never deleted, so remove them by hand.
(`nested_test_data.pkl.gz` and `splits/` also sit outside the snapshots, and
are still read.) A snapshot whose manifest has another format version, or whose
patient files are missing, unreadable or don't match its patient count, also
counts as missing. So does a batch file whose patient metadata is malformed or
lists a different number of rows than the file holds.

## Activation models and the processed cache

`preprocessing_pipeline` computes IOB and COB with an activation model
(`insulin_model` and `carb_model`, see
[Data Preparation](user-guide/datasets/data-preparation.md#activation-models-for-iob-and-cob)).
Every loader takes the default, `hovorka`, so the model is not part of a
snapshot's identity and no snapshot records it.
`tests/data/test_physiological_default_regression.py` fails if a loader under
`src/data/diabetes_datasets/` passes a model.

A loader that lets its caller choose a model must make the choice part of its
snapshot, the way Metabonet does for `split_static_covariates`:

- record `InsulinActivationModel.identity()` and
  `CarbActivationModel.identity()` in `writer.extra` when it writes the
  snapshot;
- reprocess when the recorded values differ from the ones asked for.

Without both, a load with `use_cached=True` returns IOB and COB computed with
whichever model built the snapshot.

## How raw data is resolved

`CacheManager.ensure_raw_data(dataset_name, dataset_config)` checks the cache and,
if the raw files are missing, fetches them based on the dataset's `source`
(declared in `src/data/dataset_configs.py`):

| Source | Behavior |
|---|---|
| **HuggingFace** | Auto-downloaded via the `datasets` library using the config's `hf_dataset_id`. |
| **Local** | Copied from the configured local `cache_path`. |
| **URL** (for example `hall_2018`) | Downloaded from the original host, using the files listed in the config's `downloads`. See [direct downloads](#direct-downloads). |
| **Study datasets** (for example `aleppo_2017`, `lynch_2022`, `brown_2019`, `metabonet`, `cgmacros`) | Require a **manual download**: the manager raises a `RuntimeError` with instructions. See each dataset's `README.md` under `src/data/diabetes_datasets/<name>/`. |

### Direct downloads

An open-access dataset can use `source=DatasetSourceType.URL` and list its raw
files:

```python
downloads=[
    RemoteFile(url="https://.../Demographics.csv", sha256="...", path="Demographics.csv"),
    # A zip: keep its S1 folder as raw/S1
    RemoteFile(url="https://.../s001.zip", sha256="...", path="S1", archive=True),
]
```

- The first load without a processed cache downloads the files. Later loads
  don't use the network.
- Each file is downloaded to a temporary directory, checked against its SHA-256
  and then moved into `raw/`. An interrupted or corrupted download is never
  taken for a complete one.
- Re-running fetches only the files that are missing. Files already in `raw/`
  are not checked again, so delete one to fetch it again.
- Timeouts, server errors and cut-off downloads are retried. If a file can't be downloaded, the
  error gives its URL and the path to place it at by hand.

Use `URL` when the licence allows open access and the host serves stable files
to scripts. Use `MANUAL` when users must register, accept terms or log in, when
the host blocks scripted downloads, or when the download is too large to start
without asking. Always link to the original host and never to a re-hosted copy.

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
