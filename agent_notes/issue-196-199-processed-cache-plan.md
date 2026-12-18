# #199 + #196 — Processed-cache snapshots and columnar layout: plan

Status: planned (2026-12-18). Designed together, delivered as stacked PRs.
Independent of the benchmark track (#179/#175); do this first instead if a
10k+ patient dataset is about to land.

## 1. Order

1. **#199 part 1**: snapshot API with the current CSV format; route every writer
   through it; regression test against direct writes.
2. **#196**: Parquet as the format inside snapshots; benchmark at 100k.
3. **#199 part 2**: per-dataset processing lock, garbage collection of old
   snapshots, removal of the #198 generation mechanism.

Doing the snapshot API first makes #196's migration simple: an old CSV cache has
no `CURRENT`, so it counts as missing and is reprocessed.

## 2. Current state (2026-12-18)

- Layout: `cache/data/<ds>/processed/<policy>/` (policy `glucose-v1`),
  one `<pid>_full.csv` per patient. No metadata file.
- CSV writers: Brown (`brown_2019.py:160`), CGMacros (`cgmacros.py:145`), Lynch
  (`lynch_2022.py:232`), Tamborlane (`tamborlane_2008.py:327`, which logs and
  swallows save errors) via `CacheManager.save_full_processed_data`; Aleppo
  writes directly from ProcessPoolExecutor workers
  (`aleppo_2017/data_cleaner.py:237,337`).
- MetaboNet writes its own layout directly (`metabonet.py:585-753`):
  `patient_timeseries_parquet/patient_id=<pid>/part-*.parquet`,
  `static_covariates.csv`, `piecewise_static_covariates.parquet`, and a
  `.metabonet_train_cache_complete` marker.
- Out-of-tree reader: `experiments/metabonet_2026/hpo/_shared/data.py:150-262`
  builds the processed path itself; used by `prebuild_feature_cache.py`,
  `probe_vram.py`, `chronos2/ensemble_submit.py`. Its feature cache isn't keyed
  by processed-cache identity.
- #198 generation mechanism: `cache_manager.py:655-745`,
  `dataset_base.py:225,435-469,535-560`, `metabonet.py:105-148,270,587`.
- No locks on any cache.

## 3. Design

- `processed/<policy>/snapshots/<id>/` holds a complete snapshot:
  `manifest.json` (format version, layout, policy, patient count, column
  schema, created_at, git commit), the patient data, MetaboNet's covariate
  files, and `patient_tables/`.
- Writers use a context manager: write into `snapshots/<id>.tmp/`, rename to
  `snapshots/<id>/` on success, then replace `CURRENT` atomically (temp file +
  `os.replace`). Any exception leaves `CURRENT` unchanged.
- Readers resolve `CURRENT` once per load and read only that snapshot.
- Lock (#199 part 2): `fcntl.flock` on `processed/<policy>/.lock` around
  processing only; after acquiring it, re-check `CURRENT` (another process may
  have finished).
- GC: delete non-current snapshots and stale `.tmp` directories older than a
  grace period; never the current one.

### Columnar layout (#196)

Batched Parquet files (a few thousand patients per file), `patient_id` as a
column (not hive partitioning: numeric-looking ids would be inferred as int and
collide with the in-file column), sorted by patient and time, one row group per
batch. Read with column projection for `keep_columns`, then split into
`dict[patient_id, DataFrame]`. Benchmark against one file per patient.

## 4. Files

| Area | Files |
| --- | --- |
| Cache API | `src/data/cache_manager.py` |
| Generation removal | `src/data/diabetes_datasets/dataset_base.py` |
| Writers | `brown_2019.py`, `cgmacros.py`, `lynch_2022.py`, `tamborlane_2008.py`, `aleppo_2017/aleppo_2017.py` + `data_cleaner.py`, `metabonet/metabonet.py` |
| HPO reader | `experiments/metabonet_2026/hpo/_shared/data.py`, `hpo/*/study.py`, `configs/chronos2_optuna_poc.yaml:22`, `scripts/sweeps/optuna/{prebuild_feature_cache,probe_vram}.py`, `hpo/chronos2/ensemble_submit.py` |
| Benchmark | `scripts/data_processing/bench_loader_scaling.py` (`_BenchCacheManager` at :49; stage names; add layout, file count, bytes) |
| Tests | `tests/cache_manager/*`, `tests/data/test_patient_demographics.py` (three tests patch `to_csv`/`to_parquet`; generation tests), `tests/data/test_metabonet_loader.py` (:55, :167, :441-478), loader fixtures (Brown :116, Tamborlane :193), `test_keep_columns_consistency.py:203` |
| Docs | data/cache docs; `docs/architecture/dataset-implementation-quality-checklist.md` |

New regression test: a static scan of `src/` and `experiments/` that fails on
`to_csv` / `to_parquet` writes to processed paths outside `CacheManager`.

## 5. Risk points

- Schema unification for batched files: CSV reads turn all-NaN string columns
  into float64 (Aleppo `supr_basal_type`, Brown `bolus_type`); Parquet types
  them as null/string. Compare dtypes old vs new per dataset.
- Index normalisation (`datetime` name, `Unnamed: 0`, `datetime.1`) must be
  reimplemented; all timestamps are naive today; reject tz-aware explicitly.
- Directory rename is atomic only on one filesystem: temp dirs inside
  `snapshots/`.
- GC vs lazy readers (pyarrow opens files late): grace period.
- `pyarrow<21` in the autogluon/chronos2 extras; only use features from 14+.
- Memory when writing 100k patients in batches.

## 6. Edge cases

- Aleppo's "already exists" path re-reads CSVs without parsing dates (stale
  data, string index). Fixed by design; also worth a one-line fix now.
- Tamborlane must not publish a snapshot after a failed save.
- Crash mid-write: stale `.tmp` cleanup.
- Empty dataset; patient ids unsafe as filenames; first-ever load before any
  snapshot; policy bump (snapshots live under the policy directory).
- MetaboNet returns `{}` through `DatasetRegistry` when `load_all=False`; check
  whether that's intended.

## 7. Decision

- **Migration (default):** treat old CSV caches as missing and reprocess (about
  3 GB for Tamborlane, 1.7 GB for MetaboNet). No import command unless asked.

## 8. Definition of done

Matches the acceptance criteria of #196 and #199: faster load/save at 100k vs
the CSV baseline (save 115.5 s, load 190.3 s); old caches invalidated cleanly;
all writers through the snapshot API with a regression test; a reader during an
interrupted rewrite sees a complete snapshot; patient tables per snapshot; the
generation mechanism removed; concurrent cold starts process once.
