# Issue #193: patient demographics persistence and loader scaling

Status notes for #193. Not user-facing docs.

## Change

- `patient_demographics` / `patient_attributes` are built on first access.
  When the processed data came from the processed cache, they are persisted as
  Parquet under `processed/patient_tables/<key>/`. The key hashes the format
  version, effective keep_columns, `DEMOGRAPHIC_COLUMN_MAP` and the canonical
  field definitions. Writes go to a temp file and are renamed into place, and a
  failed write only logs a warning.
- Invalidation happens on `save_full_processed_data`, in `DatasetBase.load_data`
  before fresh processing (this covers Aleppo, which writes CSVs directly), and
  in MetaboNet's `_process_and_cache_data`. MetaboNet's cache-hit path now
  persists too.
- `DatasetRegistry.load_dataset` keeps only the small tables (a Parquet read
  on repeat loads). It no longer keeps the loader or its processed data, and it
  no longer computes `dataset_info`. `include_runtime_info=True` opts in to
  `dataset_info`; the holdout validator uses it when verbose.
- `dataset_info` date span is now linear. It previously appended every
  patient's DatetimeIndex in a loop, which is quadratic.

### Design note: registry is not lazy

The first version kept each loader in the registry so the tables could be
built lazily. That pinned every dataset's processed data for the registry's
lifetime; the holdout validator and HPO `build_data` load every dataset through
one registry. The registry instead captures the tables at load. On repeat loads
that is a Parquet read (about 0.1 s at 100k patients). The build cost is paid
only on the first cached load after (re)processing.

### Design note: concurrency boundary

The key also includes a processed-cache generation (`patient_tables/GENERATION`).
Each invalidation advances it: before fresh processing, and again in a
`finally` after writing. Loaders capture it before reading the cache and recheck
it after reading. This keeps tables consistent across sequential reprocessing.
It does not make in-place cache rewrites safe for concurrent readers, because
the CSVs themselves can be read in a mixed state; the docs state this.
Review comments that only close further windows of that race should point to
#199 (immutable snapshots, together with #196) rather than add more checks.

## Benchmark

Command: `python scripts/data_processing/bench_loader_scaling.py --patients 10000 100000`

Synthetic data: 288 rows per patient (one day at 5 minutes); static
`sex`/`age_at_diagnosis`; a time-varying `device` that switches mid-day for a
third of patients. Times are in seconds, single run.

| Stage | 10k | 100k |
| --- | ---: | ---: |
| Save processed CSVs | 12.3 | 115.5 |
| Load processed CSVs (`load_data` cache hit) | 20.2 | 190.3 |
| Tables, first access (build + persist) | 3.0 | 17.4 |
| Tables, in-memory build (old cost on every load) | 1.8 | 18.8 |
| Tables, later load (Parquet read) | 0.06 | 0.10 |
| `dataset_info` | 2.6 | 25.4 |
| `dataset_info` before the date-span fix | 23.6 | 1397.9 |
| Hybrid holdout split + validate (before #197) | 19.9 | 224.9 |

The pre-fix `dataset_info` numbers come from the earlier run, which used
static-only synthetic data.

### #197 final reviewed split

The final reviewed implementation was compared with the original implementation
on the same Python 3.12.3 / pandas 2.3.3 environment. Both runs use
`_make_processed(n)` and `_hybrid_split(data)` from the benchmark script, timing
only the split plus validation (not synthetic frame creation or cache I/O).
The original class is loaded from the pre-change git revision. Times are single
runs; shared-machine load and different runtimes make the historical timings
above unsuitable as a controlled comparison.

| Split + validation | 10k | 100k |
| --- | ---: | ---: |
| Original | 16.0 s | 176.5 s |
| Reviewed #197 | 3.6 s | 41.1 s |
| Speedup | 4.4x | 4.3x |

Process peak RSS through the 100k run, including input creation and earlier
smaller runs, was about 10.4 GiB originally versus 8.3 GiB after the change.
A 5k-patient profile of the reviewed code puts the remaining cost mainly in
concatenation, schema checks, and missing-patient-ID checks.

## Remaining bottlenecks (follow-up issues)

- Processed cache is one CSV per patient: about 190 s to load and 115 s to save
  at 100k patients. This is issue item 4 (columnar layout). Tracked in #196.
- Hybrid holdout split + validation after #197: 41.1 s at 100k patients
  (about 0.41 ms per patient in the controlled comparison above). The
  fast path stacks homogeneous frames; irregular schemas and duplicate time
  keys retain the per-patient fallback. Further profiling can identify the
  remaining scaling cost.
