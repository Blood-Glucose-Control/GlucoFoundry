# Issue #193: patient demographics persistence and loader scaling

Status notes for the work on #193. Not user-facing docs.

## Change

- Demographics and attributes tables persist as Parquet under
  `processed/patient_tables/`, keyed by format version, effective keep_columns,
  and the demographic column map. They are invalidated by
  `save_full_processed_data`.
- `DatasetRegistry.load_dataset` no longer calls `dataset_info` or builds the
  tables. They are built lazily on first access.
- Persistence applies only on processed-cache hits. MetaboNet overrides
  `load_data` and does not persist.

## Benchmark

Command: `python scripts/data_processing/bench_loader_scaling.py --patients 10000 100000`
Synthetic data: 288 rows per patient (1 day at 5-minute resolution), 2 static
demographic columns plus `bg_mM`. Times in seconds, single run.

| Step | 10k | 100k |
| --- | ---: | ---: |
| Save processed CSVs | 8.9 | 104.4 |
| Load processed CSVs (cold) | 13.8 | 149.5 |
| First demographics/attributes access (build + Parquet save) | 1.3 | 7.8 |
| In-memory build baseline (old eager path) | 0.7 | 6.7 |
| Load processed CSVs (warm) | 14.9 | 158.4 |
| Demographics/attributes access, warm (Parquet read) | 0.02 | 0.07 |
| `dataset_info` on warm loader | 23.6 | 1397.9 |

## Findings

- Persisted demographics reads are about 40–100x faster than rebuilding them.
  At this data shape, the rebuild itself is not the bottleneck.
- `dataset_info` dominates at scale. It is roughly 60x slower for 10x more
  patients, so it is superlinear. It is still per-patient work and is not
  covered by this change.
- Processed CSV loading is the second cost (about 150 s at 100k). It is the
  motivation for the deferred columnar layout.

## Deferred follow-ups

- Profile and vectorize `dataset_info` (per-patient loops) before any 100k
  workflows depend on it.
- Columnar processed layout (issue item 4).
- Persistence for MetaboNet's custom `load_data` path.
