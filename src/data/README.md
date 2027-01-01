# Data layer (`src/data`)

Dataset loaders, the loader registry, caching, preprocessing and demographics.

| Path | Purpose |
|------|---------|
| `diabetes_datasets/<name>/` | One self-registering loader package per dataset; see its `README.md` |
| `diabetes_datasets/dataset_base.py` | `DatasetBase`, the shared loader interface |
| `diabetes_datasets/data_loader.py` | `get_loader()`, which builds a loader by dataset name |
| `loader_registry.py` | Dataset registry; auto-discovers `diabetes_datasets/*/register.py` |
| `dataset_configs.py` | Built-in `DatasetConfig` constants and lookup helpers |
| `cache_manager.py` | Raw and processed cache under `cache/data/<name>/` |
| `preprocessing/` | Shared cleaning and feature pipeline (`preprocessing_pipeline`) |
| `physiological/` | Insulin and carbohydrate activation models behind IOB and COB |
| `demographics.py` | Canonical demographic vocabulary |
| `utils/patient_id.py` | Patient-ID prefixes and formatting |
| `versioning/` | Holdout configuration and tracking |

Documentation:

- Data format: [`docs/user-guide/datasets/data-preparation.md`](../../docs/user-guide/datasets/data-preparation.md)
- Adding or changing a dataset: [`docs/architecture/dataset-implementation-quality-checklist.md`](../../docs/architecture/dataset-implementation-quality-checklist.md)
- Checking a loader against BabelBetes: [`docs/user-guide/datasets/babelbetes-comparison.md`](../../docs/user-guide/datasets/babelbetes-comparison.md)
- Cache layout and raw-data sources: [`docs/cache-system.md`](../../docs/cache-system.md)
