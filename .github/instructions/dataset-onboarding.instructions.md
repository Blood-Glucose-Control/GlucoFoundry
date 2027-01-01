---
applyTo: "src/data/diabetes_datasets/**,src/data/dataset_configs.py,src/data/loader_registry.py,src/data/utils/patient_id.py,src/data/demographics.py"
paths: "src/data/diabetes_datasets/**,src/data/dataset_configs.py,src/data/loader_registry.py,src/data/utils/patient_id.py,src/data/demographics.py"
description: Merge gate for dataset loaders, dataset configs, and the loader registry.
---

# Dataset change gate

- Follow `docs/architecture/dataset-implementation-quality-checklist.md` and use
  its PR acceptance items as a merge gate.
- Before you decide which participants or columns to load, read "Participants and
  columns" in the checklist (§3).
- Apply the `glucofoundry-python-quality-gates` skill.
- Run `pytest -q tests/data/test_dataset_loader_contract_suite.py` plus the
  dataset's own `tests/data/test_<name>*.py`.
- Tests use synthetic fixtures only; never commit raw or processed dataset
  files, and keep private datasets out of this repository.
