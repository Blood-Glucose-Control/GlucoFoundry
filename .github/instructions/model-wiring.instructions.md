---
applyTo: "src/models/**,src/workflows/forecasting/modeling.py,src/config/schemas/model_configs.py,tests/models/**"
paths: "src/models/**,src/workflows/forecasting/modeling.py,src/config/schemas/model_configs.py,tests/models/**"
description: Merge gate for model-family code, schema adapters, and workflow model wiring.
---

# Model/schema change gate

- Follow `docs/architecture/model-implementation-quality-checklist.md` and use
  its PR acceptance items as a merge gate.
- Apply the `glucofoundry-python-quality-gates` skill.
- Run the model family's tests with its interpreter (`make test-<family>`), not
  every family.
- `tests/models` skips every test of a family, and still passes, when it runs with
  another interpreter. If `.venvs/<family>` is a link, as in a git worktree, call
  the real path: `PYTHONPATH=$PWD $(realpath .venvs/<family>)/bin/python -m pytest
  -rs tests/models -k <family>`. Read the skip reasons before you say they passed.
