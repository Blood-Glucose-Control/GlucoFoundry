---
applyTo: "src/models/**,src/workflows/forecasting/modeling.py,src/config/schemas/model_configs.py"
description: Merge gate for model-family code, schema adapters, and workflow model wiring.
---

# Model/schema change gate

- Follow `docs/architecture/model-implementation-quality-checklist.md` and use
  its PR acceptance items as a merge gate.
- Apply the `glucofoundry-python-quality-gates` skill.
- Run the model family's tests with its interpreter (`make test-<family>`), not
  every family.
