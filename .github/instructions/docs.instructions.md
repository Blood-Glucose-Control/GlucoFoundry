---
applyTo: "docs/**"
paths: "docs/**"
description: Rules for editing public documentation under docs/.
---

# Public docs rules

- Describe stable contracts and usage only. No internal project-management
  metadata (phase IDs, wave names, task IDs, tracking-file row references,
  private branch names, or temporary implementation narration).
- If a temporary behavior must be documented, describe only the current
  observable behavior and user impact. Keep rationale concise and don't
  reference internal planning artifacts.
- Before editing, verify statements against source-of-truth config
  (`pyproject.toml`, `.pre-commit-config.yaml`, `.github/workflows/*`).
- When touching `docs/contributing.md`, also fix adjacent obvious inaccuracies
  in the same section (for example version minimums or commands that no longer
  match CI).
