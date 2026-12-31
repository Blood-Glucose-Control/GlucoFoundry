# Copilot instructions for GlucoFoundry

These instructions apply to Copilot work in this repository.

## Workflow

- Before substantial new work, confirm branch state and sync with `origin/main`.
  If asked for housekeeping, complete git cleanup before implementation.
- Keep changes scoped to the request; avoid unrelated refactors.
- Preserve external behavior contracts by default; within approved cleanup scope,
  remove legacy internal behavior and compatibility shims. If a contract change
  is intended, state it explicitly and update tests/docs accordingly.
- Give concise progress updates at major transitions.
- End each task with a short summary and 1–2 suggested next steps. Only ask the
  developer a question when a decision blocks progress.

## Cost-aware working

- One issue/PR per session; start a fresh session after merge. Hand off with a
  short note in `agent_notes/` instead of relying on long chat history.
- Search (grep) before viewing; read files with line ranges; don't re-read files
  already in context.
- Cap command output (for example `pytest -q --tb=short`, `| tail -n 50`).
- Delegate to subagents only for work that needs substantial separate context.

## Issues and pull requests

- Set types, priorities and labels by the rules in `CLAUDE.md`.
- PR descriptions include: what changed, validation commands and results, and
  intentionally deferred follow-ups.
- Never request or re-request a Copilot code review (via editor tools, `gh`,
  or the GitHub API) without the developer's explicit approval in the current
  conversation; reviews consume the developer's credits. When approved, use
  only the Lite or Balanced review effort, never Max or Adaptive.
- Batch all review fixes for a round into one push, then ask the developer
  whether to request a re-review.
- If editor PR/review tools fail, use the `github-api-fallback` skill.

## Python environment

- Use Python 3.12 for shared checks and CI-aligned validation.
- Default/shared work uses `.venv`; model-family work may require
  `.venvs/<family>` due to dependency conflicts.
- If imports fail in one environment, switch to the appropriate model-family
  interpreter before concluding code is broken.

## Validation

Run the smallest checks that validate the change: targeted tests, then targeted
lint/type checks for touched files; go broader only when targeted checks point
to a cross-cutting issue.

- `pytest -q --tb=short --ignore=tests/models` (or a narrower path/`-k`)
- `SKIP=pyright pre-commit run --files <changed files>`
- `pre-commit run pyright --from-ref origin/<base> --to-ref HEAD`
- Model integration: per-family `make test-<family>` targets in `Makefile`
  (for example `make test-ttm`, `make test-autogluon`), not all families.

Ruff hooks are scoped to `types_or: [python, pyi]` (notebooks excluded).
Python edits follow the `glucofoundry-python-quality-gates` skill.

## Repository governance (hard rules)

- `docs/` is public-facing and durable: stable usage and contract guidance only.
  No internal project-management metadata (phase IDs, wave names, task IDs,
  tracking-file row references, private branch names, or temporary
  implementation narration).
- Execution sequencing, status, and temporary rollout notes belong in
  `agent_notes/`.
