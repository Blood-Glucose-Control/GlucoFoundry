# Copilot instructions for GlucoFoundry

Follow `AGENTS.md` in the repository root. It has the rules for code,
environments, checks, pull requests and issues. This file adds only what is
specific to Copilot.

## Working with the developer

- If asked for housekeeping, complete the git cleanup before implementation.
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

## Pull requests

- Never request or re-request a Copilot code review (via editor tools, `gh`,
  or the GitHub API) without the developer's explicit approval in the current
  conversation; reviews consume the developer's credits. When approved, use
  only the Lite or Balanced review effort, never Max or Adaptive.
- After a round of review fixes, ask the developer whether to request a re-review.
- If editor PR/review tools fail, use the `github-api-fallback` skill.

## Skills

- Python edits follow the `glucofoundry-python-quality-gates` skill.
- Issues are opened and labelled with the `github-issues` skill.
