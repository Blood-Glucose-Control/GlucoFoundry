# Handoff: Copilot config updates for credit (token) billing

Copilot now bills per token (input + cached + output, priced per model;
1 AI credit = $0.01). Copilot code review also uses Actions minutes.
Workspaces are now single-repo (GlucoFoundry only). Apply to GlucoFoundry
only; the nocturnal repo is not being updated (a future fork inherits these).

Branch: `chore/copilot-credit-optimization` from `origin/main` (44623fd).

## `.github/copilot-instructions.md` (sent on every model call — keep lean)
1. Replace "always follow up with ask_user options" (premium-request rationale
   is obsolete) with: end with a short summary + 1–2 suggested next steps;
   only ask when a decision blocks progress.
2. Add a short "Cost-aware working" section:
   - one issue/PR per session; start fresh after merge; hand off via a short
     note in `agent_notes/` instead of long chat history,
   - grep before view, use line ranges, don't re-read files already in context,
   - cap command output (`pytest -q --tb=short`, `| tail -n 50`),
   - delegate to subagents only for substantial separate context.
3. Change listed command `pytest -v --color=yes ...` to
   `pytest -q --tb=short --ignore=tests/models`.
4. Deduplicate: merge "Documentation placement" into "Repository governance";
   remove the repeated "confirm branch / sync origin/main" bullet.
5. Remove the PR-creation REST fallback paragraph (single-repo workspaces make
   the editor PR tools work); move it to a small on-demand skill
   `.github/skills/github-api-fallback/SKILL.md` covering PR creation and
   review-thread reply/resolve via GraphQL using `git credential fill`
   (never print the token).

## `.github/agents/`
- `repo-housekeeping.agent.md`: add `model: ['claude-haiku-5.5', 'mai-code-2-flash']`
  (default `preferred` policy, so the user can override). Narrow `github/*`
  to the toolsets actually used if completions allow.
- `phase-executor.agent.md`: remove the mandatory "delegate housekeeping to
  Repo Housekeeping first" rule (do small git ops directly; delegate only
  large cleanups). Drop `agent` from tools if no longer needed. Keep the
  completion report terse.

## `.github/skills/`
- `glucofoundry-python-quality-gates`: keep the Pylance final gate (it works
  in single-repo workspaces) but run it once at the end on touched files;
  if Pylance is unavailable, CLI `.venv/bin/pyright <files>` vs the
  `origin/main` baseline is the accepted fallback. Note the pre-commit pyright
  hook only covers `(src|tests)/(models|workflows|configs)`. Shorten the
  workspace-path guardrail to one bullet.
- `code-review`: add "batch all fixes, then request a single re-review".

## `.github/workflows/`
- No AI-credit impact. Optional: `copilot-code-review.yml` and
  `copilot-setup-steps.yml` share identical PR triggers; consider dropping
  the PR trigger on one. Only slim `pip install -e .` in setup steps if the
  coding agent doesn't need the full install.

## Process
- Request Copilot review once when the PR is ready; don't enable
  review-on-every-push.

## Validation
Docs/config only: `SKIP=pyright pre-commit run --files <changed files>`.
The PR triggers the Copilot setup workflows; check they pass.
