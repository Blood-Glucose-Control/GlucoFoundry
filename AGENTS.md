# Instructions for coding agents

GlucoFoundry is a research toolkit for forecasting glucose with time-series
foundation models. It ships code, not results. Real studies run in forks; only
small tests run here, so don't make a real result an acceptance criterion or open
an issue to run a study.

## Where things go

- `src/` is the core. It never imports from `experiments/`. This should print
  nothing: `git grep -nE '^(from|import) experiments' -- src`
- `experiments/<name>/` is one self-contained study that registers itself.
- `docs/` is public. It describes how things work now: no plans, issue status or
  task IDs.
- `agent_notes/` is for plans and internal notes.
- What is particular to one dataset goes in its loader's README.
- `CONTRIBUTING.md` stays short. New material goes on the page of the person who
  needs it.

## Changing code

- Keep to what was asked. Report other problems you find instead of fixing them.
- There is no backward compatibility before 1.0. Change a name or format
  everywhere in the same pull request, with no aliases or fallbacks for the old
  one. See "No backward compatibility before 1.0" in `CONTRIBUTING.md`.
- If earlier results turn out to be wrong, fix them, and say in the pull request
  what has to be rebuilt.
- Add tests for new behaviour. Use made-up data; never commit raw or processed
  data.
- Dataset loaders follow
  `docs/architecture/dataset-implementation-quality-checklist.md`.
- Models follow `docs/architecture/model-implementation-quality-checklist.md`.

## Environments

- `.venv` (Python 3.12) is for the core, the experiments and every test outside
  `tests/models`.
- `.venvs/<family>` is for one model family, because their packages conflict.
  Build and activate one with `source scripts/setup_model_env.sh <family>`.
- If an import fails, check that you are in the right environment before you
  conclude the code is broken.
- An environment imports `src` from the checkout it was installed from. In another
  git worktree, set `PYTHONPATH=$PWD`, or you may run the other checkout's code.

## Checks

Run the smallest check that covers the change, then the full sequence before you
push.

```bash
pytest -q --tb=short tests/<area>                            # what you changed
SKIP=pyright pre-commit run --files <changed files>          # format and lint
pre-commit run pyright --from-ref origin/main --to-ref HEAD  # types
make test-<family>                                           # after changing a model
make ci                                                      # the full sequence
```

Say which checks you ran, what failed and what was skipped.

## Pull requests

- Start from an up-to-date `origin/main`. Use conventional commits (`feat:`,
  `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).
- The description says what changed, which checks ran and their results, what has
  to be rebuilt, and what was left out.
- Label it when you open it: the area labels of its issue, `changes results` if it
  applies, and one of `bug`, `enhancement`, `clean up` or `documentation`.
- Never request a Copilot review unless the maintainer agrees to it in the current
  conversation. Reviews use their credits. Use only the Lite or Balanced effort.
- Put all fixes for one review round in one push.

## Issues

Set all of these when you open an issue, not later. The commands are in the
`github-issues` skill (`.github/skills/github-issues/SKILL.md`).

- **Type**: `Bug` (fails or gives a wrong result), `Feature` (a new capability,
  including a dataset loader) or `Task` (anything else).
- **Priority**
  - `Urgent`: stops current work. Ask the maintainer before setting it.
  - `High`: makes data or results wrong, or blocks a study run.
  - `Medium`: planned work, or a bug with a workaround.
  - `Low`: worth doing, but nothing depends on it.
- **Effort**: `Low` (one small pull request), `Medium` (one large or a few small)
  or `High` (a series).
- **Area labels**, at least one: `data`, `models`, `experiments`,
  `infrastructure`, `documentation`, `tests`.
- **Other labels**
  - `changes results`: something has to be rebuilt or rerun after the fix.
  - `needs decision`: waits for a decision or data access. Remove it once settled.
  - `help wanted`: free for someone else. Remove it when a pull request opens.
  - `clean up`: removes or simplifies code without adding anything.
- Don't put `bug` or `enhancement` on an issue. The type says it.

If a priority that is already set looks wrong, change it and say why.
