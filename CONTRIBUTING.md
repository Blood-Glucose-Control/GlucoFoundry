# Contributing to GlucoFoundry

Thank you for your interest in contributing to **GlucoFoundry** — a task-general,
reusable toolkit for glucose time-series foundation-model research.

GlucoFoundry is **fork-first**: it provides the reusable core (data, models,
sweeps, evaluation, workflows), and each experiment lives as a self-contained,
droppable recipe under `experiments/<name>/`. Contributions that make the core
more reusable are especially welcome.

## Quick Start

1. **Fork and clone** the repository
2. **Set up environment**: `python -m venv .venv && source .venv/bin/activate`
3. **Install dependencies**: `pip install -e .`
4. **Run the CI checks locally**: see [Running CI checks locally](#running-ci-checks-locally)
5. **Create a feature branch**: `git checkout -b feat/your-feature`
6. **Make changes** and commit with conventional-commit messages
7. **Submit a pull request**

## Environment Setup

GlucoFoundry uses **two types of virtual environments**:

### Core development (`.venv`)
For the core toolkit, experiments, tests, and data work:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Model-specific environments (`.venvs/<model>/`)
Different foundation models require mutually conflicting package versions
(e.g., `transformers`), so each model family has an isolated environment used for
training and inference:

```bash
# Set up and activate a model environment (creates the venv on first run)
source scripts/setup_model_env.sh ttm
source scripts/setup_model_env.sh sundial

# Deactivate when done
deactivate
```

Model families are defined in `pyproject.toml` under
`[project.optional-dependencies]`. To add one, add an entry there and run
`source scripts/setup_model_env.sh <model>`. Model-family tests run via the
`Makefile` (`make test-<family>`).

**When to use which:**
| Task | Environment |
|------|-------------|
| Core toolkit / experiment development | `.venv` |
| Running the non-model test suite | `.venv` |
| Model training/inference (e.g. TTM) | `source scripts/setup_model_env.sh <model>` |

## Dependency policy

GlucoFoundry is a fork-first research toolkit, so dependencies favour
**compatibility over hard pins**:

- **Abstract dependencies** in `pyproject.toml` use **compatible ranges** — a
  floor for features we rely on, and a **ceiling just below the next untested
  major** for the core scientific stack (for example `numpy>=2.0,<3`,
  `pandas>=2.3,<4`). The ceilings exist specifically to keep a surprise major
  release from silently breaking CI; raise them deliberately once the new major
  is validated.
- **Python**: 3.12 is the canonical/CI version (`requires-python = ">=3.12"`).
- **Model-family environments are isolated** (`.venvs/<model>/`) because
  foundation models require mutually conflicting dependency sets; they are not
  expected to share a single resolved environment with the core.
- **Exact, hash-locked reproduction** (a lockfile) is intentionally **not** in
  place yet: a single lockfile cannot represent the multiple isolated model-family
  venvs or the CPU/GPU `torch` split, so it is tracked as dedicated future work.

When bumping a core dependency across a major version, validate
`pytest --ignore=tests/models` on the target version before raising the ceiling.

## What can you contribute?

### Core toolkit
- New foundation-model adapters (via the `ModelAdapter` protocol)
- Evaluation metrics and probabilistic/shape scoring
- Sweep-framework and workflow improvements
- Data loaders and schema adapters for new datasets

### Experiments (recipes)
- New experiment recipes under `experiments/<name>/` (see the architecture guide)
- Reproducibility improvements to existing recipes

### Infrastructure & docs
- CI/CD, caching, logging, and developer-workflow improvements
- Tutorials, guides, and architecture documentation

## Adding a new dataset

Dataset loaders are self-contained packages under
`src/data/diabetes_datasets/<name>/`. Each one registers itself through a
`register.py`, so no core module needs to import it. Before writing a loader,
open an issue with the **New dataset** template. It records the licence, how
the data is accessed and the cohort. Then follow the
[Dataset Implementation Quality Checklist](docs/architecture/dataset-implementation-quality-checklist.md),
whose PR acceptance items are the merge gate. Tests use synthetic fixtures
only; never commit raw data. Private datasets belong in a downstream fork, not
in this repository.

## Adding a new experiment

Experiments are **droppable recipes** that import the pure `src/` core and
self-register, so the core never imports them. See
[docs/architecture/toolkit-architecture.md](docs/architecture/toolkit-architecture.md)
for the full design. In short, a recipe lives at `experiments/<name>/` and
provides a `register.py` that registers an `ExperimentSpec` (its episode builder,
summarizer, and evaluation entry point). Deleting the directory removes the
experiment cleanly.

## Development guidelines

- **Use conventional commits**: `feat:`, `fix:`, `docs:`, `chore:`, etc.
- **Add tests** for new functionality.
- **Keep the core experiment-agnostic**: `src/` must never import from
  `experiments/`. Verify with `git grep -nE '^(from|import) experiments' -- src` (should print
  nothing).
- **Run formatting/linting through the pre-commit hooks**, not bare `ruff`:
  the hooks pin the ruff version and scope (repo selection is `E4,E7,E9,F,I`).
  See [Running CI checks locally](#running-ci-checks-locally).
- **Configure Pylance via `pyrightconfig.json`**, not VS Code
  `diagnosticSeverityOverrides`.

## Code quality standards

- ✅ Tests pass (`pytest --ignore=tests/models`; model families via `make test-<family>`)
- ✅ Lint clean (pre-commit hooks pass; see [Running CI checks locally](#running-ci-checks-locally))
- ✅ Type hints on public function signatures
- ✅ Docstrings for public functions
- ✅ No merge conflicts with `main`

## Running CI checks locally

CI (the "You shall not pass" workflow) runs on Python 3.12. To reproduce its
result before pushing, use the same sequence from your fork clone:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .   # also installs pre-commit, ruff and pytest
pre-commit install  # optional: run the hooks on every commit

SKIP=pyright pre-commit run --all-files
git fetch https://github.com/Blood-Glucose-Control/GlucoFoundry.git main
pre-commit run pyright --from-ref FETCH_HEAD --to-ref HEAD
pytest -q --ignore=tests/models
```

Notes:

- **Use the pre-commit hooks rather than bare `ruff`.** The hooks pin the ruff
  version and scope (Python files only, notebooks excluded); a bare
  `ruff format .` / `ruff check .` uses whatever ruff is installed, applies a
  different selection, and rewrites files CI leaves alone.
- **Pyright only runs on files changed vs. upstream `main`**, which is why the
  second command diffs against `FETCH_HEAD` (in a fork, `origin` is your fork,
  not upstream). A plain `pre-commit run --all-files` runs Pyright on every
  file, which CI never does, and can fail on pre-existing errors you did not
  cause.
- If a hook reports **"files were modified by this hook"**, it already fixed
  the files for you: `git add` them and rerun the command.
- Model-family tests (`tests/models`) are not run by CI; they need
  `make test-<family>` in their isolated `.venvs/<family>` environment.

## Testing

Tests live under `tests/`, mirroring the source layout (`tests/data/`,
`tests/workflows/`, `tests/evaluation/`, `tests/experiments/`, `tests/cli/`,
`tests/models/`, …).

```bash
# Core suite — excludes model-family tests, which need isolated venvs
pytest --ignore=tests/models

# A single area, file, or test
pytest tests/workflows -v
pytest tests/path/to/test_file.py::test_name

# Skip slower / integration-heavy tests
pytest --ignore=tests/models -m "not slow"

# Model-family tests run in their own environment
make test-<family>   # e.g. make test-ttm
```

Add tests for new behaviour, keep them deterministic, and mark slow or
integration-heavy tests with `@pytest.mark.slow`.

## Docstrings

Public modules, classes, and functions use **Google-style** docstrings:

```python
def build_episodes(data: pd.DataFrame, horizon: int) -> list[Episode]:
    """Split a patient frame into forecasting episodes.

    Args:
        data: Per-patient CGM frame indexed by datetime.
        horizon: Forecast length in steps.

    Returns:
        One Episode per anchor point.

    Raises:
        ValueError: If ``horizon`` is not positive.
    """
```

Formatting and import order are enforced by the pre-commit hooks (repo
selection `E4,E7,E9,F,I`); see
[Running CI checks locally](#running-ci-checks-locally).

## Issue reporting

- **Bugs**: open an issue describing the problem and how to reproduce it
- **Features**: open an issue describing the proposed capability
- **Questions**: use GitHub Discussions

## License

By contributing, you agree that your contributions are licensed under the
project's [Apache License 2.0](https://github.com/Blood-Glucose-Control/GlucoFoundry/blob/main/LICENSE).

---

For architecture and design details, see
[docs/architecture/toolkit-architecture.md](docs/architecture/toolkit-architecture.md).
