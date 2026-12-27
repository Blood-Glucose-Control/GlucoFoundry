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
4. **Run tests**: `pytest --ignore=tests/models`
5. **Create a feature branch**: `git checkout -b feat/your-feature`
6. **Make changes** and commit with conventional-commit messages
7. **Run the CI checks locally** — see [Running CI checks locally](#running-ci-checks-locally)
8. **Submit a pull request**

## Environment Setup

GlucoFoundry uses **two types of virtual environments**, plus an optional
reference environment for cross-checking loaders against BabelBetes:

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

### BabelBetes reference environment (`.venvs/babelbetes`)

[BabelBetes](https://github.com/nudgebg/babelbetes) (MIT) extracts CGM, bolus,
basal and carbohydrate events from the Jaeb type 1 diabetes studies. For a study
that has a GlucoFoundry loader too, it is an independent reading of the same raw
files, and `scripts/data_processing/compare_with_babelbetes.py` reports where
the two outputs differ. GlucoFoundry never imports BabelBetes: it runs in its
own environment and the script reads the Parquet files it writes.

BabelBetes pins `numpy<2`, `pandas<3` and `pandera==0.28.1`, so it can't share
the core environment. Build it on its own, with Python 3.12:

```bash
python3.12 -m venv .venvs/babelbetes
.venvs/babelbetes/bin/pip install "babelbetes==0.3.2" "pyarrow<24"
```

`pyarrow<24` is needed because BabelBetes leaves `pyarrow` unpinned and
`pyarrow>=24` requires NumPy 2: without the cap, `import babelbetes.studies`
fails. If `python3.12 -m venv` reports that `ensurepip` is missing (a system
Python without the `python3.12-venv` package), use a Python 3.12 that has it,
such as one from conda.

BabelBetes finds a study by its release folder name, so give it a folder of
links to the raw files, not the raw files renamed:

| Loader | BabelBetes study | Link name | Link target under `cache/data/` |
|---|---|---|---|
| `aleppo_2017` | `ReplaceBG` | `REPLACE-BG Dataset-79f6bdc8-3c51-4736-a39f-c4c0f71d45e5` | `aleppo_2017/raw` |
| `brown_2019` | `DCLP3` | `DCLP3 Public Dataset - Release 3 - 2022-08-04` | `brown_2019/raw/DCLP3 Public Dataset - Release 3 - 2022-08-04` |
| `lynch_2022` | `IOBP2` | `IOBP2 RCT Public Dataset` | `lynch_2022/raw/IOBP2 RCT Public Dataset` |

```bash
mkdir -p cache/babelbetes/raw
ln -s "$PWD/cache/data/aleppo_2017/raw" \
    "cache/babelbetes/raw/REPLACE-BG Dataset-79f6bdc8-3c51-4736-a39f-c4c0f71d45e5"
# ...one link per study, as in the table

# Extract (about 3 minutes for the three studies above)
.venvs/babelbetes/bin/python -m babelbetes.run_functions \
    --input-dir cache/babelbetes/raw --output-dir cache/babelbetes/out

# Compare, in the core environment
python scripts/data_processing/compare_with_babelbetes.py \
    --dataset brown_2019 --study DCLP3 --reference-dir cache/babelbetes/out
```

REPLACE-BG publishes day offsets, not dates. `aleppo_2017` counts them from
2020-01-01 and BabelBetes from 2015-01-01, so pass
`--ours-base-date 2020-01-01 --reference-base-date 2015-01-01` for that study.
IOBP2 reports the insulin delivered in each 5-minute step and its log has gaps,
so pass `--max-basal-hold-minutes 5` there: without it BabelBetes' last rate
before a gap is counted for the whole gap. That option needs every basal row, so
don't extract with BabelBetes' `--remove-repetitive`.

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
- **Run the CI checks before pushing** — see
  [Running CI checks locally](#running-ci-checks-locally).
- **Configure Pylance via `pyrightconfig.json`**, not VS Code
  `diagnosticSeverityOverrides`.

### No backward compatibility before 1.0

GlucoFoundry has no 1.0 release, so there are no old configs, checkpoints,
caches or run outputs to keep working.

- **Change the pattern everywhere.** When a name, format or interface changes,
  update every use of it in the same pull request: code, configs, tests and
  docs.
- **Don't support the old one.** No aliases, deprecated wrappers, fallbacks for
  older files, or code that translates the old form into the new one.
- **Old inputs fail with a clear message.** A config, cache or run written
  before the change should raise an error that names what to change or rebuild,
  not be partly read.
- **Wrong results are fixed, not preserved.** If a change shows that earlier
  output was wrong, correct it and say in the pull request what has to be
  rebuilt.

This does not cover shims for third-party packages, or checks that reject bad
input.

## Running CI checks locally

Every pull request to `main` must pass the **"You shall not pass"** workflow
(`.github/workflows/cicd.yml`). It runs on Python 3.12, and the job stops at the
first step that fails, so a formatting failure hides any test failures after it.
Run the same steps locally before you push.

One-time setup, in a Python 3.12 virtualenv (`pip install -e .` installs
`pre-commit`, Ruff, and Pyright at the repository-pinned versions):

```bash
pip install -e .
pre-commit install   # optional: run the hooks automatically on every commit

# Working from a fork? Add the main repository as `upstream`:
git remote add upstream https://github.com/Blood-Glucose-Control/GlucoFoundry.git
```

Then, from the repository root, run the CI sequence:

```bash
git fetch upstream   # or `git fetch origin` if you cloned the main repository

# 1. All hooks except Pyright, on every file (formatting, lint, YAML, whitespace…)
SKIP=pyright pre-commit run --all-files

# 2. Pyright, only on the files your branch changes relative to main
pre-commit run pyright --from-ref upstream/main --to-ref HEAD   # or origin/main

# 3. Core test suite
pytest -q --ignore=tests/models
```

`make ci` runs the same sequence using `.venv` (add `BASE_REF=upstream/main`
when working from a fork).

- **"files were modified by this hook"** means the hook has already fixed the
  files (for example `ruff format`, trailing whitespace, end-of-file newlines).
  Review the changes, `git add` them, and rerun until every hook passes.
- **Bare Ruff commands follow the repository policy.** `pyproject.toml` pins
  Ruff's rule selection (`E4,E7,E9,F,I`), Python 3.12 target, and Python-only
  file scope, so `ruff check .` and `ruff format --check .` match the Ruff
  checks in CI. Pre-commit remains the supported way to run the full CI hook set.
- **Pyright checks only your changes in CI.** The hook covers
  `src/` and `tests/` files under `models/`, `workflows/`, and `configs/`. A
  plain `pre-commit run --all-files` type-checks every one of those files, so
  it can report errors your change didn't introduce; use the two-step sequence
  above to match CI.
- **Model-family tests (`tests/models`) are not run in CI.** If you change a
  model family, run `make test-<family>` in its `.venvs/<family>` environment
  (see [Environment Setup](#environment-setup)).

## Code quality standards

- ✅ Tests pass (`pytest --ignore=tests/models`; model families via `make test-<family>`)
- ✅ Lint clean (the pre-commit hooks pass — see [Running CI checks locally](#running-ci-checks-locally))
- ✅ Type hints on public function signatures
- ✅ Docstrings for public functions
- ✅ No merge conflicts with `main`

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

Formatting and import order are enforced by the `ruff` and `ruff-format`
pre-commit hooks (rule selection `E4,E7,E9,F,I`); see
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
