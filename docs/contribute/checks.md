# Checks and tests

Every pull request has to pass the **"You shall not pass"** workflow
(`.github/workflows/cicd.yml`). It stops at the first step that fails, so a
formatting failure hides any test failures after it. Run the same steps before you
push.

## Run what CI runs

You need the core environment, `.venv`, on Python 3.12. `pip install -e .`
installs pre-commit, Ruff and Pyright at the versions the repository uses.

```bash
git fetch origin
make ci
```

From a fork, compare with the main repository instead:

```bash
git fetch upstream
make ci BASE_REF=upstream/main
```

`make ci` runs these three steps. You can also run them one at a time:

```bash
# 1. Every hook except Pyright, on every file
SKIP=pyright pre-commit run --all-files

# 2. Pyright, on the files your branch changes (upstream/main from a fork)
pre-commit run pyright --from-ref origin/main --to-ref HEAD

# 3. The core test suite
pytest -q --ignore=tests/models
```

To run the hooks on every commit, run `pre-commit install` once.

## When a check fails

- **"files were modified by this hook"**: the hook has already fixed the files.
  Review the changes, `git add` them and run it again.
- **Pyright reports errors you didn't introduce**: you ran it on every file, for
  example with `pre-commit run --all-files`. CI checks only the files your branch
  changes, as in step 2. It covers `src/` and `tests/` files under `models/` and
  `workflows/`.
- **Ruff**: `ruff check .` and `ruff format --check .` use the same rules as the
  hooks. They are set in `pyproject.toml`.
- **Pylance disagrees with Pyright**: change `pyrightconfig.json`, not the
  `diagnosticSeverityOverrides` setting in VS Code.

## Model tests

The tests in `tests/models` need each model's own environment (see
[Model environments](../user-guide/modeling/model-environments.md)):

```bash
source scripts/setup_model_env.sh ttm
make test-ttm
```

If you change a model, run its tests yourself. In CI they have their own workflow,
`.github/workflows/model-tests.yml`. It runs on pull requests that touch
`src/models/`, `src/config/schemas/`, `tests/models/` or what builds the
environments. It leaves out most tests marked `slow`, because they download large
pretrained weights. `make test-<family>` runs those too.

## Write tests

Add tests for new behaviour, and make them deterministic. They live under `tests/`,
in the same layout as the source.

```bash
pytest tests/workflows                        # one area
pytest tests/path/to/test_file.py::test_name  # one test
pytest --ignore=tests/models -m "not slow"    # without the slow ones
```

Mark a slow or integration-heavy test with `@pytest.mark.slow`.

## Type hints and docstrings

Public functions have type hints and a Google-style docstring:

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
