"""Model test environment guard.

Tests under tests/models/ require model-specific virtual environments because
different models depend on the same packages with conflicting version requirements.

If you run pytest from the main venv (.venv) these tests will be
collected but skipped with a clear message pointing to the correct venv.

A test file under tests/models/ that belongs to another venv is not imported:
it is collected as one skipped test. It therefore needs no
``pytest.importorskip`` for its model's packages, and inside its own venv a
missing package is an error, not a skip.

To run model tests use the Makefile targets:
    make test-ttm
    make test-sundial
    make test-timesfm
    make test-autogluon
    make test-timegrad
    make test-moirai
    make test-toto

Or invoke directly:
    .venvs/ttm/bin/python -m pytest tests/models/ -v
"""

import os
import sys
from pathlib import Path
from typing import Iterator, Optional

import pytest

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Map: substring matched against test filename -> (model_name, venv_relative_path)
_MODEL_VENV_MAP: dict[str, tuple[str, str]] = {
    "ttm": ("ttm", ".venvs/ttm"),
    "sundial": ("sundial", ".venvs/sundial"),
    "timegrad": ("timegrad", ".venvs/timegrad"),
    "moirai": ("moirai", ".venvs/moirai"),
    "toto": ("toto", ".venvs/toto"),
    # timesfm3 must precede timesfm because "timesfm" is a substring of
    # "timesfm3" and the first matching keyword wins.
    "timesfm3": ("timesfm3", ".venvs/timesfm3"),
    "timesfm": ("timesfm", ".venvs/timesfm"),
    "chronos2": ("autogluon", ".venvs/autogluon"),
    "autogluon_base": ("autogluon", ".venvs/autogluon"),
    "deepar": ("autogluon", ".venvs/autogluon"),
    "patchtst": ("autogluon", ".venvs/autogluon"),
    "tft": ("autogluon", ".venvs/autogluon"),
    "naive_baseline": ("autogluon", ".venvs/autogluon"),
    "statistical": ("autogluon", ".venvs/autogluon"),
    "gbm": ("autogluon", ".venvs/autogluon"),
}


def _is_inside_venv(venv_rel_path: str) -> bool:
    """Return True if the current Python interpreter lives inside the given venv.

    Uses realpath for the venv directory (to follow repo-level symlinks) but
    abspath for the executable, because venv/bin/python itself symlinks to the
    system Python binary and realpath would resolve it out of the venv tree.
    """
    venv_abs = os.path.realpath(os.path.join(_REPO_ROOT, venv_rel_path))
    current = os.path.abspath(sys.executable)
    return current.startswith(venv_abs + os.sep) or current == venv_abs


def _skip_reason(model_name: str, venv_rel: str) -> str:
    venv_python = os.path.join(_REPO_ROOT, venv_rel, "bin", "python")
    return (
        f"Requires the '{model_name}' virtual environment "
        f"(current: {sys.executable}).\n"
        f"  Run with:  {venv_python} -m pytest tests/models/ -v\n"
        f"  Or use:    make test-{model_name}"
    )


def _needs_another_venv(test_filename: str) -> bool:
    for keyword, (_, venv_rel) in _MODEL_VENV_MAP.items():
        if keyword in test_filename:
            return not _is_inside_venv(venv_rel)
    return False


class _OtherVenvItem(pytest.Item):
    """Stands for every test of a file that needs another venv.

    ``pytest_collection_modifyitems`` marks it skipped, like any other test of
    such a file, so it is never run.
    """

    def runtest(self) -> None:
        raise RuntimeError(f"{self.path.name} needs another venv and was not skipped")

    def reportinfo(self) -> tuple[Path, int, str]:
        return self.path, 0, self.name


class _OtherVenvModule(pytest.Module):
    """A test file that needs another venv: never imported."""

    def collect(self) -> Iterator[pytest.Item]:
        yield _OtherVenvItem.from_parent(self, name="needs_another_venv")


def pytest_pycollect_makemodule(
    module_path: Path, parent: pytest.Collector
) -> Optional[pytest.Module]:
    """Do not import a test file under tests/models/ that needs another venv."""
    if _needs_another_venv(module_path.name.lower()):
        return _OtherVenvModule.from_parent(parent, path=module_path)
    return None


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip model tests that require a different venv than the one currently active.

    A test file under tests/models/ that needs another venv is one stand-in
    test here (see ``pytest_pycollect_makemodule``). This hook sees every
    collected test, so it also covers files with a model's name in other test
    directories.
    """
    cached_markers: dict[str, pytest.MarkDecorator] = {}

    for item in items:
        path_obj = getattr(item, "path", None)
        if path_obj is not None:
            test_filename = path_obj.name.lower()
        else:
            test_filename = os.path.basename(str(item.fspath)).lower()

        for keyword, (model_name, venv_rel) in _MODEL_VENV_MAP.items():
            if keyword not in test_filename:
                continue

            if _is_inside_venv(venv_rel):
                break  # correct venv — no skip needed

            if model_name not in cached_markers:
                cached_markers[model_name] = pytest.mark.skip(
                    reason=_skip_reason(model_name, venv_rel)
                )
            item.add_marker(cached_markers[model_name])
            break
