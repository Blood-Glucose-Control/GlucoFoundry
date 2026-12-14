# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Data-free contract checks for every built-in dataset loader.

Automates the checkable items of
``docs/architecture/dataset-implementation-quality-checklist.md``. Every
dataset package under ``src/data/diabetes_datasets/`` that ships a
``register.py`` is checked; no raw or processed data is needed.
"""

from __future__ import annotations

import importlib
import inspect
import re
from pathlib import Path
from typing import Callable

import pytest

from src.data.diabetes_datasets.data_loader import get_loader
from src.data.diabetes_datasets.dataset_base import DatasetBase
from src.data.loader_registry import (
    REGISTER_MODULE_FILENAME,
    diabetes_datasets_root,
    discover_datasets,
    get_dataset_spec,
    reset_registry,
)
from src.data.utils.patient_id import DATASET_PREFIXES

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_ROOT = diabetes_datasets_root()
DATASET_TESTS_ROOT = REPO_ROOT / "tests" / "data"

BUILTIN_DATASETS = sorted(
    path.parent.name for path in DATASETS_ROOT.glob(f"*/{REGISTER_MODULE_FILENAME}")
)

REQUIRED_README_SECTIONS = (
    "Overview",
    "Download Instructions",
    "Output Columns",
    "Citation",
)
LICENSE_LINE = re.compile(r"^- \*\*License\*\*:\s*\S", re.MULTILINE)

# Explicit exemptions. Each entry must still be needed (checked below), so
# fixing the gap forces the entry to be removed.
PATIENT_ID_PREFIX_EXEMPT: dict[str, str] = {
    "metabonet": "keeps the patient IDs provided by the MetaboNet source files",
}
DEDICATED_TEST_EXEMPT: dict[str, str] = {
    "aleppo_2017": "legacy loader without a synthetic-fixture test (#203)",
    "brown_2019": "legacy loader without a synthetic-fixture test (#203)",
    "lynch_2022": "legacy loader without a synthetic-fixture test (#203)",
}


@pytest.fixture(scope="module", autouse=True)
def _builtin_registry():
    """Start from the built-in registry, independent of other tests' state."""
    reset_registry()
    discover_datasets()


def _loader_class(name: str) -> type[DatasetBase]:
    module = importlib.import_module(f"src.data.diabetes_datasets.{name}.{name}")
    classes = [
        obj
        for _, obj in inspect.getmembers(module, inspect.isclass)
        if issubclass(obj, DatasetBase)
        and obj is not DatasetBase
        and obj.__module__ == module.__name__
    ]
    assert len(classes) == 1, (
        f"{module.__name__} must define exactly one DatasetBase subclass, "
        f"found {[cls.__name__ for cls in classes]}"
    )
    return classes[0]


def _strip_code_blocks(text: str) -> str:
    return re.sub(r"```.*?```", "", text, flags=re.DOTALL)


def _h2_sections(text: str) -> dict[str, str]:
    """Map each ``## `` heading to its section body (code blocks removed)."""
    parts = re.split(r"^## (.+)$", _strip_code_blocks(text), flags=re.MULTILINE)
    return {heading.strip(): body for heading, body in zip(parts[1::2], parts[2::2])}


def _dedicated_test_modules(name: str) -> list[Path]:
    stems = {name, re.sub(r"_\d{4}$", "", name)}
    return sorted(
        {path for stem in stems for path in DATASET_TESTS_ROOT.glob(f"test_{stem}*.py")}
    )


def test_builtin_datasets_are_discovered() -> None:
    assert BUILTIN_DATASETS, (
        f"No {REGISTER_MODULE_FILENAME} found under {DATASETS_ROOT}"
    )


def test_every_loader_package_registers_itself() -> None:
    unregistered = sorted(
        path.parent.name
        for path in DATASETS_ROOT.glob("*/*.py")
        if path.stem == path.parent.name
        and not (path.parent / REGISTER_MODULE_FILENAME).exists()
    )
    assert not unregistered, (
        f"Loader packages without {REGISTER_MODULE_FILENAME}: {unregistered}"
    )


@pytest.mark.parametrize("name", BUILTIN_DATASETS)
def test_registered_spec_matches_package(name: str) -> None:
    spec = get_dataset_spec(name)
    assert spec.name == name
    assert spec.config.cache_path == name


def _get_loader_call_error(factory: Callable[..., object]) -> str | None:
    """Why ``get_loader()``'s keyword call to ``factory`` would fail, if it would."""
    forwarded = {
        param.name: param.default
        for param in inspect.signature(get_loader).parameters.values()
        if param.name != "data_source_name"
    }
    signature = inspect.signature(factory)
    try:
        signature.bind(**forwarded)
    except TypeError as exc:
        return str(exc)
    # With **kwargs, a positional-only parameter of the same name binds fine but
    # never receives the forwarded value.
    shadowed = [
        name
        for name in forwarded
        if name in signature.parameters
        and signature.parameters[name].kind is inspect.Parameter.POSITIONAL_ONLY
    ]
    if shadowed:
        return f"positional-only parameters cannot receive keywords: {shadowed}"
    return None


@pytest.mark.parametrize("name", BUILTIN_DATASETS)
def test_loader_factory_accepts_get_loader_kwargs(name: str) -> None:
    error = _get_loader_call_error(get_dataset_spec(name).loader_factory)
    assert error is None, f"get_loader() cannot call the {name} loader_factory: {error}"


def _positional_only_factory(
    keep_columns=None,
    /,
    *,
    use_cached=False,
    parallel=True,
    max_workers=14,
    load_all=False,
): ...


def _shadowed_positional_only_factory(keep_columns=None, /, **kwargs): ...


def _extra_required_factory(raw_path, **kwargs): ...


@pytest.mark.parametrize(
    "factory",
    [
        _positional_only_factory,
        _shadowed_positional_only_factory,
        _extra_required_factory,
    ],
)
def test_loader_factory_check_rejects_incompatible_signatures(
    factory: Callable[..., object],
) -> None:
    assert _get_loader_call_error(factory) is not None


@pytest.mark.parametrize("name", BUILTIN_DATASETS)
def test_package_defines_one_concrete_loader_named_after_dataset(name: str) -> None:
    loader_cls = _loader_class(name)
    assert not inspect.isabstract(loader_cls), (
        f"{loader_cls.__name__} leaves abstract methods unimplemented: "
        f"{sorted(getattr(loader_cls, '__abstractmethods__', ()))}"
    )
    # Bypass __init__, which loads data; dataset_name must not depend on state.
    loader = loader_cls.__new__(loader_cls)
    assert loader.dataset_name == name


@pytest.mark.parametrize("name", BUILTIN_DATASETS)
def test_readme_has_required_sections_and_license(name: str) -> None:
    readme = DATASETS_ROOT / name / "README.md"
    assert readme.is_file(), f"{name} is missing {readme.relative_to(REPO_ROOT)}"
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("# "), f"{readme.name} must start with an H1 title"

    sections = _h2_sections(text)
    headings = list(sections)
    missing = [s for s in REQUIRED_README_SECTIONS if s not in sections]
    assert not missing, f"{name} README is missing sections {missing}"
    positions = [headings.index(s) for s in REQUIRED_README_SECTIONS]
    assert positions == sorted(positions), (
        f"{name} README sections must appear in order {list(REQUIRED_README_SECTIONS)}"
    )
    assert LICENSE_LINE.search(sections["Overview"]), (
        f"{name} README Overview needs a '- **License**: ...' line"
    )


@pytest.mark.parametrize(
    "name", [n for n in BUILTIN_DATASETS if n not in PATIENT_ID_PREFIX_EXEMPT]
)
def test_patient_id_prefix_registered(name: str) -> None:
    assert name in DATASET_PREFIXES, (
        f"Add a 3-letter prefix for {name!r} to DATASET_PREFIXES "
        "in src/data/utils/patient_id.py"
    )


def test_patient_id_prefixes_are_unique_and_well_formed() -> None:
    prefixes = list(DATASET_PREFIXES.values())
    assert len(prefixes) == len(set(prefixes)), f"Duplicate prefixes: {prefixes}"
    malformed = [p for p in prefixes if not re.fullmatch(r"[a-z]{3}", p)]
    assert not malformed, f"Prefixes must be 3 lowercase letters: {malformed}"
    unknown = sorted(set(DATASET_PREFIXES) - set(BUILTIN_DATASETS))
    assert not unknown, f"DATASET_PREFIXES has entries for unknown datasets: {unknown}"


@pytest.mark.parametrize(
    "name", [n for n in BUILTIN_DATASETS if n not in DEDICATED_TEST_EXEMPT]
)
def test_dataset_has_dedicated_test_module(name: str) -> None:
    assert _dedicated_test_modules(name), (
        f"Add a synthetic-fixture test module tests/data/test_{name}*.py for {name}"
    )


def test_exemptions_are_still_needed() -> None:
    for name in {*PATIENT_ID_PREFIX_EXEMPT, *DEDICATED_TEST_EXEMPT}:
        assert name in BUILTIN_DATASETS, f"Exemption for unknown dataset {name!r}"
    stale_prefix = sorted(set(PATIENT_ID_PREFIX_EXEMPT) & set(DATASET_PREFIXES))
    assert not stale_prefix, f"Remove from PATIENT_ID_PREFIX_EXEMPT: {stale_prefix}"
    stale_tests = sorted(n for n in DEDICATED_TEST_EXEMPT if _dedicated_test_modules(n))
    assert not stale_tests, f"Remove from DEDICATED_TEST_EXEMPT: {stale_tests}"
