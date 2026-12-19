# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Pluggable dataset loader registry with auto-discovery.

Dataset loaders are self-contained under
``src/data/diabetes_datasets/<name>/``. Each dataset provides a
``register.py`` module that calls :func:`register_dataset` with a
:class:`DatasetSpec` describing the dataset's config and loader factory.

The core never imports dataset packages directly; it resolves them by name
through this registry. A dataset can therefore live in a downstream fork
simply by dropping a ``<name>/register.py`` under the discovery root, with no
edits to public core code.

This module intentionally mirrors the lock/discovery/reset idioms of
``src/experiments/registry.py``. It is distinct from
``src/data/versioning/dataset_registry.py`` (a holdout-tracking concern).
"""

from __future__ import annotations

import importlib.util
import logging
import re
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from .diabetes_datasets.dataset_base import DatasetBase
    from .models import DatasetConfig

logger = logging.getLogger(__name__)

# Name of the per-dataset registration module scanned under diabetes_datasets/<name>/.
REGISTER_MODULE_FILENAME = "register.py"


@dataclass(frozen=True)
class DatasetSpec:
    """Declarative description of a dataset loader.

    Attributes:
        name: Unique dataset identifier (e.g. ``"aleppo_2017"``).
        config: Immutable dataset configuration (source strategy, cache path,
            required files, and metadata).
        loader_factory: Callable that builds a :class:`DatasetBase` loader. It
            accepts the standard keyword arguments ``keep_columns``,
            ``use_cached``, ``parallel``, ``max_workers`` and ``load_all`` and
            uses whichever ones the specific loader needs.
        patient_id_prefix: Three lowercase letters that
            :func:`src.data.utils.patient_id.format_patient_id` puts in front of
            this dataset's patient IDs (e.g. ``"ale"`` for ``ale_140``). Must be
            unique across datasets. ``None`` for datasets that keep the IDs
            provided by the source.
    """

    name: str
    config: DatasetConfig
    loader_factory: Callable[..., DatasetBase]
    patient_id_prefix: str | None = None

    def __post_init__(self) -> None:
        prefix = self.patient_id_prefix
        if prefix is not None and not (
            isinstance(prefix, str) and re.fullmatch(r"[a-z]{3}", prefix)
        ):
            raise ValueError(
                f"patient_id_prefix of dataset {self.name!r} must be 3 lowercase "
                f"letters, got {prefix!r}"
            )


_REGISTRY: dict[str, DatasetSpec] = {}
# Re-entrant: discovery holds the lock while loading register modules, which call
# register_dataset() on the same thread.
_LOCK = threading.RLock()
_discovered = False


def register_dataset(spec: DatasetSpec, *, overwrite: bool = False) -> None:
    """Register a dataset loader spec.

    Idempotent for the same spec object. Raises on a conflicting
    re-registration of the same name unless ``overwrite`` is set (used by the
    test-injection helper in :mod:`src.data.dataset_configs`). A patient-ID
    prefix used by another dataset is always rejected.
    """
    if not spec.name:
        raise ValueError("DatasetSpec.name must be a non-empty string")
    with _LOCK:
        existing = _REGISTRY.get(spec.name)
        if existing is not None and existing is not spec and not overwrite:
            raise ValueError(
                f"Dataset {spec.name!r} is already registered to a different spec"
            )
        if spec.patient_id_prefix is not None:
            for other in _REGISTRY.values():
                if (
                    other.name != spec.name
                    and other.patient_id_prefix == spec.patient_id_prefix
                ):
                    raise ValueError(
                        f"Cannot register dataset {spec.name!r}: patient_id_prefix "
                        f"{spec.patient_id_prefix!r} is already used by {other.name!r}"
                    )
        _REGISTRY[spec.name] = spec


def get_dataset_spec(name: str) -> DatasetSpec:
    """Return the registered spec for ``name`` (triggering discovery if needed).

    Raises:
        ValueError: If no dataset is registered under ``name``.
    """
    _ensure_discovered()
    with _LOCK:
        try:
            return _REGISTRY[name]
        except KeyError:
            available = sorted(_REGISTRY)
            raise ValueError(
                f"Configuration not found for dataset: {name}. "
                f"Available datasets: {available}"
            ) from None


def get_dataset_config(name: str) -> DatasetConfig:
    """Return the :class:`DatasetConfig` registered under ``name``."""
    return get_dataset_spec(name).config


def list_available_datasets() -> list[str]:
    """Return the sorted names of all registered datasets."""
    _ensure_discovered()
    with _LOCK:
        return sorted(_REGISTRY)


def diabetes_datasets_root() -> Path:
    """Absolute path to the built-in ``diabetes_datasets/`` discovery root.

    ``src/data/loader_registry.py`` -> ``parent`` is ``src/data``.
    """
    return Path(__file__).resolve().parent / "diabetes_datasets"


def discover_datasets(root: Path | None = None, *, force: bool = False) -> None:
    """Scan ``diabetes_datasets/*/register.py`` and import each to register.

    Args:
        root: Directory to scan. Defaults to :func:`diabetes_datasets_root`.
        force: Re-run discovery even if it has already completed.
    """
    global _discovered
    with _LOCK:
        if _discovered and not force:
            return
        search = root if root is not None else diabetes_datasets_root()
        if search.is_dir():
            for register_py in sorted(search.glob(f"*/{REGISTER_MODULE_FILENAME}")):
                _load_register_module(register_py)
        _discovered = True


def reset_registry() -> None:
    """Clear the registry and discovery state. Intended for tests."""
    global _discovered
    with _LOCK:
        _REGISTRY.clear()
        _discovered = False


def _ensure_discovered() -> None:
    if not _discovered:
        discover_datasets()


def _load_register_module(path: Path) -> None:
    module_name = f"_glucofoundry_dataset_{path.parent.name}_register"
    try:
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            logger.warning("Could not create import spec for %s", path)
            return
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    except Exception:
        # A broken dataset registration must not take down the whole toolkit.
        logger.exception("Failed to load dataset registration at %s", path)
