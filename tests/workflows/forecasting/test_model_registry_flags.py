"""The registry's per-model flags say what the models do (#266).

``zero_shot`` and ``load_with_config`` decide which route a model takes through
the factory, so a wrong flag gives a wrong config without any error. The model
files are parsed, not imported, so every model is checked in any venv.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from src.config.schemas.model_configs import MODEL_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[3]

#: Baselines decides per variant whether it must be fitted, so the factory
#: builds it from its settings as given.
DECIDED_PER_CONFIG = {"baselines"}

#: Models whose ``load()`` is given a config built from the caller's settings.
#: Every other model restores the config saved in its checkpoint.
LOADED_WITH_A_CONFIG = {
    "moirai",
    "moirai2",
    "moment",
    "sundial",
    "timegrad",
    "timesfm",
    "timesfm3",
    "ttm",
}


def _model_class(forecaster: str) -> tuple[ast.Module, ast.ClassDef]:
    module_name, _, class_name = forecaster.partition(":")
    path = REPO_ROOT / (module_name.replace(".", "/") + ".py")
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return module, next(
        node
        for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )


def _supports_zero_shot(forecaster: str) -> ast.expr:
    """What the model class's ``supports_zero_shot`` property returns.

    A class without the property takes it from its base class, which is
    another registered model (Moirai 2 from Moirai).
    """
    _, model_class = _model_class(forecaster)
    for node in model_class.body:
        if isinstance(node, ast.FunctionDef) and node.name == "supports_zero_shot":
            (returned,) = [n for n in ast.walk(node) if isinstance(n, ast.Return)]
            assert returned.value is not None
            return returned.value
    (base,) = [
        entry.forecaster
        for entry in MODEL_REGISTRY.values()
        if entry.forecaster.partition(":")[2]
        in {ast.unparse(b) for b in model_class.bases}
    ]
    return _supports_zero_shot(base)


@pytest.mark.parametrize("model_type", sorted(MODEL_REGISTRY))
def test_zero_shot_is_the_model_classs_supports_zero_shot(model_type: str) -> None:
    entry = MODEL_REGISTRY[model_type]
    returned = _supports_zero_shot(entry.forecaster)

    if model_type in DECIDED_PER_CONFIG:
        assert not isinstance(returned, ast.Constant)
        assert entry.zero_shot is False
    else:
        assert isinstance(returned, ast.Constant), ast.unparse(returned)
        assert entry.zero_shot is returned.value


def test_load_with_config_is_set_for_the_models_that_load_with_one() -> None:
    flagged = {name for name, entry in MODEL_REGISTRY.items() if entry.load_with_config}
    assert flagged == LOADED_WITH_A_CONFIG
