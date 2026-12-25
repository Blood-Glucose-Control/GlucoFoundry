"""Cross-family static contract checks for model/config implementations.

The model files are parsed, not imported, so every model in the registry is
checked in any venv.
"""

from __future__ import annotations

import ast
from pathlib import Path

from src.config.schemas.model_configs import MODEL_REGISTRY

REPO_ROOT = Path(__file__).resolve().parents[2]

#: What a registered config class and model class may inherit from.
CONFIG_BASES = {"ModelConfig", "MoiraiConfig"}
MODEL_BASES = {
    "AutoGluonBaseModel",
    "BaseTimeSeriesFoundationModel",
    "DartsGlobalModelBase",
    "MoiraiForecaster",
}
#: Moirai 2 subclasses Moirai's model, so it inherits the core methods.
SUBCLASS_FAMILIES = {"moirai2"}
# These families predate the canonical method ordering convention; keep them
# exempt until their implementation-order cleanup pass lands.
METHOD_ORDER_EXEMPT_FAMILIES = {"moment", "timegrad", "timesfm", "toto"}
AUTOGLUON_THIN_WRAPPER_FAMILIES = {
    "deepar",
    "gbm",
    "naive_baseline",
    "patchtst",
    "statistical",
    "tft",
}
ORDERED_CORE_METHODS = [
    "__init__",
    "training_backend",
    "supports_zero_shot",
    "supports_probabilistic_forecast",
    "_initialize_model",
    "_prepare_training_data",
    "_train_model",
    "_predict",
    "_predict_batch",
    "_save_checkpoint",
    "_load_checkpoint",
]


def _parse_python(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _class_by_name(module: ast.Module, class_name: str) -> ast.ClassDef:
    for node in module.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return node
    raise AssertionError(f"{class_name} not found in module")


def _base_name(base_node: ast.expr) -> str:
    if isinstance(base_node, ast.Name):
        return base_node.id
    if isinstance(base_node, ast.Attribute):
        parts: list[str] = []
        current: ast.AST = base_node
        while isinstance(current, ast.Attribute):
            parts.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name):
            parts.append(current.id)
        return ".".join(reversed(parts))
    return ""


def _method_names(class_node: ast.ClassDef) -> list[str]:
    return [
        node.name
        for node in class_node.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def _decorator_names(fn_node: ast.FunctionDef) -> set[str]:
    names: set[str] = set()
    for decorator in fn_node.decorator_list:
        if isinstance(decorator, ast.Name):
            names.add(decorator.id)
        elif isinstance(decorator, ast.Attribute):
            names.add(decorator.attr)
    return names


def _property_method(
    class_node: ast.ClassDef, method_name: str
) -> ast.FunctionDef | None:
    for node in class_node.body:
        if isinstance(node, ast.FunctionDef) and node.name == method_name:
            if "property" in _decorator_names(node):
                return node
    return None


def _config_class_binding(class_node: ast.ClassDef) -> str | None:
    for stmt in class_node.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "config_class":
                    if isinstance(stmt.value, ast.Name):
                        return stmt.value.id
        if isinstance(stmt, ast.AnnAssign):
            if (
                isinstance(stmt.target, ast.Name)
                and stmt.target.id == "config_class"
                and isinstance(stmt.value, ast.Name)
            ):
                return stmt.value.id
    return None


def _registered(path: str) -> tuple[Path, str]:
    """The file and class name of a registry ``"module:Class"`` path."""
    module_name, _, class_name = path.partition(":")
    return REPO_ROOT / (module_name.replace(".", "/") + ".py"), class_name


def _registered_files(model_type: str) -> tuple[tuple[Path, str], tuple[Path, str]]:
    """The file and class name of the config class and of the model class.

    The model class names its config class, which is in the ``config.py``
    beside it.
    """
    model_path, model_class_name = _registered(MODEL_REGISTRY[model_type].forecaster)
    model_class = _class_by_name(_parse_python(model_path), model_class_name)
    config_class_name = _config_class_binding(model_class)
    assert config_class_name, f"{model_type}: {model_class_name} sets no config_class"
    return (
        (model_path.with_name("config.py"), config_class_name),
        (model_path, model_class_name),
    )


def _registered_classes(model_type: str) -> tuple[ast.ClassDef, ast.ClassDef]:
    """The parsed config class and model class of *model_type*."""
    (config_path, config_class_name), (model_path, model_class_name) = (
        _registered_files(model_type)
    )
    return (
        _class_by_name(_parse_python(config_path), config_class_name),
        _class_by_name(_parse_python(model_path), model_class_name),
    )


def test_registered_modules_define_their_classes_with_docstrings() -> None:
    for model_type in MODEL_REGISTRY:
        for file_path, class_name in _registered_files(model_type):
            assert file_path.exists(), f"{model_type}: missing {file_path}"
            module = _parse_python(file_path)
            assert ast.get_docstring(module), f"{file_path} missing module docstring"
            assert ast.get_docstring(_class_by_name(module, class_name)), (
                f"{file_path}:{class_name} missing class docstring"
            )

        config_class, model_class = _registered_classes(model_type)
        config_bases = {_base_name(base) for base in config_class.bases}
        assert config_bases & CONFIG_BASES, (
            f"{model_type}: {config_class.name} must inherit from one of "
            f"{sorted(CONFIG_BASES)}; found {sorted(config_bases)}"
        )
        model_bases = {_base_name(base) for base in model_class.bases}
        assert model_bases & MODEL_BASES, (
            f"{model_type}: {model_class.name} must inherit from one of "
            f"{sorted(MODEL_BASES)}; found {sorted(model_bases)}"
        )

        if model_type in SUBCLASS_FAMILIES:
            continue
        assert _property_method(model_class, "supports_zero_shot") is not None, (
            f"{model_type}: {model_class.name}.supports_zero_shot must be a @property"
        )


def test_models_keep_core_method_order() -> None:
    for model_type in sorted(MODEL_REGISTRY):
        _, model_class = _registered_classes(model_type)

        if model_type in METHOD_ORDER_EXEMPT_FAMILIES:
            continue

        method_names = _method_names(model_class)
        previous = -1
        for method_name in ORDERED_CORE_METHODS:
            if method_name in method_names:
                current = method_names.index(method_name)
                assert current >= previous, (
                    f"{model_type}: method order should follow canonical sequence; "
                    f"{method_name} appears out of order in {method_names}"
                )
                previous = current


def test_autogluon_thin_wrappers_keep_shared_base_responsibilities() -> None:
    forbidden_method_redefinitions = {
        "_prepare_training_data",
        "_train_model",
        "_predict",
        "_predict_batch",
        "_save_checkpoint",
        "_load_checkpoint",
    }
    for model_type in sorted(AUTOGLUON_THIN_WRAPPER_FAMILIES):
        _, model_class = _registered_classes(model_type)
        model_class_name = model_class.name
        method_names = _method_names(model_class)

        assert "AutoGluonBaseModel" in {_base_name(b) for b in model_class.bases}, (
            f"{model_type}: {model_class_name} must inherit from AutoGluonBaseModel"
        )

        predictor_binding = None
        for stmt in model_class.body:
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if (
                        isinstance(target, ast.Name)
                        and target.id == "_PREDICTOR_JSON_NAME"
                    ):
                        predictor_binding = stmt
        assert predictor_binding is not None, (
            f"{model_type}: {model_class_name} must define _PREDICTOR_JSON_NAME"
        )

        assert "_train_model_info_log" in method_names, (
            f"{model_type}: thin wrapper should provide model-specific training banner"
        )
        assert "supports_zero_shot" in method_names, (
            f"{model_type}: thin wrapper should declare supports_zero_shot"
        )
        assert method_names.index("supports_zero_shot") < method_names.index(
            "_train_model_info_log"
        ), (
            f"{model_type}: supports_zero_shot should be defined before _train_model_info_log"
        )
        assert not (set(method_names) & forbidden_method_redefinitions), (
            f"{model_type}: thin wrapper should not redefine shared AutoGluon base hooks; "
            f"found {sorted(set(method_names) & forbidden_method_redefinitions)}"
        )
