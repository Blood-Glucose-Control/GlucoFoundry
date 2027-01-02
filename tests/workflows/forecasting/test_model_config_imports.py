"""Every config class imports without its model's packages (#268).

The core environment has none of those packages. It can check every model's
config class against its schema (``test_model_config_field_names.py``) only if
importing the config does not import the model.
"""

from __future__ import annotations

import json
import subprocess
import sys

from src.config.schemas.model_configs import MODEL_REGISTRY

#: The packages that only a model environment has.
MODEL_PACKAGES = (
    "autogluon",
    "darts",
    "gluonts",
    "lightning",
    "momentfm",
    "peft",
    "pts",
    "timesfm",
    "timesfm3",
    "toto",
    "tsfm_public",
    "uni2ts",
)

_IMPORT_EACH_CONFIG = """
import importlib, json, sys

packages, modules = json.loads(sys.argv[1])
# ``None`` makes both an import and ``importlib.util.find_spec`` say "not installed".
sys.modules.update(dict.fromkeys(packages))
failed = {}
for module in modules:
    try:
        importlib.import_module(module)
    except ImportError as exc:
        failed[module] = str(exc)
print(json.dumps(failed))
"""


def _config_module(model_type: str) -> str:
    model_module = MODEL_REGISTRY[model_type].forecaster.partition(":")[0]
    return model_module.removesuffix(".model") + ".config"


def test_every_config_module_imports_without_model_packages() -> None:
    """In a new interpreter in which the model packages cannot be imported.

    So the result is the same in the core environment and in a model's own.
    """
    modules = [_config_module(model_type) for model_type in sorted(MODEL_REGISTRY)]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _IMPORT_EACH_CONFIG,
            json.dumps([MODEL_PACKAGES, modules]),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout.splitlines()[-1]) == {}
