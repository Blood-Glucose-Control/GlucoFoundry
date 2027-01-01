"""MOMENT's settings: one ``freeze_backbone``, and none the model never reads (#297).

The real schema and config class are used. The model class is replaced by a
stand-in, so these tests run in any venv. That ``freeze_backbone`` changes
which parameters train is tested on the real model, in
``tests/models/test_moment_real_library.py``, and that ``loss_function`` and
``fp16`` change the training in ``tests/models/test_moment_training_settings.py``.
"""

from __future__ import annotations

from typing import Any

import pytest

from src.config.schemas.model_configs import (
    MODEL_REGISTRY,
    build_model_runtime_config,
)
from src.workflows.forecasting.modeling import create_model
from tests.stand_in_models import config_class, use_stand_in_forecasters

#: Settings MOMENT's schema took and its model never read, with a valid value.
NEVER_READ: dict[str, Any] = {
    "d_model": 256,
    "n_heads": 4,
    "n_layers": 3,
    "dropout": 0.2,
    "mask_ratio": 0.3,
}
#: The same, for settings that were keys of a nested config. None was read, so
#: ``training_config`` and ``data_config`` are no longer settings themselves.
NEVER_READ_IN_A_NESTED_CONFIG: dict[tuple[str, str], Any] = {
    # Read, but in place of the top-level setting.
    ("training_config", "freeze_backbone"): True,
    ("training_config", "use_tracking_callback"): False,
    ("training_config", "find_optimal_lr"): True,
    ("training_config", "loss_function"): "mae",
    ("training_config", "scaler_type"): "minmax",
    ("data_config", "num_input_channels"): 3,
    ("data_config", "num_output_channels"): 2,
    ("data_config", "prediction_filter_length"): 48,
}


@pytest.fixture(autouse=True)
def _stand_in_forecasters(monkeypatch: pytest.MonkeyPatch) -> None:
    use_stand_in_forecasters(monkeypatch)


@pytest.mark.parametrize("setting", sorted(NEVER_READ))
def test_a_setting_the_model_never_read_is_rejected(setting: str) -> None:
    assert setting not in MODEL_REGISTRY["moment"].schema_type.model_fields
    with pytest.raises(ValueError, match=setting):
        create_model("moment", {setting: NEVER_READ[setting]})


@pytest.mark.parametrize(("nested", "setting"), sorted(NEVER_READ_IN_A_NESTED_CONFIG))
def test_a_nested_config_is_rejected(nested: str, setting: str) -> None:
    assert nested not in MODEL_REGISTRY["moment"].schema_type.model_fields
    given = {nested: {setting: NEVER_READ_IN_A_NESTED_CONFIG[nested, setting]}}
    with pytest.raises(ValueError, match=nested):
        create_model("moment", given)


@pytest.mark.parametrize("nested", ["training_config", "data_config"])
def test_the_config_does_not_hold_a_nested_config(nested: str) -> None:
    moment_config = config_class("moment")
    assert not hasattr(moment_config(), nested)
    assert nested not in moment_config().to_dict()
    with pytest.raises(TypeError, match=nested):
        moment_config(**{nested: {}})


def test_the_config_does_not_hold_mask_ratio() -> None:
    """The other four are fields of the base config that every model inherits."""
    moment_config = config_class("moment")
    assert not hasattr(moment_config(), "mask_ratio")
    assert "mask_ratio" not in moment_config().to_dict()
    with pytest.raises(TypeError, match="mask_ratio"):
        moment_config(mask_ratio=0.3)


def test_the_backbone_is_frozen_unless_the_setting_says_otherwise() -> None:
    assert build_model_runtime_config("moment", {})["freeze_backbone"] is True
    assert config_class("moment")().freeze_backbone is True
    assert create_model("moment").config.freeze_backbone is True


@pytest.mark.parametrize("freeze_backbone", [True, False])
def test_freeze_backbone_reaches_the_model(freeze_backbone: bool) -> None:
    config = create_model("moment", {"freeze_backbone": freeze_backbone}).config

    assert config.freeze_backbone is freeze_backbone


@pytest.mark.parametrize("loss_function", ["mse", "mae", "huber"])
def test_loss_function_reaches_the_model(loss_function: str) -> None:
    config = create_model("moment", {"loss_function": loss_function}).config

    assert config.loss_function == loss_function


def test_a_loss_moment_does_not_have_is_rejected() -> None:
    with pytest.raises(ValueError, match="loss_function"):
        create_model("moment", {"loss_function": "pinball"})
