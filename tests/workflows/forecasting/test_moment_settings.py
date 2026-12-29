"""MOMENT's settings: one ``freeze_backbone``, and none the model never reads (#297).

The real schema and config class are used. The model class is replaced by a
stand-in, so these tests run in any venv. That ``freeze_backbone`` changes
which parameters train is tested on the real model, in
``tests/models/test_moment_real_library.py``.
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
#: The same, for settings that were keys of ``training_config``.
NEVER_READ_IN_TRAINING_CONFIG: dict[str, Any] = {
    "freeze_backbone": True,  # read, but in place of the top-level setting
    "use_tracking_callback": False,
    "find_optimal_lr": True,
}


@pytest.fixture(autouse=True)
def _stand_in_forecasters(monkeypatch: pytest.MonkeyPatch) -> None:
    use_stand_in_forecasters(monkeypatch)


@pytest.mark.parametrize("setting", sorted(NEVER_READ))
def test_a_setting_the_model_never_read_is_rejected(setting: str) -> None:
    assert setting not in MODEL_REGISTRY["moment"].schema_type.model_fields
    with pytest.raises(ValueError, match=setting):
        create_model("moment", {setting: NEVER_READ[setting]})


@pytest.mark.parametrize("setting", sorted(NEVER_READ_IN_TRAINING_CONFIG))
def test_a_removed_training_config_setting_is_rejected(setting: str) -> None:
    training_config = {setting: NEVER_READ_IN_TRAINING_CONFIG[setting]}
    with pytest.raises(TypeError, match=rf"training_config\.{setting}"):
        create_model("moment", {"training_config": training_config})


def test_an_unknown_data_config_setting_is_rejected() -> None:
    with pytest.raises(TypeError, match=r"data_config\.not_a_setting"):
        create_model("moment", {"data_config": {"not_a_setting": 1}})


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


def test_there_is_one_freeze_backbone() -> None:
    config = config_class("moment")()

    assert not hasattr(config.training_config, "freeze_backbone")
    assert "freeze_backbone" not in config.to_dict()["training_config"]
