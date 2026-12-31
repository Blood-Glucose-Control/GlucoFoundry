"""Tests for TimesFM configuration validation."""

import importlib.util

import pytest

from src.config.schemas.model_configs import build_model_runtime_config

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="requires torch",
)


@pytest.fixture
def timesfm_config_cls():
    from src.models.timesfm.config import TimesFMConfig

    return TimesFMConfig


class TestTimesFMConfigValidation:
    def test_interval_mins_default_is_valid(self, timesfm_config_cls):
        cfg = timesfm_config_cls()
        assert cfg.interval_mins == 5

    @pytest.mark.parametrize("interval_mins", [0, -5])
    def test_interval_mins_must_be_positive(self, timesfm_config_cls, interval_mins):
        with pytest.raises(ValueError, match="interval_mins must be positive"):
            timesfm_config_cls(interval_mins=interval_mins)

    @pytest.mark.parametrize("setting", ["val_patient_ratio", "eval_temporal_frac"])
    def test_the_config_no_longer_splits_the_data(self, timesfm_config_cls, setting):
        """fit() holds participants out, by early_stopping_participants."""
        with pytest.raises(TypeError, match=setting):
            timesfm_config_cls(**{setting: 0.2})
        with pytest.raises(ValueError, match=setting):
            build_model_runtime_config("timesfm", {setting: 0.2})


class TestSavedCheckpointConfig:
    """A fine-tuned checkpoint records the base model it was trained from."""

    @staticmethod
    def _forecaster(timesfm_config_cls):
        from src.models.timesfm.model import TimesFMForecaster

        forecaster = object.__new__(TimesFMForecaster)
        forecaster.config = timesfm_config_cls()
        return forecaster

    def test_restores_the_base_model(self, timesfm_config_cls, tmp_path):
        import json

        (tmp_path / "timesfm_config.json").write_text(
            json.dumps({"model_path": "some/base-model"})
        )
        forecaster = self._forecaster(timesfm_config_cls)
        forecaster._load_saved_checkpoint_config(str(tmp_path))
        assert forecaster.config.model_path == "some/base-model"
