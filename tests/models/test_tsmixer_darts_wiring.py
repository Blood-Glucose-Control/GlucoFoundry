"""Static wiring tests for Darts-backed TSMixer integration surfaces."""

from pathlib import Path


def test_tsmixer_is_registered() -> None:
    from src.config.schemas.model_configs import MODEL_REGISTRY
    from tests.stand_in_models import config_class

    entry = MODEL_REGISTRY["tsmixer"]
    assert entry.forecaster == "src.models.tsmixer.model:TSMixerForecaster"
    assert config_class("tsmixer").__name__ == "TSMixerConfig"


def test_tsmixer_covariate_capability() -> None:
    model_registry_text = Path("experiments/nocturnal/covariates.py").read_text(
        encoding="utf-8"
    )
    assert '"tsmixer": {' in model_registry_text
    assert '"supports_past_covariates": True' in model_registry_text
    assert '"probabilistic": True' in model_registry_text
