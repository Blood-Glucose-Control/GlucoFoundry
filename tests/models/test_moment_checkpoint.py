"""A MOMENT model saved with ``save()`` loads back with ``load()``."""

import json
from pathlib import Path

import pytest

from src.models.moment.config import MomentConfig
from src.models.moment.model import MomentForecaster


class _SavableMoment:
    """Stand-in for MOMENTPipeline that saves and loads the way the real one does.

    ``save_pretrained`` follows huggingface_hub's ``ModelHubMixin.save_pretrained``:
    it deletes any ``config.json`` already in the directory, then writes the
    weights and MOMENT's own ``config.json`` there.
    """

    HUB_CONFIG = {"d_model": 512, "seq_len": 512, "patch_len": 8}

    def __init__(self, weights: str) -> None:
        self.weights = weights

    @classmethod
    def from_pretrained(cls, name_or_dir, **kwargs):
        directory = Path(name_or_dir)
        if not directory.is_dir():
            return cls(weights="pretrained")  # a model id on the hub
        hub_config = json.loads((directory / "config.json").read_text())
        if hub_config != cls.HUB_CONFIG:
            raise ValueError(f"{directory / 'config.json'} is not a MOMENT config")
        return cls(weights=(directory / "model.safetensors").read_text())

    def save_pretrained(self, save_directory) -> None:
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").unlink(missing_ok=True)
        (directory / "model.safetensors").write_text(self.weights)
        (directory / "config.json").write_text(json.dumps(self.HUB_CONFIG))

    def init(self):
        return self

    def to(self, *args, **kwargs):
        return self

    def eval(self):
        return self


@pytest.fixture
def saved_model_dir(monkeypatch, tmp_path) -> str:
    """A directory holding a model saved with non-default settings and weights."""
    from src.models.moment import model as moment_model

    monkeypatch.setattr(moment_model, "_optional_moment_import", lambda: _SavableMoment)
    model = MomentForecaster(
        MomentConfig(
            context_length=4,
            forecast_length=2,
            covariate_cols=["iob"],
            training_mode="zero_shot",
            use_cpu=True,
        )
    )
    model.model.weights = "fine-tuned"
    model_dir = str(tmp_path / "model.pt")
    model.save(model_dir)
    return model_dir


def test_a_saved_model_loads_with_the_settings_it_was_saved_with(
    saved_model_dir: str,
) -> None:
    loaded = MomentForecaster.load(saved_model_dir)

    assert loaded.config.context_length == 4
    assert loaded.config.forecast_length == 2
    assert loaded.config.covariate_cols == ["iob"]


def test_a_saved_model_loads_with_the_weights_it_was_saved_with(
    saved_model_dir: str,
) -> None:
    loaded = MomentForecaster.load(saved_model_dir)

    assert loaded.model.weights == "fine-tuned"


def test_a_directory_with_no_saved_model_does_not_load_the_pretrained_one(
    monkeypatch, tmp_path
) -> None:
    from src.models.moment import model as moment_model

    monkeypatch.setattr(moment_model, "_optional_moment_import", lambda: _SavableMoment)
    model = MomentForecaster(MomentConfig(training_mode="zero_shot", use_cpu=True))

    with pytest.raises(FileNotFoundError, match="hf_model"):
        model._load_checkpoint(str(tmp_path))
