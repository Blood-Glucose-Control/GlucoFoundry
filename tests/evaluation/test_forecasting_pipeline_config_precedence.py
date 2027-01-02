"""Which model settings the forecasting pipeline's steps use.

The YAML's settings, then the CLI overrides that were given. The device flags
follow the machine, and the YAML can only restrict them.
"""
# pyright: reportMissingImports=false

import json
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pytest

from src.workflows.forecasting import pipeline
from src.workflows.forecasting.modeling import INFERENCE_BATCH_SIZE
from tests.stand_in_models import StandInForecaster, use_stand_in_forecasters

YAML = {"num_epochs": 35, "batch_size": 256}


class FakeModel:
    config = None

    def fit(self, train_data, output_dir):
        del train_data, output_dir
        return {"loss": 0.1}

    def save(self, save_path):
        Path(save_path).write_text("ok", encoding="utf-8")


@pytest.fixture(autouse=True)
def _no_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "phase_evaluate_and_plot", lambda **_kwargs: None)


def _on_a_machine(monkeypatch: pytest.MonkeyPatch, *, gpu: bool) -> None:
    monkeypatch.setattr(
        pipeline,
        "runtime_get_gpu_info",
        lambda _logger: {"gpu_available": gpu, "gpu_count": int(gpu)},
    )


def _train(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    num_epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    yaml: Optional[dict[str, Any]] = None,
    gpu: bool = False,
) -> dict[str, Any]:
    """Run step 5; the settings its model is built from."""
    built: list[dict[str, Any]] = []

    def create_model(_model_type: str, settings: dict[str, Any]) -> FakeModel:
        built.append(dict(settings))
        return FakeModel()

    _on_a_machine(monkeypatch, gpu=gpu)
    monkeypatch.setattr(pipeline, "create_model", create_model)
    combined = pd.DataFrame(
        {
            "patient_id": [1],
            "id": [1],
            "datetime": [pd.Timestamp("2025-01-01")],
            "bg_mM": [6.0],
        }
    )

    pipeline.step5_train_model(
        model_type="ttm",
        combined_data=combined,
        dataset_names=["demo"],
        training_columns=list(combined.columns),
        config_dir="configs/data/holdout_10pct",
        output_dir=tmp_path.as_posix(),
        num_epochs=num_epochs,
        batch_size=batch_size,
        model_config_overrides=YAML if yaml is None else yaml,
    )
    (settings,) = built
    return settings


def _load(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    num_epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    yaml: Optional[dict[str, Any]] = None,
    gpu: bool = False,
) -> dict[str, Any]:
    """Run step 6; the settings its model is loaded with."""
    loaded: list[dict[str, Any]] = []

    def load_model(_model_type: str, _path: str, settings: dict[str, Any]) -> FakeModel:
        loaded.append(dict(settings))
        return FakeModel()

    _on_a_machine(monkeypatch, gpu=gpu)
    monkeypatch.setattr(pipeline, "load_model", load_model)
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_text("ok", encoding="utf-8")

    pipeline.step6_load_checkpoint(
        model_type="ttm",
        model_path=checkpoint,
        training_columns=["bg_mM"],
        dataset_names=["demo"],
        config_dir="configs/data/holdout_10pct",
        output_dir=tmp_path.as_posix(),
        num_epochs=num_epochs,
        batch_size=batch_size,
        model_config_overrides=YAML if yaml is None else yaml,
    )
    (settings,) = loaded
    return settings


def _zero_shot(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    model_type: str = "ttm",
    batch_size: Optional[int] = None,
    yaml: Optional[dict[str, Any]] = None,
    gpu: bool = False,
) -> Any:
    """Run step 4 with the real factory; the config of the model it builds."""
    _on_a_machine(monkeypatch, gpu=gpu)
    use_stand_in_forecasters(monkeypatch)
    monkeypatch.setattr(StandInForecaster, "supports_zero_shot", True, raising=False)

    model = pipeline.step4_zero_shot_evaluation(
        model_type=model_type,
        dataset_names=["demo"],
        training_columns=["bg_mM"],
        config_dir="configs/data/holdout_10pct",
        output_dir=tmp_path.as_posix(),
        batch_size=batch_size,
        model_config_overrides=yaml,
    )
    return model.config


# --- Step 5 -------------------------------------------------------------------


def test_step5_keeps_the_yaml_settings_when_no_cli_override_is_given(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _train(monkeypatch, tmp_path)

    assert (settings["num_epochs"], settings["batch_size"]) == (35, 256)


def test_step5_cli_overrides_replace_the_yaml_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _train(monkeypatch, tmp_path, num_epochs=2, batch_size=16)

    assert (settings["num_epochs"], settings["batch_size"]) == (2, 16)


# --- Device flags -------------------------------------------------------------


@pytest.mark.parametrize("gpu", [True, False])
def test_the_device_flags_follow_the_machine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gpu: bool
) -> None:
    settings = _train(monkeypatch, tmp_path, gpu=gpu)

    assert (settings["use_cpu"], settings["fp16"]) == (not gpu, gpu)


def test_a_yaml_can_keep_a_gpu_machine_off_the_gpu_and_off_fp16(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    yaml = {"use_cpu": True, "fp16": False}

    settings = _train(monkeypatch, tmp_path, yaml=yaml, gpu=True)

    assert (settings["use_cpu"], settings["fp16"]) == (True, False)


def test_a_yaml_can_turn_off_fp16_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _train(monkeypatch, tmp_path, yaml={"fp16": False}, gpu=True)

    assert (settings["use_cpu"], settings["fp16"]) == (False, False)


def test_a_yaml_cannot_turn_on_the_gpu_or_fp16_without_a_gpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    yaml = {"use_cpu": False, "fp16": True}

    settings = _train(monkeypatch, tmp_path, yaml=yaml, gpu=False)

    assert (settings["use_cpu"], settings["fp16"]) == (True, False)


def test_device_flags_are_left_out_for_a_model_without_them() -> None:
    settings = pipeline._model_settings("tft", None, gpu_available=True)

    assert settings == {}


# --- The batch size option ----------------------------------------------------


def test_the_batch_size_option_is_for_training_and_prediction() -> None:
    """Also for a model that has a setting for each, whatever its YAML says."""
    yaml = {"batch_size": 256, "eval_batch_size": 512}

    settings = pipeline._model_settings(
        "chronos2", yaml, gpu_available=True, batch_size=16
    )

    assert (settings["batch_size"], settings["eval_batch_size"]) == (16, 16)


def test_without_the_batch_size_option_the_yaml_sets_each_batch_size() -> None:
    yaml = {"batch_size": 256, "eval_batch_size": 512}

    settings = pipeline._model_settings(
        "chronos2", yaml, gpu_available=True, batch_size=None
    )

    assert (settings["batch_size"], settings["eval_batch_size"]) == (256, 512)


def test_the_batch_size_option_adds_no_setting_a_model_lacks() -> None:
    settings = pipeline._model_settings("ttm", None, gpu_available=True, batch_size=16)

    assert settings["batch_size"] == 16
    assert "eval_batch_size" not in settings


# --- Step 6 -------------------------------------------------------------------


@pytest.mark.parametrize("gpu", [True, False])
@pytest.mark.parametrize(
    "overrides", [{}, {"num_epochs": 2, "batch_size": 16}], ids=["yaml", "cli"]
)
def test_step6_loads_with_the_settings_step5_trains_with(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    gpu: bool,
    overrides: dict[str, int],
) -> None:
    """Whether or not step 5 ran: step 6 is given the same inputs, not its result."""
    yaml = {**YAML, "fp16": False}

    trained = _train(monkeypatch, tmp_path, yaml=yaml, gpu=gpu, **overrides)
    loaded = _load(monkeypatch, tmp_path, yaml=yaml, gpu=gpu, **overrides)

    assert loaded == trained
    assert loaded["num_epochs"] == overrides.get("num_epochs", 35)
    assert (loaded["use_cpu"], loaded["fp16"]) == (not gpu, False)


# --- Step 4 -------------------------------------------------------------------


def test_step4_builds_a_pretrained_model_zero_shot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    yaml = {"training_mode": "fine_tune", "num_epochs": 35, "context_length": 144}

    config = _zero_shot(monkeypatch, tmp_path, yaml=yaml)

    assert (config.training_mode, config.num_epochs) == ("zero_shot", 0)
    assert config.freeze_backbone is True
    assert config.context_length == 144


def test_step4_predicts_in_large_batches_unless_told_otherwise(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert _zero_shot(monkeypatch, tmp_path).batch_size == INFERENCE_BATCH_SIZE
    assert _zero_shot(monkeypatch, tmp_path, yaml=YAML).batch_size == 256
    assert _zero_shot(monkeypatch, tmp_path, yaml=YAML, batch_size=16).batch_size == 16


def test_step4_gives_chronos2_the_batch_size_option_to_predict_with(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = _zero_shot(monkeypatch, tmp_path, model_type="chronos2", batch_size=16)

    assert config.eval_batch_size == 16


def test_step4_uses_the_device_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = _zero_shot(monkeypatch, tmp_path, yaml={"fp16": False}, gpu=True)

    assert (config.use_cpu, config.fp16) == (False, False)


def test_step4_skips_a_model_that_must_be_trained(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _on_a_machine(monkeypatch, gpu=False)
    use_stand_in_forecasters(monkeypatch)
    monkeypatch.setattr(StandInForecaster, "supports_zero_shot", False, raising=False)

    model = pipeline.step4_zero_shot_evaluation(
        model_type="tft",
        dataset_names=["demo"],
        training_columns=["bg_mM"],
        config_dir="configs/data/holdout_10pct",
        output_dir=tmp_path.as_posix(),
    )

    assert model is None


# --- The run -------------------------------------------------------------------


def test_the_run_hands_its_steps_only_what_the_yaml_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """So a step can tell a setting the YAML makes from a schema default.

    Step 4 depends on it: a YAML that sets no batch size leaves the inference
    batch size in place. The manifest still records the defaults.
    """
    model_yaml = tmp_path / "ttm.yaml"
    model_yaml.write_text("num_epochs: 3\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "model.pt").write_text("checkpoint")
    seen: dict[str, Any] = {}

    def load_checkpoint(**settings: Any) -> Any:
        seen.update(settings)
        return StandInForecaster(None)

    monkeypatch.setattr(pipeline, "_is_existing_run_directory", lambda _path: True)
    monkeypatch.setattr(pipeline, "step6_load_checkpoint", load_checkpoint)
    args = pipeline.build_cli_parser().parse_args(
        ["--model-type", "ttm", "--datasets", "lynch_2022"]
        + ["--output-dir", str(run_dir), "--model-config", str(model_yaml)]
        + ["--skip-steps", "1", "2", "3", "4", "5", "7"]
    )

    assert pipeline.run_with_args(args) == 0

    assert seen["model_config_overrides"] == {"num_epochs": 3}
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    recorded = manifest["resolved_runtime_config"]["model_config_overrides"]
    assert (recorded["num_epochs"], recorded["batch_size"]) == (3, 64)
