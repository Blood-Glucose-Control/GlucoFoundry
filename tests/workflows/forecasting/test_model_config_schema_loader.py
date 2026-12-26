"""Tests for schema-validated model config loading."""
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false

from pathlib import Path

import pytest

from src.config.schemas import build_model_runtime_config
from src.workflows.forecasting.modeling import load_model_config_from_yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


def _template_baseline(family: str) -> Path:
    """Canonical per-family baseline config fixture.

    The nocturnal sweep families' manual ablation grids were removed (#98) once
    their Optuna sweeps became the source of truth, so schema-loader fixtures for
    those families use the stable ``templates/experiment`` baselines instead of
    experiment artifacts.
    """
    return (
        REPO_ROOT
        / "templates"
        / "experiment"
        / "configs"
        / "models"
        / family
        / "baseline.yaml"
    )


TSMIXER_SMOKE_CONFIG_PATH = _template_baseline("tsmixer")
TIDE_SMOKE_CONFIG_PATH = _template_baseline("tide")
TTM_SMOKE_CONFIG_PATH = (
    REPO_ROOT
    / "experiments"
    / "nocturnal"
    / "configs"
    / "models"
    / "ttm"
    / "00_zs_cgm_only.yaml"
)
SUNDIAL_SMOKE_CONFIG_PATH = (
    REPO_ROOT
    / "experiments"
    / "nocturnal"
    / "configs"
    / "models"
    / "sundial"
    / "00_baseline.yaml"
)
MOIRAI_SMOKE_CONFIG_PATH = _template_baseline("moirai")
MOMENT_SMOKE_CONFIG_PATH = (
    REPO_ROOT
    / "experiments"
    / "nocturnal"
    / "configs"
    / "models"
    / "moment"
    / "00_baseline.yaml"
)
TIMEGRAD_SMOKE_CONFIG_PATH = (
    REPO_ROOT
    / "experiments"
    / "nocturnal"
    / "configs"
    / "models"
    / "timegrad"
    / "00_baseline.yaml"
)
TOTO_SMOKE_CONFIG_PATH = (
    REPO_ROOT
    / "experiments"
    / "nocturnal"
    / "configs"
    / "models"
    / "toto"
    / "00_bg_only.yaml"
)
TIMESFM_SMOKE_CONFIG_PATH = _template_baseline("timesfm")
CGM_JEPA_SMOKE_CONFIG_PATH = _template_baseline("cgm_jepa")
AUTOGLUON_SCHEMA_SMOKE_CONFIGS = {
    "chronos2": _template_baseline("chronos2"),
    "deepar": _template_baseline("deepar"),
    "gbm": _template_baseline("gbm"),
    "naive_baseline": _template_baseline("naive_baseline"),
    "patchtst": _template_baseline("patchtst"),
    "statistical": _template_baseline("statistical"),
    "tft": _template_baseline("tft"),
    "tide": TIDE_SMOKE_CONFIG_PATH,
}


def _write(path: Path, content: str) -> str:
    path.write_text(content, encoding="utf-8")
    return str(path)


def test_tsmixer_model_config_validates_and_loads(tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "tsmixer_valid.yaml",
        """
model_type: tsmixer
training_mode: from_scratch
context_length: 128
forecast_length: 96
hidden_size: 32
ff_size: 32
num_blocks: 1
dropout: 0.1
learning_rate: 0.001
covariate_cols: [iob, cob]
target_col: bg_mM
patient_col: patient_id
time_col: datetime
interval_mins: 5
imputation_threshold_mins: 45
""".strip(),
    )

    loaded = load_model_config_from_yaml(config_path, model_type="tsmixer")
    assert loaded["model_type"] == "tsmixer"
    assert loaded["context_length"] == 128
    assert loaded["covariate_cols"] == ["iob", "cob"]


@pytest.mark.parametrize(
    ("model_type", "config_path"),
    tuple(AUTOGLUON_SCHEMA_SMOKE_CONFIGS.items()),
)
def test_autogluon_model_configs_validate_via_schema_loader(
    model_type: str, config_path: Path
) -> None:
    loaded = load_model_config_from_yaml(str(config_path), model_type=model_type)

    assert loaded["model_type"] == model_type
    assert loaded["context_length"] > 0
    assert loaded["forecast_length"] > 0


def test_gbm_model_config_routes_strategy_and_backend() -> None:
    loaded = load_model_config_from_yaml(
        str(AUTOGLUON_SCHEMA_SMOKE_CONFIGS["gbm"]),
        model_type="gbm",
    )

    assert loaded["model_type"] == "gbm"
    assert loaded["strategy"] == "recursive"
    assert loaded["backend"] == "lightgbm"
    assert loaded["lags"] == [1, 2, 3, 6, 12]
    assert loaded["model_hyperparameters"]["num_boost_round"] == 300


def test_gbm_schema_context_length_default_matches_dataclass() -> None:
    from src.config.schemas.model_configs import GBMModelConfigSchema
    from src.models.gbm.config import GBMConfig

    # A GBM YAML that omits context_length must validate to the dataclass
    # default (288), not the AutoGluon base default (512).
    assert GBMModelConfigSchema().context_length == GBMConfig().context_length == 288


def test_gbm_model_config_rejects_unknown_backend(tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "gbm_bad_backend.yaml",
        """
model_type: gbm
context_length: 288
forecast_length: 24
strategy: recursive
backend: not_a_real_backend
""".strip(),
    )

    with pytest.raises(ValueError):
        load_model_config_from_yaml(config_path, model_type="gbm")


BASELINES_SMOKE_CONFIG_PATH = _template_baseline("baselines")


def test_baselines_model_config_validates_via_schema_loader() -> None:
    loaded = load_model_config_from_yaml(
        str(BASELINES_SMOKE_CONFIG_PATH), model_type="baselines"
    )

    assert loaded["model_type"] == "baselines"
    assert loaded["model_name"] == "linear"
    assert loaded["context_length"] > 0
    assert loaded["forecast_length"] > 0


def test_baselines_model_config_rejects_invalid_model_name(tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "baselines_bad_name.yaml",
        """
model_type: baselines
context_length: 48
forecast_length: 12
model_name: not_a_real_variant
""".strip(),
    )

    with pytest.raises(ValueError):
        load_model_config_from_yaml(config_path, model_type="baselines")


def test_baselines_schema_coerces_ridge_alpha_string() -> None:
    runtime = build_model_runtime_config(
        "baselines",
        {
            "model_type": "baselines",
            "context_length": 48,
            "forecast_length": 12,
            "model_name": "linear",
            "ridge_alpha": "0.5",
        },
    )
    assert runtime["ridge_alpha"] == pytest.approx(0.5)
    assert runtime["model_name"] == "linear"


def test_baselines_schema_reports_unknown_field() -> None:
    with pytest.raises(ValueError) as exc_info:
        build_model_runtime_config(
            "baselines",
            {
                "model_type": "baselines",
                "context_length": 48,
                "forecast_length": 12,
                "unknown_field": True,
            },
        )

    assert "unknown_field" in str(exc_info.value)


def test_ttm_model_config_validates_via_schema_loader() -> None:
    loaded = load_model_config_from_yaml(
        str(TTM_SMOKE_CONFIG_PATH),
        model_type="ttm",
    )

    assert loaded["model_type"] == "ttm"
    assert loaded["training_mode"] == "zero_shot"
    assert loaded["target_col"] == "bg_mM"


def test_sundial_model_config_validates_via_schema_loader() -> None:
    loaded = load_model_config_from_yaml(
        str(SUNDIAL_SMOKE_CONFIG_PATH),
        model_type="sundial",
    )

    assert loaded["model_type"] == "sundial"
    assert loaded["num_samples"] == 50
    assert loaded["training_mode"] == "zero_shot"


def test_moirai_model_config_validates_via_schema_loader() -> None:
    loaded = load_model_config_from_yaml(
        str(MOIRAI_SMOKE_CONFIG_PATH),
        model_type="moirai",
    )

    assert loaded["model_type"] == "moirai"
    assert loaded["patch_size"] == "auto"
    assert loaded["num_samples"] == 50
    assert loaded["past_covariate_dim"] == 0


def test_moment_model_config_validates_via_schema_loader() -> None:
    loaded = load_model_config_from_yaml(
        str(MOMENT_SMOKE_CONFIG_PATH),
        model_type="moment",
    )

    assert loaded["model_type"] == "moment"
    assert loaded["model_path"] == "AutonLab/MOMENT-1-small"
    assert loaded["use_wrapper_normalization"] is False
    assert loaded["covariate_cols"] == []


def test_timegrad_model_config_validates_via_schema_loader() -> None:
    loaded = load_model_config_from_yaml(
        str(TIMEGRAD_SMOKE_CONFIG_PATH),
        model_type="timegrad",
    )

    assert loaded["model_type"] == "timegrad"
    assert loaded["training_mode"] == "from_scratch"
    assert loaded["diff_steps"] == 100


def test_toto_model_config_validates_via_schema_loader() -> None:
    loaded = load_model_config_from_yaml(
        str(TOTO_SMOKE_CONFIG_PATH),
        model_type="toto",
    )

    assert loaded["model_type"] == "toto"
    assert loaded["training_mode"] == "fine_tune"
    assert loaded["learning_rate"] == pytest.approx(1.0e-4)
    assert loaded["max_steps"] == 10000


def test_timesfm_model_config_validates_via_schema_loader() -> None:
    loaded = load_model_config_from_yaml(
        str(TIMESFM_SMOKE_CONFIG_PATH),
        model_type="timesfm",
    )

    assert loaded["model_type"] == "timesfm"
    assert loaded["training_mode"] == "fine_tune"
    assert loaded["forecast_length"] == 96
    assert loaded["torch_dtype"] == "bfloat16"


@pytest.mark.parametrize("model_type", ["deepar", "patchtst", "tft", "tide"])
def test_autogluon_model_config_reads_learning_rate(model_type: str) -> None:
    runtime_config = build_model_runtime_config(
        model_type=model_type,
        config_data={
            "context_length": 128,
            "forecast_length": 96,
            "learning_rate": 0.003,
        },
    )

    assert runtime_config["learning_rate"] == pytest.approx(0.003)


def test_ttm_schema_reports_unknown_field() -> None:
    with pytest.raises(ValueError) as exc_info:
        build_model_runtime_config(
            model_type="ttm",
            config_data={"context_length": 128, "forecast_length": 96, "unknown": 1},
        )

    assert "unknown" in str(exc_info.value)


def test_sundial_schema_enforces_zero_shot_mode() -> None:
    with pytest.raises(ValueError) as exc_info:
        build_model_runtime_config(
            model_type="sundial",
            config_data={
                "context_length": 128,
                "forecast_length": 96,
                "training_mode": "fine_tune",
            },
        )

    assert "training_mode" in str(exc_info.value)
    assert "zero_shot" in str(exc_info.value)


def test_timesfm_schema_passes_settings_through() -> None:
    runtime_config = build_model_runtime_config(
        model_type="timesfm",
        config_data={
            "context_length": 128,
            "forecast_length": 96,
            "model_path": "google/timesfm-2.0-500m-pytorch",
            "learning_rate": 0.0002,
        },
    )

    assert runtime_config["model_path"] == "google/timesfm-2.0-500m-pytorch"
    assert runtime_config["forecast_length"] == 96
    assert runtime_config["learning_rate"] == pytest.approx(0.0002)


def test_timesfm_schema_reports_unknown_field() -> None:
    with pytest.raises(ValueError) as exc_info:
        build_model_runtime_config(
            model_type="timesfm",
            config_data={"context_length": 128, "forecast_length": 96, "unknown": 1},
        )

    assert "unknown" in str(exc_info.value)


def test_cgm_jepa_model_config_validates_via_schema_loader() -> None:
    loaded = load_model_config_from_yaml(
        str(CGM_JEPA_SMOKE_CONFIG_PATH),
        model_type="cgm_jepa",
    )

    assert loaded["model_type"] == "cgm_jepa"
    assert loaded["context_length"] == 288
    assert loaded["forecast_length"] == 24
    assert loaded["pretrained_subfolder"] == "cgm_jepa"


def test_cgm_jepa_schema_reports_unknown_field() -> None:
    with pytest.raises(ValueError) as exc_info:
        build_model_runtime_config(
            model_type="cgm_jepa",
            config_data={"context_length": 288, "forecast_length": 24, "unknown": 1},
        )

    assert "unknown" in str(exc_info.value)


@pytest.mark.parametrize("context_length", [12, 30])
def test_cgm_jepa_schema_rejects_bad_context_length(
    context_length: int,
) -> None:
    with pytest.raises(ValueError) as exc_info:
        build_model_runtime_config(
            model_type="cgm_jepa",
            config_data={"context_length": context_length, "forecast_length": 24},
        )

    assert "context_length" in str(exc_info.value)


def test_moirai_schema_enforces_covariate_dim_parity() -> None:
    with pytest.raises(ValueError) as exc_info:
        build_model_runtime_config(
            model_type="moirai",
            config_data={
                "context_length": 128,
                "forecast_length": 96,
                "past_covariate_dim": 1,
                "covariate_cols": [],
            },
        )

    assert "past_covariate_dim" in str(exc_info.value)
    assert "covariate_cols" in str(exc_info.value)


def test_tide_schema_enforces_encoder_decoder_dim_parity() -> None:
    with pytest.raises(ValueError) as exc_info:
        build_model_runtime_config(
            model_type="tide",
            config_data={
                "context_length": 128,
                "forecast_length": 96,
                "encoder_hidden_dim": 256,
                "decoder_hidden_dim": 128,
            },
        )

    assert "encoder_hidden_dim" in str(exc_info.value)
    assert "decoder_hidden_dim" in str(exc_info.value)


def test_tide_schema_enforces_from_scratch_training_mode() -> None:
    with pytest.raises(ValueError) as exc_info:
        build_model_runtime_config(
            model_type="tide",
            config_data={
                "context_length": 128,
                "forecast_length": 96,
                "training_mode": "fine_tune",
            },
        )

    assert "training_mode" in str(exc_info.value)


def test_tide_schema_enforces_mean_scaling() -> None:
    with pytest.raises(ValueError) as exc_info:
        build_model_runtime_config(
            model_type="tide",
            config_data={
                "context_length": 128,
                "forecast_length": 96,
                "scaling": "std",
            },
        )

    assert "scaling" in str(exc_info.value)


def test_chronos2_schema_default_covariates_match_model_default() -> None:
    runtime_config = build_model_runtime_config(
        model_type="chronos2",
        config_data={
            "context_length": 128,
            "forecast_length": 96,
        },
    )

    assert runtime_config["covariate_cols"] == []


def test_chronos2_schema_reports_field_specific_numeric_error() -> None:
    with pytest.raises(ValueError) as exc_info:
        build_model_runtime_config(
            model_type="chronos2",
            config_data={
                "context_length": 128,
                "forecast_length": 96,
                "fine_tune_lr": "not-a-number",
            },
        )

    assert "fine_tune_lr must be a numeric value" in str(exc_info.value)


def test_tide_schema_default_parity_matches_model_defaults() -> None:
    runtime_config = build_model_runtime_config(
        model_type="tide",
        config_data={
            "context_length": 128,
            "forecast_length": 96,
        },
    )

    assert runtime_config["training_mode"] == "from_scratch"
    assert runtime_config["scaling"] == "mean"
    assert runtime_config["learning_rate"] == pytest.approx(1.0e-3)


def test_tsmixer_model_config_reports_schema_errors(tmp_path: Path) -> None:
    config_path = _write(
        tmp_path / "tsmixer_invalid.yaml",
        """
model_type: tsmixer
context_length: "128"
unknown_field: true
""".strip(),
    )

    with pytest.raises(ValueError) as exc_info:
        load_model_config_from_yaml(config_path, model_type="tsmixer")

    message = str(exc_info.value)
    assert config_path in message
    assert "context_length" in message
    assert "unknown_field" in message


def test_chronos2_model_config_reports_joint_target_schema_errors(
    tmp_path: Path,
) -> None:
    config_path = _write(
        tmp_path / "chronos2_invalid_joint_target.yaml",
        """
model_type: chronos2
context_length: 512
forecast_length: 96
joint_target_cols: [iob]
target_col: bg_mM
""".strip(),
    )

    with pytest.raises(ValueError) as exc_info:
        load_model_config_from_yaml(config_path, model_type="chronos2")

    assert "joint_target_cols" in str(exc_info.value)


def test_tsmixer_schema_builds_runtime_config() -> None:
    runtime_config = build_model_runtime_config(
        model_type="tsmixer",
        config_data={
            "context_length": 128,
            "forecast_length": 96,
            "learning_rate": 0.002,
            "covariate_cols": ["iob", "cob"],
            "use_cpu": True,
        },
    )

    assert runtime_config["learning_rate"] == pytest.approx(0.002)
    assert runtime_config["covariate_cols"] == ["iob", "cob"]
    assert runtime_config["use_cpu"] is True
    assert runtime_config["context_length"] == 128
    assert runtime_config["forecast_length"] == 96


def test_tsmixer_smoke_profile_validates_via_schema_loader() -> None:
    loaded = load_model_config_from_yaml(
        str(TSMIXER_SMOKE_CONFIG_PATH),
        model_type="tsmixer",
    )

    assert loaded["model_type"] == "tsmixer"
    assert loaded["training_mode"] == "from_scratch"
    assert loaded["covariate_cols"] == []
    assert loaded["quantile_levels"] == [0.1, 0.5, 0.9]


def test_tsmixer_smoke_profile_builds_runtime_payload() -> None:
    loaded = load_model_config_from_yaml(
        str(TSMIXER_SMOKE_CONFIG_PATH),
        model_type="tsmixer",
    )
    runtime_config = build_model_runtime_config("tsmixer", loaded)

    assert runtime_config["learning_rate"] == pytest.approx(0.001)
    assert runtime_config["num_epochs"] == 1
    assert runtime_config["batch_size"] == 32
    assert runtime_config["target_col"] == "bg_mM"
    assert runtime_config["patient_col"] == "patient_id"
    assert runtime_config["time_col"] == "datetime"


@pytest.mark.parametrize("model_type", ["unknown_model", ""])
def test_an_unknown_model_type_names_the_known_ones(model_type: str) -> None:
    with pytest.raises(ValueError, match="Unknown model type.*tsmixer"):
        build_model_runtime_config(model_type, {})
    with pytest.raises(ValueError, match="Unknown model type.*tsmixer"):
        load_model_config_from_yaml(
            str(TSMIXER_SMOKE_CONFIG_PATH), model_type=model_type
        )
