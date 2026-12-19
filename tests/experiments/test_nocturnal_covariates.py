# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the nocturnal covariate / model-capability helpers."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.nocturnal.covariates import (
    COVARIATE_RECORD_FIELDS,
    MISMATCH_INPUT_SET,
    MODEL_PROPERTIES,
    bucket_from_covariates,
    check_covariate_inputs,
    covariate_config_overrides,
    input_set_from_covariates,
    model_supports_past_covariates,
    narrow_to_trained_channels,
    run_model_label,
    trained_covariate_config,
)


# Models that consume past covariates. These are gated by ``run_evaluation.py``
# before a run starts, so a wrong flag here either rejects valid
# ``--covariate-cols`` runs or lets a model silently drop them.
@pytest.mark.parametrize(
    "model", ["tsmixer", "tft", "chronos2", "moirai2", "timesfm3", "ttm"]
)
def test_covariate_capable_models_supported(model: str) -> None:
    assert model_supports_past_covariates(model) is True


@pytest.mark.parametrize(
    "model",
    [
        "naive_baseline",
        "unknown_model_xyz",
        "patchtst",
        "deepar",
        "tide",
        "gbm",
        "cgm_jepa",
    ],
)
def test_non_covariate_models_not_supported(model: str) -> None:
    # Unknown / bare keys without a registry match default to False.
    assert model_supports_past_covariates(model) is False


def test_supports_past_covariates_matches_base_name_variant() -> None:
    # Keys may carry a ``parent/variant`` suffix; an unmatched full name falls
    # back to the base model (e.g. ``chronos2/v2`` -> ``chronos2``).
    assert (
        model_supports_past_covariates("chronos2/v2")
        == (MODEL_PROPERTIES["chronos2"]["supports_past_covariates"])
    )


def test_patchtst_registry_flags_match_implementation() -> None:
    # PatchTST is AutoGluon-backed with quantile output, but AutoGluon only
    # gives it known (future) covariates, so past-only IOB/COB are dropped.
    entry = MODEL_PROPERTIES["patchtst"]
    assert entry["supports_past_covariates"] is False
    assert entry["probabilistic"] is True
    assert entry["univariate_only"] is False


# Families that pass IOB/COB to AutoGluon as past covariates, with the
# AutoGluon model that does the forecasting.
_AUTOGLUON_MODELS = {
    "deepar": ["DeepAR"],
    "patchtst": ["PatchTST"],
    "tft": ["TemporalFusionTransformer"],
    "tide": ["TiDE"],
    "gbm": ["RecursiveTabular", "DirectTabular"],
    "chronos2": ["Chronos2"],
}


@pytest.mark.parametrize(("family", "ag_models"), sorted(_AUTOGLUON_MODELS.items()))
def test_registry_matches_autogluon_past_covariate_support(
    family: str, ag_models: list[str]
) -> None:
    # AutoGluon silently drops past covariates for models that don't support
    # them, so the registry must agree with AutoGluon itself.
    registry = pytest.importorskip("autogluon.timeseries.models.registry")
    for name in ag_models:
        ag_class = registry.ModelRegistry.get_model_class(name)
        assert (
            MODEL_PROPERTIES[family]["supports_past_covariates"]
            is ag_class._supports_past_covariates
        ), name


@pytest.mark.parametrize(
    ("cov_cols", "expected"),
    [
        (None, "glucose"),
        ([], "glucose"),
        (["hour_sin", "hour_cos"], "glucose"),
        (["iob"], "iob"),
        (["insulin_availability"], "iob"),
        (["iob", "cob"], "iob_cob"),
        (["IOB", "carbs", "hour_sin"], "iob_cob"),
        (["cob"], "other"),
        (["iob", "step_count"], "other"),
    ],
)
def test_input_set_from_covariates(cov_cols, expected: str) -> None:
    assert input_set_from_covariates(cov_cols) == expected


def test_check_covariate_inputs_matches_when_consumed_and_present() -> None:
    config = SimpleNamespace(covariate_cols=["iob", "cob"])
    check = check_covariate_inputs("chronos2", config, ["iob", "cob"], ["iob", "cob"])
    assert check.configured == check.effective == ("iob", "cob")
    assert check.input_set == "iob_cob"
    assert check.problems == ()


def test_missing_data_keeps_the_configured_arm() -> None:
    # The model still receives a COB channel (all-NaN), so the run is an
    # iob_cob run with a coverage gap, not an IOB run.
    config = SimpleNamespace(covariate_cols=["iob", "cob"])
    missing = check_covariate_inputs("chronos2", config, ["iob", "cob"], ["iob"])
    assert missing.configured == ("iob", "cob")
    assert missing.effective == ("iob",)
    assert missing.input_set == "iob_cob"
    assert missing.config_problems == ()
    assert any("not present" in p for p in missing.data_problems)
    assert missing.problems == missing.data_problems


def test_unsupported_covariates_are_a_configuration_problem() -> None:
    unsupported = check_covariate_inputs(
        "patchtst", SimpleNamespace(covariate_cols=["iob"]), ["iob"], ["iob"]
    )
    assert unsupported.configured == unsupported.effective == ()
    assert unsupported.input_set == "glucose"
    assert any("does not consume" in p for p in unsupported.config_problems)


def test_check_covariate_inputs_flags_checkpoint_mismatch() -> None:
    # A checkpoint trained with IOB but evaluated glucose-only would have IOB
    # filled in by the adapter: the run belongs to neither arm.
    trained = SimpleNamespace(covariate_cols=["iob"])
    check = check_covariate_inputs("tft", trained, [], ["iob"])
    assert check.effective == ()
    assert check.input_set == MISMATCH_INPUT_SET
    assert any("not requested" in p for p in check.config_problems)


def test_check_covariate_inputs_uses_ttm_input_features() -> None:
    config = SimpleNamespace(input_features=["iob"])
    matched = check_covariate_inputs("ttm", config, ["iob"], ["iob", "cob"])
    assert matched.input_set == "iob" and matched.problems == ()
    ignored = check_covariate_inputs("ttm", config, ["iob", "ia"], ["iob", "ia"])
    assert ignored.configured == ("iob",) and "ia" in ignored.config_problems[0]
    # A TTM trained with IOB is not a glucose-only arm when IOB isn't requested.
    glucose = check_covariate_inputs("ttm", config, [], ["iob"])
    assert glucose.input_set == "mismatch"


def test_ttm_checkpoints_count_only_the_channels_they_were_fitted_on() -> None:
    menu = ["cob", "iob", "step_count"]
    ttm = SimpleNamespace(
        config=SimpleNamespace(input_features=list(menu)),
        preprocessor=SimpleNamespace(observable_columns=["iob"]),
    )
    narrow_to_trained_channels("ttm", ttm)
    assert ttm.config.input_features == ["iob"]
    check = check_covariate_inputs("ttm", ttm.config, ["iob"], ["iob", "cob"])
    assert check.input_set == "iob" and check.problems == ()

    unfitted = SimpleNamespace(
        config=SimpleNamespace(input_features=list(menu)), preprocessor=None
    )
    narrow_to_trained_channels("ttm", unfitted)
    assert unfitted.config.input_features == menu


def test_multi_target_chronos2_consumes_its_co_targets() -> None:
    # Multi-target Chronos-2 ignores covariate_cols and conditions on the
    # joint co-targets, so those decide the arm.
    joint = SimpleNamespace(
        covariate_cols=["iob"],
        is_multitarget=True,
        target_col="bg_mM",
        joint_target_cols=["bg_mM", "cob"],
    )
    check = check_covariate_inputs("chronos2", joint, ["iob"], ["iob", "cob"])
    assert check.consumed == ("cob",)
    assert check.configured == ()
    assert any("not consumed" in p for p in check.config_problems)
    assert check.input_set == MISMATCH_INPUT_SET

    matched = check_covariate_inputs("chronos2", joint, ["cob"], ["cob"])
    assert matched.configured == ("cob",) and matched.config_problems == ()


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("chronos2", {"covariate_cols": ["iob", "cob"]}),
        ("ttm", {"input_features": ["iob", "cob"]}),
        ("moirai", {"covariate_cols": ["iob", "cob"], "past_covariate_dim": 2}),
        ("moirai2", {"covariate_cols": ["iob", "cob"], "past_covariate_dim": 2}),
        ("patchtst", {}),
    ],
)
def test_covariate_config_overrides_target_the_models_own_fields(
    model: str, expected: dict
) -> None:
    assert covariate_config_overrides(model, ["iob", "cob"]) == expected


def test_covariate_record_lists_every_recorded_field() -> None:
    check = check_covariate_inputs(
        "tft", SimpleNamespace(covariate_cols=["iob"]), ["iob", "cob"], ["iob"]
    )
    record = check.record()
    assert tuple(record) == COVARIATE_RECORD_FIELDS
    assert record["requested_covariates"] == ["iob", "cob"]
    assert record["covariate_problems"] == list(check.problems)


@pytest.mark.parametrize(
    ("mode", "cov_cols", "expected"),
    [
        ("zeroshot", None, "zero_shot"),
        ("finetuned", [], "bg_only"),
        ("finetuned", ["iob"], "iob"),
        ("finetuned", ["iob", "cob"], "iob_cob"),
        ("finetuned", ["insulin_availability", "carbs"], "iob_cob"),
    ],
)
def test_bucket_from_covariates(mode: str, cov_cols, expected: str) -> None:
    assert bucket_from_covariates(mode, cov_cols) == expected


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        ({"model": "tft"}, "tft"),  # older run without input_set
        ({"model": "tft", "input_set": "glucose"}, "tft"),
        ({"model": "tft", "input_set": "iob_cob"}, "tft+iob_cob"),
        ({"model": "chronos2", "input_set": "iob"}, "chronos2+iob"),
        ({"dataset": "d"}, None),
        ([], None),
    ],
)
def test_run_model_label(summary, expected) -> None:
    assert run_model_label(summary) == expected


def test_resolve_requested_covariates_precedence() -> None:
    from experiments.nocturnal.run_evaluation import resolve_requested_covariates

    yaml_cfg = {"covariate_cols": ["iob"]}
    # CLI wins, including an explicit empty list (glucose-only).
    assert resolve_requested_covariates(
        ["iob", "cob"], yaml_cfg, has_checkpoint=False
    ) == ["iob", "cob"]
    assert resolve_requested_covariates([], yaml_cfg, has_checkpoint=False) == []
    # Otherwise the YAML.
    assert resolve_requested_covariates(None, yaml_cfg, has_checkpoint=True) == ["iob"]
    # Unspecified: zero-shot is glucose-only; checkpoints decide after loading.
    assert resolve_requested_covariates(None, {}, has_checkpoint=False) == []
    assert resolve_requested_covariates(None, {}, has_checkpoint=True) is None


def test_resolve_requested_covariates_reads_the_models_own_field() -> None:
    from experiments.nocturnal.run_evaluation import resolve_requested_covariates

    ttm_yaml = {"input_features": ["iob"]}
    assert resolve_requested_covariates(
        None, ttm_yaml, has_checkpoint=False, model_name="ttm"
    ) == ["iob"]
    # The CLI still wins.
    assert (
        resolve_requested_covariates(
            [], ttm_yaml, has_checkpoint=False, model_name="ttm"
        )
        == []
    )
    # Models without past covariates still see covariate_cols, so the
    # "does not support past covariates" check can reject them.
    assert resolve_requested_covariates(
        None, {"covariate_cols": ["iob"]}, has_checkpoint=False, model_name="patchtst"
    ) == ["iob"]


@pytest.mark.parametrize("model", ["chronos2", "timesfm3", "ttm"])
def test_yaml_without_covariates_is_not_a_covariate_request(
    tmp_path: Path, model: str
) -> None:
    from experiments.nocturnal.run_evaluation import resolve_requested_covariates
    from src.workflows.forecasting.modeling import load_model_config_from_yaml

    path = tmp_path / "model.yaml"
    path.write_text(f"model_type: {model}\nbatch_size: 8\n")
    explicit = load_model_config_from_yaml(str(path), model, explicit_only=True)
    assert explicit == {"model_type": model, "batch_size": 8}
    for has_checkpoint, expected in ((False, []), (True, None)):
        assert (
            resolve_requested_covariates(
                None, explicit, has_checkpoint=has_checkpoint, model_name=model
            )
            == expected
        )


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload))


def test_trained_covariates_come_from_the_checkpoint(tmp_path: Path) -> None:
    _write_json(
        tmp_path / "config.json",
        {"covariate_cols": ["iob"], "past_covariate_dim": 1, "batch_size": 4},
    )
    assert trained_covariate_config("timesfm3", tmp_path) == {"covariate_cols": ["iob"]}
    assert trained_covariate_config("moirai", tmp_path) == {
        "covariate_cols": ["iob"],
        "past_covariate_dim": 1,
    }
    assert trained_covariate_config("patchtst", tmp_path) == {}


def test_trained_covariates_skip_a_hugging_face_config(tmp_path: Path) -> None:
    # TTM's save_pretrained replaces config.json with the Hugging Face config.
    _write_json(tmp_path / "config.json", {"architectures": ["TinyTimeMixer"]})
    assert trained_covariate_config("ttm", tmp_path) is None
    _write_json(tmp_path / "metadata.json", {"config": {"input_features": ["iob"]}})
    assert trained_covariate_config("ttm", tmp_path) == {"input_features": ["iob"]}


def test_a_request_never_rewrites_a_checkpoints_covariates(tmp_path: Path) -> None:
    from experiments.nocturnal.run_evaluation import covariate_model_overrides

    _write_json(tmp_path / "config.json", {"covariate_cols": ["iob"]})
    trained = covariate_model_overrides("timesfm3", [], str(tmp_path))
    assert trained == {"covariate_cols": ["iob"]}
    check = check_covariate_inputs(
        "timesfm3", SimpleNamespace(**trained), [], ["iob", "cob"]
    )
    assert check.input_set == "mismatch"
    # Zero-shot runs are configured for the request instead.
    assert covariate_model_overrides("timesfm3", [], None) == {"covariate_cols": []}
