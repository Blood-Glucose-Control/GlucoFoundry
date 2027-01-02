"""Settings given to the model factory reach the model (#244, #266).

Every setting a model's schema declares reaches the model's config when it is
given to the factory, and the schema's default applies when it is not. Every
setting a nocturnal search space tunes reaches the model it is tuned for.

The real schemas and config classes are used. Only the model class is replaced
by a stand-in, so these tests run in any venv.
"""

from __future__ import annotations

import dataclasses
import enum
import importlib
import types
import typing
from pathlib import Path
from typing import Any, Iterator

import optuna
import pytest

import experiments.nocturnal.hpo as nocturnal_hpo
from src.config.schemas.model_configs import (
    MODEL_REGISTRY,
    build_model_runtime_config,
)
from src.workflows.forecasting.modeling import (
    INFERENCE_BATCH_SIZE,
    create_model,
    create_model_and_config,
    load_model,
    load_model_config_from_yaml,
)
from tests.stand_in_models import StandInForecaster, use_stand_in_forecasters

REPO_ROOT = Path(__file__).resolve().parents[3]
MODEL_TYPES = sorted(MODEL_REGISTRY)

_MOIRAI_PAST = {"covariate_cols": ["iob"], "past_covariate_dim": 1}
_MOIRAI_KNOWN = {"known_covariate_cols": ["iob"], "known_covariate_dim": 1}
_TIDE_HIDDEN = {"encoder_hidden_dim": 128, "decoder_hidden_dim": 128}

#: Settings for the fields whose value cannot be changed on its own.
EXAMPLES: dict[tuple[str, str], dict[str, Any]] = {
    ("chronos2", "joint_target_cols"): {"joint_target_cols": ["bg_mM", "iob"]},
    **{
        (model_type, field): settings
        for model_type in ("moirai", "moirai2")
        for field, settings in (
            ("covariate_cols", _MOIRAI_PAST),
            ("past_covariate_dim", _MOIRAI_PAST),
            ("known_covariate_cols", _MOIRAI_KNOWN),
            ("known_covariate_dim", _MOIRAI_KNOWN),
        )
    },
    ("tide", "encoder_hidden_dim"): _TIDE_HIDDEN,
    ("tide", "decoder_hidden_dim"): _TIDE_HIDDEN,
    ("ttm", "training_mode"): {"training_mode": "zero_shot", "num_epochs": 0},
}

#: Fields with one allowed value, so there is nothing to change. So has
#: ``imputation_method``, for every model.
SINGLE_VALUED = {
    ("sundial", "training_mode"),
    ("tide", "scaling"),
    ("tide", "training_mode"),
}

SETTINGS = [
    (model_type, field)
    for model_type in MODEL_TYPES
    for field in MODEL_REGISTRY[model_type].schema_type.model_fields
    if field not in ("model_type", "imputation_method")
    and (model_type, field) not in SINGLE_VALUED
]


@pytest.fixture(autouse=True)
def _stand_in_forecasters(monkeypatch: pytest.MonkeyPatch) -> None:
    use_stand_in_forecasters(monkeypatch)


def _schema_fields(model_type: str) -> dict[str, Any]:
    return MODEL_REGISTRY[model_type].schema_type.model_fields


def _candidates(annotation: Any, default: Any) -> Iterator[Any]:
    """Values of the field's type, to try in place of its default."""
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin in (typing.Union, types.UnionType):
        for arg in args:
            if arg is not type(None):
                yield from _candidates(arg, default)
    elif origin is typing.Literal:
        yield from args
    elif annotation is bool:
        yield not default
    elif annotation is int:
        base = default if isinstance(default, int) else 4
        yield from (base + 1, base * 2, base - 1, 1)
    elif annotation is float:
        base = default if isinstance(default, (int, float)) and default else 0.3
        yield from (base / 2, base * 2, 0.25)
    elif annotation is str:
        yield from ("iob", "from_scratch", "fine_tune")
    elif origin is list:
        # Several elements, the strings out of order: a list kept sorted or cut
        # to its first element is a setting lost.
        yield from {
            str: (["iob", "cob"], ["iob"]),
            int: ([5, 3], [3]),
            float: ([0.25, 0.5, 0.75],),
        }[args[0]]
    elif origin is dict:
        yield {"x": 1}


def _changed_settings(model_type: str, field: str) -> dict[str, Any]:
    """Valid settings that give *field* a value other than its default."""
    if (model_type, field) in EXAMPLES:
        return EXAMPLES[(model_type, field)]
    default = build_model_runtime_config(model_type, {}).get(field)
    annotation = _schema_fields(model_type)[field].annotation
    for value in _candidates(annotation, default):
        if value == default:
            continue
        try:
            build_model_runtime_config(model_type, {field: value})
        except ValueError:
            continue
        return {field: value}
    raise AssertionError(
        f"No valid changed value found for {model_type}.{field}: add one to "
        "EXAMPLES, or to SINGLE_VALUED if the field has one allowed value."
    )


def _plain(value: Any) -> Any:
    """A config value as the schema writes it."""
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, tuple):
        return list(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    return value


def _holds(actual: Any, expected: Any) -> bool:
    """Whether *actual* is *expected*; a nested config may add its defaults."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        return all(
            key in actual and _holds(actual[key], value)
            for key, value in expected.items()
        )
    return actual == expected


def _kept(config: Any, field: str) -> Any:
    return _plain(getattr(config, field, "<not kept>"))


@pytest.mark.parametrize(("model_type", "field"), SETTINGS)
def test_a_given_setting_reaches_the_model(model_type: str, field: str) -> None:
    """No schema field is accepted and then ignored."""
    settings = _changed_settings(model_type, field)

    config = create_model(model_type, settings).config

    assert _holds(_kept(config, field), settings[field]), _kept(config, field)


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_without_settings_the_schema_defaults_apply(model_type: str) -> None:
    """The factory adds no default of its own."""
    config = create_model(model_type).config

    defaults = build_model_runtime_config(model_type, {})
    differing = {
        field: (_kept(config, field), default)
        for field, default in defaults.items()
        if not _holds(_kept(config, field), default)
    }
    assert differing == {}


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_a_setting_given_as_none_counts_as_not_given(model_type: str) -> None:
    default = build_model_runtime_config(model_type, {})["context_length"]
    config = create_model(model_type, {"context_length": None}).config
    assert config.context_length == default

    _, config = create_model_and_config(model_type, context_length=None)
    assert config.context_length == default


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_an_undeclared_setting_is_an_error(model_type: str) -> None:
    """An unknown setting fails; it is never ignored or translated."""
    with pytest.raises(ValueError, match="not_a_setting"):
        create_model(model_type, {"not_a_setting": 1})


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_settings_given_with_a_checkpoint_are_validated(model_type: str) -> None:
    """Also for a model that keeps the config saved with its checkpoint."""
    with pytest.raises(ValueError, match="not_a_setting"):
        create_model_and_config(model_type, checkpoint="/a/checkpoint", not_a_setting=1)
    with pytest.raises(ValueError, match="context_length"):
        create_model_and_config(
            model_type, checkpoint="/a/checkpoint", context_length="long"
        )


def test_an_unknown_model_type_names_the_known_ones() -> None:
    with pytest.raises(ValueError, match="Unknown model type: 'nope'.*chronos2"):
        create_model("nope")


def test_chronos2_takes_the_learning_rate_under_the_shared_name() -> None:
    """``learning_rate``, as for every model; AutoGluon's name is rejected."""
    config = create_model("chronos2", {"learning_rate": 0.0123}).config
    assert config.learning_rate == 0.0123
    with pytest.raises(ValueError, match="fine_tune_lr"):
        create_model("chronos2", {"fine_tune_lr": 0.0123})


#: Every model YAML in the repo: <root>/configs/models/<model type>/<name>.yaml
MODEL_YAMLS = sorted(
    path.relative_to(REPO_ROOT)
    for path in REPO_ROOT.glob("*/*/configs/models/*/*.yaml")
)


def test_model_yamls_are_found() -> None:
    assert len(MODEL_YAMLS) > 20


@pytest.mark.parametrize("yaml_path", MODEL_YAMLS, ids=str)
def test_every_model_yaml_builds_its_model(yaml_path: Path) -> None:
    """Each setting a YAML makes is valid and reaches the model's config."""
    model_type = yaml_path.parent.name
    written = load_model_config_from_yaml(
        str(REPO_ROOT / yaml_path), model_type, explicit_only=True
    )

    config = create_model(model_type, written).config

    lost = {
        name: (value, _kept(config, name))
        for name, value in written.items()
        if not _holds(_kept(config, name), value)
    }
    assert lost == {}


# --- Loading -----------------------------------------------------------------


@pytest.mark.parametrize("model_type", MODEL_TYPES)
def test_load_model_passes_a_config_only_where_the_model_takes_one(
    model_type: str,
) -> None:
    settings = {"context_length": 144, "forecast_length": 48}

    model = load_model(model_type, "/a/checkpoint", settings)

    assert model.checkpoint == "/a/checkpoint"
    if MODEL_REGISTRY[model_type].load_with_config:
        assert vars(model.config) == vars(create_model(model_type, settings).config)
        assert model.config.forecast_length == 48
    else:
        assert model.config is None


# --- create_model_and_config --------------------------------------------------

ZERO_SHOT_MODELS = [m for m in MODEL_TYPES if MODEL_REGISTRY[m].zero_shot]
TRAINED_MODELS = [m for m in MODEL_TYPES if not MODEL_REGISTRY[m].zero_shot]


@pytest.mark.parametrize("model_type", ZERO_SHOT_MODELS)
def test_a_pretrained_model_is_built_zero_shot(model_type: str) -> None:
    _, config = create_model_and_config(
        model_type, training_mode="fine_tune", context_length=144
    )

    assert _kept(config, "training_mode") == "zero_shot"
    assert config.context_length == 144
    for field, value in (("freeze_backbone", True), ("num_epochs", 0)):
        if field in _schema_fields(model_type):
            assert getattr(config, field) == value, field


@pytest.mark.parametrize("model_type", ZERO_SHOT_MODELS)
@pytest.mark.parametrize("field", ["learning_rate", "use_cpu", "fp16"])
def test_a_zero_shot_model_keeps_its_other_settings(
    model_type: str, field: str
) -> None:
    """Only the zero-shot settings are fixed; nothing else given is dropped."""
    if field not in _schema_fields(model_type):
        pytest.skip(f"{model_type} has no {field}")
    settings = _changed_settings(model_type, field)

    _, config = create_model_and_config(model_type, **settings)

    assert _kept(config, field) == settings[field]


#: Models whose ``batch_size`` is for training only.
OWN_PREDICTION_BATCH_SIZE = [
    m for m in ZERO_SHOT_MODELS if "eval_batch_size" in _schema_fields(m)
]


@pytest.mark.parametrize("model_type", ZERO_SHOT_MODELS)
def test_a_zero_shot_model_predicts_in_large_batches(model_type: str) -> None:
    """Prediction, unlike training, has one default batch size."""
    if "batch_size" not in _schema_fields(model_type):
        pytest.skip(f"{model_type} has no batch size")
    if model_type in OWN_PREDICTION_BATCH_SIZE:
        pytest.skip(f"{model_type} predicts with eval_batch_size")
    assert create_model_and_config(model_type)[1].batch_size == INFERENCE_BATCH_SIZE
    assert create_model_and_config(model_type, batch_size=16)[1].batch_size == 16


def test_chronos2_has_its_own_prediction_batch_size() -> None:
    assert "chronos2" in OWN_PREDICTION_BATCH_SIZE


@pytest.mark.parametrize("model_type", OWN_PREDICTION_BATCH_SIZE)
def test_the_inference_batch_size_is_never_a_training_batch_size(
    model_type: str,
) -> None:
    """Where the two are separate settings, both keep the model's defaults."""
    defaults = build_model_runtime_config(model_type, {})

    _, config = create_model_and_config(model_type)
    for field in ("batch_size", "eval_batch_size"):
        assert getattr(config, field) == defaults.get(field), field

    _, config = create_model_and_config(model_type, eval_batch_size=16)
    assert config.batch_size == defaults.get("batch_size")
    assert config.eval_batch_size == 16


@pytest.mark.parametrize("model_type", TRAINED_MODELS)
def test_a_model_to_be_trained_keeps_its_own_settings(model_type: str) -> None:
    """No inference batch size, and no zero-shot settings."""
    _, config = create_model_and_config(model_type)

    defaults = build_model_runtime_config(model_type, {})
    for field in ("batch_size", "training_mode", "num_epochs"):
        if field in defaults:
            assert _kept(config, field) == defaults[field], field


LOADED_WITH_A_CONFIG = [m for m in MODEL_TYPES if MODEL_REGISTRY[m].load_with_config]


@pytest.mark.parametrize("model_type", LOADED_WITH_A_CONFIG)
def test_a_checkpoint_is_loaded_with_the_given_settings(model_type: str) -> None:
    """With the inference batch size unless one is given."""
    _, config = create_model_and_config(
        model_type, checkpoint="/a/checkpoint", context_length=144
    )
    assert config.context_length == 144
    if "batch_size" not in _schema_fields(model_type):
        return
    assert config.batch_size == INFERENCE_BATCH_SIZE

    _, config = create_model_and_config(
        model_type, checkpoint="/a/checkpoint", batch_size=16
    )
    assert config.batch_size == 16


def test_a_checkpoint_keeps_its_trained_lengths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shorter forecast is allowed; a longer one or another context is not."""
    trained = types.SimpleNamespace(
        forecast_length=96, context_length=512, batch_size=8, covariate_cols=[]
    )
    monkeypatch.setattr(
        StandInForecaster,
        "load",
        classmethod(lambda cls, checkpoint, config=None: cls(trained)),
    )

    _, config = create_model_and_config(
        "chronos2",
        checkpoint="/a/checkpoint",
        forecast_length=72,
        context_length=700,
        batch_size=64,
        covariate_cols=["iob"],
    )

    assert config is trained
    assert (config.forecast_length, config.context_length) == (72, 512)
    assert (config.batch_size, config.covariate_cols) == (64, ["iob"])

    _, config = create_model_and_config(
        "chronos2", checkpoint="/a/checkpoint", forecast_length=120
    )
    assert config.forecast_length == 72

    _, config = create_model_and_config(
        "chronos2", checkpoint="/a/checkpoint", batch_size=None
    )
    assert config.batch_size == 64


# --- Nocturnal HPO -----------------------------------------------------------

#: Nocturnal HPO families whose trial models the factory builds.
SEARCH_SPACE_FAMILIES = sorted(
    path.parent.name
    for path in Path(nocturnal_hpo.__file__).parent.glob("*/search_space.py")
    if path.parent.name in MODEL_REGISTRY
)


def test_search_space_families_are_found() -> None:
    assert SEARCH_SPACE_FAMILIES


def _bounds_class(family: str) -> type:
    module = importlib.import_module(f"experiments.nocturnal.hpo.{family}.search_space")
    return next(
        getattr(module, name) for name in dir(module) if name.endswith("Bounds")
    )


def _trial_model(family: str, bounds: Any, seed: int) -> tuple[dict[str, Any], Any]:
    """A point sampled from *bounds*, and the model a trial builds from it."""
    from experiments.nocturnal.hpo._shared.objective import build_trial_model

    fields = _schema_fields(family)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed))
    point = bounds.suggest(study.ask())
    model_kwargs = {**point, "forecast_length": 96}
    if "covariate_cols" in fields:
        model_kwargs["covariate_cols"] = []
    if "past_covariate_dim" in fields:
        model_kwargs["past_covariate_dim"] = 0
    model = build_trial_model(
        family, model_kwargs, fine_tune=point.get("training_mode") == "fine_tune"
    )
    return point, model


@pytest.mark.parametrize("family", SEARCH_SPACE_FAMILIES)
def test_every_tuned_setting_reaches_the_model(family: str) -> None:
    """A sweep must not tune a value its model then ignores.

    Sampled several times, so that every choice a search space makes is
    drawn. The pretrained families only sample fine-tune points.
    """
    for seed in range(12):
        point, model = _trial_model(family, _bounds_class(family)(), seed)
        ignored = {
            name: (value, getattr(model.config, name, "<not passed>"))
            for name, value in point.items()
            if value is not None and getattr(model.config, name, None) != value
        }
        assert ignored == {}, f"seed {seed}"


@pytest.mark.parametrize("family", SEARCH_SPACE_FAMILIES)
def test_a_smoke_run_builds_a_valid_model(family: str) -> None:
    """A family's smoke settings are valid bounds that give a valid model."""
    study = importlib.import_module(f"experiments.nocturnal.hpo.{family}.study")
    smoke = study.DEFAULT_CONFIG["smoke"]["search_space"]

    _trial_model(family, _bounds_class(family)(**smoke), seed=0)
