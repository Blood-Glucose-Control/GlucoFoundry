"""Nocturnal HPO selection: validation split, fixed input sets, export (#179)."""

from __future__ import annotations

import copy
import importlib
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import optuna
import pandas as pd
import pytest
import yaml

from experiments.nocturnal.hpo import export_best
from experiments.nocturnal.hpo._shared import objective as objective_mod
from experiments.nocturnal.hpo._shared.covariates import covariates_for_input_set
from experiments.nocturnal.hpo._shared.data import (
    NocturnalData,
    ValidationSplitConfig,
    _limit_patients,
    split_validation,
)
from experiments.nocturnal.hpo._shared.objective import (
    NocturnalObjective,
    should_fit,
)
from experiments.nocturnal.hpo._shared.study_base import (
    SELECTION_CONFIG_ATTR,
    default_output_root,
)
from src.config.schemas.model_configs import build_model_runtime_config
from src.workflows.forecasting.modeling import (
    create_model,
    load_model_config_from_yaml,
)
from tests.stand_in_models import use_stand_in_forecasters

FAMILIES = (
    "chronos2",
    "deepar",
    "gbm",
    "moirai",
    "moirai2",
    "naive_baseline",
    "patchtst",
    "statistical",
    "tft",
    "tide",
    "timegrad",
    "timesfm",
    "tsmixer",
)


def _train_frame(lengths: Dict[str, int]) -> pd.DataFrame:
    frames = []
    for patient, n in lengths.items():
        frames.append(
            pd.DataFrame(
                {
                    "patient_id": patient,
                    "datetime": pd.date_range("2024-01-01", periods=n, freq="5min"),
                    "bg_mM": np.linspace(5.0, 8.0, n),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _keys(frame: pd.DataFrame) -> set:
    return set(zip(frame["patient_id"], frame["datetime"]))


CFG = ValidationSplitConfig(
    patient_percentage=0.2, temporal_percentage=0.1, min_tail_rows=50, min_fit_rows=50
)


class TestValidationSplit:
    def test_partitions_rows_without_overlap(self):
        df = _train_frame({f"p{i}": 1000 for i in range(10)})
        fit, val, summary = split_validation(df, CFG)

        assert _keys(fit).isdisjoint(_keys(val))
        assert _keys(fit) | _keys(val) == _keys(df)
        assert len(summary.validation_patients) == 2
        assert len(summary.tail_patients) == 8
        assert summary.fit_rows + summary.validation_rows == len(df)
        # Whole validation patients never appear in the fit rows.
        assert not set(summary.validation_patients) & set(fit["patient_id"])

    def test_tail_is_the_latest_rows(self):
        df = _train_frame({f"p{i}": 1000 for i in range(10)})
        fit, val, summary = split_validation(df, CFG)
        for patient in summary.tail_patients:
            fit_times = fit.loc[fit["patient_id"] == patient, "datetime"]
            val_times = val.loc[val["patient_id"] == patient, "datetime"]
            assert len(val_times) == 100
            assert fit_times.max() < val_times.min()

    def test_short_series_are_fit_only_and_tails_grow_to_minimum(self):
        df = _train_frame({"a": 1000, "b": 300, "c": 80})
        cfg = ValidationSplitConfig(
            patient_percentage=0.0,
            temporal_percentage=0.1,
            min_tail_rows=50,
            min_fit_rows=50,
        )
        _fit, val, summary = split_validation(df, cfg)
        # b: 10% is 30 rows, grown to 50; c: 80 - 50 < 50 fit rows -> fit only.
        assert summary.tail_patients == ["a", "b"]
        assert summary.fit_only_patients == ["c"]
        assert (val["patient_id"] == "b").sum() == 50

    def test_selection_is_seeded_and_ignores_row_order(self):
        df = _train_frame({f"p{i}": 400 for i in range(10)})
        shuffled = df.sample(frac=1.0, random_state=3)
        _, _, first = split_validation(df, CFG)
        _, _, second = split_validation(shuffled, CFG)
        assert first.validation_patients == second.validation_patients
        _, _, other_seed = split_validation(
            df,
            ValidationSplitConfig(
                patient_percentage=0.2,
                temporal_percentage=0.1,
                min_tail_rows=50,
                min_fit_rows=50,
                seed=7,
            ),
        )
        assert other_seed.validation_patients != first.validation_patients

    def test_keeps_one_fit_patient(self):
        df = _train_frame({"a": 400, "b": 400})
        cfg = ValidationSplitConfig(patient_percentage=0.9, temporal_percentage=0.0)
        fit, val, summary = split_validation(df, cfg)
        assert len(summary.validation_patients) == 1
        assert fit["patient_id"].nunique() == 1
        assert val["patient_id"].nunique() == 1

    def test_single_patient_gets_only_a_tail(self):
        df = _train_frame({"a": 1000})
        _fit, _val, summary = split_validation(df, CFG)
        assert summary.validation_patients == []
        assert summary.tail_patients == ["a"]

    def test_missing_patient_id_rejected(self):
        df = _train_frame({"a": 100})
        df.loc[0, "patient_id"] = None
        with pytest.raises(ValueError, match="missing"):
            split_validation(df, CFG)

    def test_config_rejects_bad_values(self):
        with pytest.raises(ValueError, match="patient_percentage"):
            ValidationSplitConfig(patient_percentage=1.0)
        with pytest.raises(ValueError, match="Unknown"):
            ValidationSplitConfig.from_config({"seeed": 1})
        assert ValidationSplitConfig.from_config(None) == ValidationSplitConfig()

    def test_limit_patients_spans_datasets(self):
        frames = {
            "d1": _train_frame({"a": 10}),
            "d2": _train_frame({"b": 10, "c": 10}),
            "d3": _train_frame({"d": 10}),
        }
        limited = _limit_patients(frames, 2)
        assert list(limited) == ["d1", "d2"]
        assert list(limited["d2"]["patient_id"].unique()) == ["b"]


def test_build_data_loads_training_rows_only(monkeypatch):
    from experiments.nocturnal.hpo._shared import data as data_mod

    class _Registry:
        def __init__(self, holdout_config_dir):
            self.holdout_config_dir = holdout_config_dir

        def load_training_data_only(self, dataset):
            return _train_frame({f"{dataset}_{i}": 2000 for i in range(4)})

        def load_dataset_with_split(self, dataset):
            raise AssertionError("sweeps must not build the holdout frame")

    monkeypatch.setattr(data_mod, "DatasetRegistry", _Registry)
    data = data_mod.build_data({"data": {"datasets": ["a", "b"]}})
    assert data.datasets == ["a", "b"]
    assert not data.validation.empty and not data.train.empty


class TestInputSets:
    def test_columns(self):
        assert covariates_for_input_set("glucose", "deepar") == []
        assert covariates_for_input_set("iob", "tft") == ["iob"]
        assert covariates_for_input_set("iob_cob", "chronos2") == ["iob", "cob"]

    def test_rejects_models_that_drop_covariates(self):
        with pytest.raises(ValueError, match="glucose-only"):
            covariates_for_input_set("iob", "deepar")

    def test_rejects_unknown_set(self):
        with pytest.raises(ValueError, match="Unknown input_set"):
            covariates_for_input_set("insulin", "tft")

    @pytest.mark.parametrize("family", FAMILIES)
    def test_search_spaces_do_not_tune_covariates(self, family):
        module = importlib.import_module(
            f"experiments.nocturnal.hpo.{family}.search_space"
        )
        bounds_cls = next(
            getattr(module, name) for name in dir(module) if name.endswith("Bounds")
        )
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
        point = bounds_cls().suggest(study.ask())
        assert "covariate_cols" not in point

    @pytest.mark.parametrize("family", FAMILIES)
    def test_search_spaces_use_the_model_config_names(self, family):
        """Every tuned setting is one the model's config schema knows (#244)."""
        from src.config.schemas.model_configs import MODEL_REGISTRY

        module = importlib.import_module(
            f"experiments.nocturnal.hpo.{family}.search_space"
        )
        bounds_cls = next(
            getattr(module, name) for name in dir(module) if name.endswith("Bounds")
        )
        schema = MODEL_REGISTRY[family].schema_type
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
        point = bounds_cls().suggest(study.ask())
        assert set(point) - set(schema.model_fields) == set()


def test_should_fit():
    zero_shot = SimpleNamespace(supports_zero_shot=True)
    trained = SimpleNamespace(supports_zero_shot=False)
    assert should_fit(trained, {})
    assert not should_fit(zero_shot, {})
    assert not should_fit(zero_shot, {"training_mode": "zero_shot"})
    assert should_fit(zero_shot, {"training_mode": "fine_tune"})


class _Bounds:
    def __init__(self, point: Dict[str, Any]):
        self.point = point

    def suggest(self, trial):
        return dict(self.point)


class _FakeModel:
    def __init__(self, supports_zero_shot: bool):
        self.supports_zero_shot = supports_zero_shot
        self.fit_frames: List[pd.DataFrame] = []

    def fit(self, train_data, output_dir):
        self.fit_frames.append(train_data)


@pytest.fixture
def fake_pipeline(monkeypatch):
    calls: Dict[str, Any] = {"models": [], "eval": []}

    def create(model_type, **kwargs):
        model = _FakeModel(supports_zero_shot=calls.get("zero_shot", False))
        calls["models"].append((model_type, kwargs, model))
        return model, None

    def evaluate(**kwargs):
        calls["eval"].append(kwargs)
        return {"overall_wql": 0.5, "overall_rmse": 1.0, "per_episode": []}

    def build(model_type, model_kwargs, *, fine_tune):
        calls.setdefault("fine_tune", []).append(fine_tune)
        return create(model_type, **model_kwargs)[0]

    monkeypatch.setattr(objective_mod, "build_trial_model", build)
    monkeypatch.setattr(objective_mod, "evaluate_nocturnal_forecasting", evaluate)
    return calls


def _data() -> NocturnalData:
    return NocturnalData(
        train=_train_frame({"fit": 10}),
        validation=_train_frame({"val": 10}),
        datasets=["d"],
    )


class TestObjective:
    def _objective(self, tmp_path, point, **kwargs):
        return NocturnalObjective(
            _data(),
            _Bounds(point),
            tmp_path,
            forecast_length=12,
            **kwargs,
        )

    def test_scores_validation_with_fixed_input_set(self, tmp_path, fake_pipeline):
        objective = self._objective(
            tmp_path,
            {"context_length": 64, "learning_rate": 0.01},
            model_type="tft",
            input_set="iob",
        )
        data = objective.data
        study = optuna.create_study()
        study.optimize(objective, n_trials=1)

        evaluated = fake_pipeline["eval"][0]
        assert evaluated["holdout_data"] is data.validation
        assert evaluated["covariate_cols"] == ["iob"]
        _model_type, kwargs, model = fake_pipeline["models"][0]
        assert kwargs["covariate_cols"] == ["iob"]
        assert model.fit_frames == [data.train]

        attrs = study.trials[0].user_attrs
        assert attrs["input_set"] == "iob"
        assert attrs["covariate_cols"] == ["iob"]
        assert attrs["fitted"] is True
        assert attrs["model_kwargs"]["learning_rate"] == 0.01
        assert attrs["model_kwargs"]["forecast_length"] == 12
        assert attrs["fit_seconds"] >= 0 and attrs["eval_seconds"] >= 0
        assert attrs["flop_probe_episodes"] == 8
        assert study.trials[0].value == 0.5

    def test_zero_shot_fine_tune_is_fitted(self, tmp_path, fake_pipeline):
        fake_pipeline["zero_shot"] = True
        study = optuna.create_study()
        study.optimize(
            self._objective(
                tmp_path,
                {"context_length": 64, "training_mode": "fine_tune"},
                model_type="chronos2",
            ),
            n_trials=1,
        )
        assert fake_pipeline["models"][0][2].fit_frames
        assert fake_pipeline["models"][0][1]["covariate_cols"] == []
        study.optimize(
            self._objective(tmp_path, {"context_length": 64}, model_type="chronos2"),
            n_trials=1,
        )
        assert not fake_pipeline["models"][1][2].fit_frames
        assert fake_pipeline["fine_tune"] == [True, False]

    def test_rejects_covariates_in_point(self, tmp_path, fake_pipeline):
        objective = self._objective(
            tmp_path,
            {"context_length": 64, "covariate_cols": ["iob"]},
            model_type="tft",
        )
        with pytest.raises(ValueError, match="input_set"):
            objective(optuna.create_study().ask())

    def test_rejects_covariates_for_glucose_only_model(self, tmp_path):
        with pytest.raises(ValueError, match="glucose-only"):
            self._objective(
                tmp_path, {"context_length": 64}, model_type="deepar", input_set="iob"
            )


@pytest.mark.parametrize(
    ("model_type", "input_set", "dim"),
    [("moirai", "iob", 1), ("moirai2", "iob_cob", 2), ("moirai", "glucose", 0)],
)
def test_moirai_covariate_dim_matches_input_set(
    tmp_path, fake_pipeline, model_type, input_set, dim
):
    from src.config.schemas.model_configs import build_model_runtime_config

    objective = NocturnalObjective(
        _data(),
        _Bounds({"context_length": 64}),
        tmp_path,
        model_type=model_type,
        forecast_length=12,
        input_set=input_set,
    )
    optuna.create_study().optimize(objective, n_trials=1)
    kwargs = fake_pipeline["models"][0][1]
    assert kwargs["past_covariate_dim"] == dim == len(kwargs["covariate_cols"])
    # The runtime schema accepts what the trial would build.
    build_model_runtime_config(model_type, {"model_type": model_type, **kwargs})


def test_covariate_dim_only_for_configs_that_declare_it(tmp_path, fake_pipeline):
    objective = NocturnalObjective(
        _data(),
        _Bounds({"context_length": 64}),
        tmp_path,
        model_type="tft",
        forecast_length=12,
        input_set="iob",
    )
    optuna.create_study().optimize(objective, n_trials=1)
    assert "past_covariate_dim" not in fake_pipeline["models"][0][1]


def test_config_accepts_covariates():
    from experiments.nocturnal.hpo._shared.objective import config_accepts_covariates

    assert config_accepts_covariates("chronos2")
    assert config_accepts_covariates("tft")
    assert not config_accepts_covariates("timesfm")


def test_glucose_timesfm_gets_no_covariate_key(tmp_path, fake_pipeline):
    objective = NocturnalObjective(
        _data(),
        _Bounds({"context_length": 64, "training_mode": "fine_tune"}),
        tmp_path,
        model_type="timesfm",
        forecast_length=12,
    )
    optuna.create_study().optimize(objective, n_trials=1)
    assert "covariate_cols" not in fake_pipeline["models"][0][1]


class TestBuildTrialModel:
    @pytest.fixture(autouse=True)
    def routes(self, monkeypatch):
        monkeypatch.setattr(
            objective_mod,
            "create_model",
            lambda model_type, settings: ("as-given", model_type, settings),
        )
        monkeypatch.setattr(
            objective_mod,
            "create_model_and_config",
            lambda model_type, **settings: (("default", model_type, settings), None),
        )

    @pytest.mark.parametrize("model_type", ["chronos2", "tft"])
    def test_a_fine_tune_point_is_built_from_its_settings_as_given(self, model_type):
        kwargs = {"context_length": 256, "training_mode": "fine_tune"}
        model = objective_mod.build_trial_model(model_type, kwargs, fine_tune=True)
        assert model == ("as-given", model_type, kwargs)

    @pytest.mark.parametrize("model_type", ["chronos2", "moirai2", "tft"])
    def test_other_points_use_create_model_and_config(self, model_type):
        model = objective_mod.build_trial_model(
            model_type, {"context_length": 64}, fine_tune=False
        )
        assert model == ("default", model_type, {"context_length": 64})


def test_moirai2_fine_tune_point_keeps_its_settings(monkeypatch):
    use_stand_in_forecasters(monkeypatch)
    point = {
        "training_mode": "fine_tune",
        "context_length": 256,
        "forecast_length": 96,
        "num_epochs": 5,
        "learning_rate": 3e-4,
        "lora_r": 8,
    }
    config = objective_mod.build_trial_model("moirai2", point, fine_tune=True).config
    assert (config.training_mode, config.num_epochs) == ("fine_tune", 5)
    assert config.learning_rate == 3e-4
    assert config.lora_r == 8


def _family(name: str):
    return importlib.import_module(f"experiments.nocturnal.hpo.{name}.study").SPEC


def _family_config(name: str, **changes) -> dict:
    config = copy.deepcopy(_family(name).default_config)
    for key, value in changes.items():
        if isinstance(value, dict):
            config[key] = {**config[key], **value}
        else:
            config[key] = value
    return config


class TestStudyCompatibility:
    @pytest.fixture
    def study(self, tmp_path) -> optuna.Study:
        """A TFT study in journal storage, as a first worker records it."""
        from src.workflows.hpo.engine import create_study

        config = _family_config("tft", storage=str(tmp_path / "study.journal"))
        return create_study(_family("tft"), config)

    def test_refuses_trials_without_a_recorded_config(self):
        study = optuna.create_study(study_name="unknown")
        study.add_trial(optuna.trial.create_trial(value=1.0))
        with pytest.raises(ValueError, match="no recorded selection_config"):
            _family("tft").apply_dashboard_metadata(study, _family_config("tft"))
        assert study.user_attrs == {}

    @pytest.mark.parametrize(
        "same",
        [
            {},
            # Spelled-out defaults equal the ones left out, lists equal tuples.
            {"data": {"validation": {"seed": 1042}}},
            {"data": {"imputation_threshold_mins": 45, "early_stopping_seed": 42}},
            {"search_space": {"lr_max": 1e-2, "hidden_dim_choices": [16, 32, 64]}},
        ],
    )
    def test_same_settings_join(self, study, same):
        study.add_trial(optuna.trial.create_trial(value=1.0))
        _family("tft").apply_dashboard_metadata(study, _family_config("tft", **same))

    @pytest.mark.parametrize(
        ("change", "named"),
        [
            ({"input_set": "iob"}, "input_set: 'glucose', this worker: 'iob'"),
            ({"data": {"validation": {"seed": 7}}}, "data.validation.seed: 1042"),
            (
                {"data": {"validation": {"patient_percentage": 0.2}}},
                "data.validation.patient_percentage",
            ),
            ({"data": {"datasets": ["aleppo_2017"]}}, "data.datasets"),
            (
                {"data": {"holdout_config_dir": "configs/data/holdout"}},
                "data.holdout_config_dir",
            ),
            ({"data": {"forecast_length": 72}}, "data.forecast_length: 96"),
            ({"data": {"patient_limit": 2}}, "data.patient_limit: None"),
            (
                {"data": {"imputation_threshold_mins": 30}},
                "data.imputation_threshold_mins: 45, this worker: 30",
            ),
            (
                {"data": {"early_stopping_participants": 0}},
                "data.early_stopping_participants: 0.1",
            ),
            (
                {"data": {"early_stopping_seed": 7}},
                "data.early_stopping_seed: 42, this worker: 7",
            ),
            ({"primary_metric": "rmse"}, "objectives"),
            ({"direction": "maximize"}, "objectives"),
            ({"objectives": [{"metric": "wql"}, {"metric": "rmse"}]}, "objectives"),
            (
                {"search_space": {"lr_max": 0.1}},
                "search_space.lr_max: 0.01, this worker: 0.1",
            ),
            (
                {"search_space": {"hidden_dim_choices": [16, 32]}},
                "search_space.hidden_dim_choices",
            ),
        ],
    )
    def test_refuses_other_settings(self, study, change, named):
        recorded = study.user_attrs
        with pytest.raises(ValueError, match=re.escape(named)):
            _family("tft").apply_dashboard_metadata(
                study, _family_config("tft", **change)
            )
        assert study.user_attrs == recorded

    def test_refuses_a_study_from_another_search_space_revision(
        self, study, monkeypatch
    ):
        """Trials recorded under another revision are not resumed."""
        from experiments.nocturnal.hpo._shared import study_base

        revision = study_base.SEARCH_SPACE_REVISIONS["tft"]
        recorded = study.user_attrs
        assert recorded[SELECTION_CONFIG_ATTR]["search_space_revision"] == revision
        monkeypatch.setitem(study_base.SEARCH_SPACE_REVISIONS, "tft", revision + 1)
        with pytest.raises(ValueError, match="search_space_revision"):
            _family("tft").apply_dashboard_metadata(study, _family_config("tft"))
        assert study.user_attrs == recorded

    def test_refuses_a_study_recorded_without_a_revision(self, tmp_path, monkeypatch):
        """A study whose selection config has no revision is not resumed either."""
        from experiments.nocturnal.hpo._shared import study_base
        from src.workflows.hpo.engine import create_study

        config = _family_config("tft", storage=str(tmp_path / "study.journal"))
        with monkeypatch.context() as before:
            before.delitem(study_base.SEARCH_SPACE_REVISIONS, "tft")
            create_study(_family("tft"), config)
        with pytest.raises(ValueError, match="search_space_revision"):
            create_study(_family("tft"), config)

    def test_refuses_other_model_family(self, study):
        recorded = study.user_attrs
        with pytest.raises(ValueError, match="model_type: 'tft'"):
            _family("tide").apply_dashboard_metadata(study, _family_config("tide"))
        assert study.user_attrs == recorded

    @pytest.mark.parametrize("name", FAMILIES)
    def test_every_family_rejoins_its_own_study(self, name, tmp_path):
        from src.workflows.hpo.engine import create_study

        config = _family_config(name, storage=str(tmp_path / "study.journal"))
        create_study(_family(name), config)
        study = create_study(_family(name), config)
        assert study.user_attrs[SELECTION_CONFIG_ATTR]["search_space"]

    def test_refused_worker_does_not_relabel_the_study(self, tmp_path):
        from src.workflows.hpo.engine import _build_storage, create_study

        spec = importlib.import_module("experiments.nocturnal.hpo.tft.study").SPEC
        config = json.loads(json.dumps(spec.default_config))
        config["storage"] = str(tmp_path / "study.journal")
        assert create_study(spec, config).metric_names == ["wql"]
        with pytest.raises(ValueError, match="objectives"):
            create_study(spec, {**config, "primary_metric": "rmse"})
        study = optuna.load_study(
            study_name=config["study_name"],
            storage=_build_storage(config),
        )
        assert study.metric_names == ["wql"]

    def test_unusable_input_set_does_not_bind_the_study(self, tmp_path):
        from src.workflows.hpo.engine import create_study

        spec = importlib.import_module("experiments.nocturnal.hpo.deepar.study").SPEC
        config = json.loads(json.dumps(spec.default_config))
        config["storage"] = str(tmp_path / "study.journal")
        with pytest.raises(ValueError, match="glucose-only"):
            create_study(spec, {**config, "input_set": "iob"})
        # The same study name still works once the setting is corrected.
        study = create_study(spec, {**config, "input_set": "glucose"})
        assert study.user_attrs["input_set"] == "glucose"


class TestTrainingDataSettings:
    """What ``fit()`` does with the table is the study's choice (#338, #339)."""

    DEFAULTS = {
        "imputation_threshold_mins": 45,
        "early_stopping_participants": 0.1,
        "early_stopping_seed": 42,
    }

    def _model_kwargs(self, family, tmp_path, fake_pipeline, **changes) -> dict:
        """The settings that the first trial of *family*'s study builds a model from."""
        config = _family_config(family, output_root=str(tmp_path), **changes)
        objective = _family(family).build_objective(
            config, _data(), _Bounds({"context_length": 64}), "", ["wql"], False
        )
        optuna.create_study().optimize(objective, n_trials=1)
        return fake_pipeline["models"][-1][1]

    @pytest.mark.parametrize("family", FAMILIES)
    @pytest.mark.parametrize(
        "given",
        [
            {},
            {"imputation_threshold_mins": 30},
            {"early_stopping_participants": 0.2, "early_stopping_seed": 7},
        ],
    )
    def test_every_model_gets_the_studys(self, family, given, tmp_path, fake_pipeline):
        model_kwargs = self._model_kwargs(family, tmp_path, fake_pipeline, data=given)

        assert model_kwargs.items() >= {**self.DEFAULTS, **given}.items()
        # The model takes them.
        build_model_runtime_config(family, model_kwargs)

    @pytest.mark.parametrize(("given", "limit"), [(None, 45), (30, 30)])
    def test_validation_nights_have_the_same_limit(
        self, given, limit, tmp_path, fake_pipeline
    ):
        data = {"imputation_threshold_mins": given} if given else {}
        self._model_kwargs("tft", tmp_path, fake_pipeline, data=data)

        (scored,) = fake_pipeline["eval"]
        assert scored["episode_imputation_threshold_mins"] == limit

    def test_a_study_scored_on_other_nights_is_not_resumed(self):
        """Sweeps used to fill up to 55 minutes in their validation nights."""
        study = optuna.create_study()
        _family("tft").apply_dashboard_metadata(study, _family_config("tft"))
        recorded = study.user_attrs["selection_config"]
        del recorded["data"]["validation"]["episode_imputation_threshold_mins"]
        study.set_user_attr("selection_config", recorded)

        with pytest.raises(ValueError, match="episode_imputation_threshold_mins"):
            _family("tft").apply_dashboard_metadata(study, _family_config("tft"))

    @pytest.mark.parametrize("name", DEFAULTS)
    def test_a_trial_cannot_choose_its_own(self, name, tmp_path, fake_pipeline):
        point = {"context_length": 64, name: self.DEFAULTS[name]}
        objective = NocturnalObjective(
            _data(), _Bounds(point), tmp_path, model_type="tft", forecast_length=12
        )
        with pytest.raises(ValueError, match=f"{name}.*under data"):
            objective(optuna.create_study().ask())

    @pytest.mark.parametrize("name", DEFAULTS)
    def test_a_search_space_cannot_set_them(self, name):
        config = _family_config("tft", search_space={name: self.DEFAULTS[name]})
        with pytest.raises(ValueError, match=f"{name}.*under data"):
            _family("tft").build_bounds(config)

    @pytest.mark.parametrize(
        "given",
        [{"imputation_threshold_mins": -5}, {"early_stopping_participants": 1.0}],
    )
    def test_a_bad_value_does_not_bind_the_study(self, given, tmp_path):
        from src.workflows.hpo.engine import create_study

        storage = str(tmp_path / "study.journal")
        with pytest.raises(ValueError, match=next(iter(given))):
            create_study(
                _family("tft"), _family_config("tft", storage=storage, data=given)
            )
        create_study(_family("tft"), _family_config("tft", storage=storage))


class TestOutputRoot:
    def test_follows_the_final_study_name(self):
        spec = importlib.import_module("experiments.nocturnal.hpo.tft.study").SPEC
        roots = {}
        for name in ("tft_glucose", "tft_iob"):
            config = json.loads(json.dumps(spec.default_config))
            config["study_name"] = name  # what run_main does for --study-name
            objective = spec.build_objective(
                config, _data(), _Bounds({}), "", ["wql"], False
            )
            roots[name] = objective.output_root
        assert roots["tft_glucose"] != roots["tft_iob"]
        assert roots["tft_iob"] == Path(default_output_root("tft_iob"))
        assert roots["tft_iob"].name == "nocturnal_tft_iob_models"

    def test_explicit_output_root_is_kept(self, tmp_path):
        spec = importlib.import_module("experiments.nocturnal.hpo.tft.study").SPEC
        config = json.loads(json.dumps(spec.default_config))
        config["output_root"] = str(tmp_path)
        objective = spec.build_objective(
            config, _data(), _Bounds({}), "", ["wql"], False
        )
        assert objective.output_root == tmp_path


def _exportable_study() -> optuna.Study:
    study = optuna.create_study(study_name="tft_iob")
    study.set_metric_names(["wql"])
    _family("tft").apply_dashboard_metadata(
        study, _family_config("tft", input_set="iob")
    )
    for value, lr in ((0.4, 0.001), (0.3, 0.002)):
        study.add_trial(
            optuna.trial.create_trial(
                value=value,
                user_attrs={
                    "model_kwargs": {
                        "context_length": 256,
                        "forecast_length": 96,
                        "learning_rate": lr,
                        "hidden_dim": 32,
                        "covariate_cols": ["iob"],
                    },
                    "input_set": "iob",
                    "covariate_cols": ["iob"],
                    "fitted": True,
                },
            )
        )
    return study


class TestExport:
    def test_best_trial_export(self, tmp_path: Path, monkeypatch):
        use_stand_in_forecasters(monkeypatch)
        study = _exportable_study()
        trial = export_best.select_trial(study)
        assert trial.number == 1
        export = export_best.build_export(study, trial)
        assert export["model_config"] == {
            "context_length": 256,
            "forecast_length": 96,
            "learning_rate": 0.002,
            "hidden_dim": 32,
            "covariate_cols": ["iob"],
        }

        output = tmp_path / "tft" / "best.yaml"
        sidecar = export_best.write_export(export, output)
        text = output.read_text()
        assert text.startswith("# Selected by nocturnal HPO study 'tft_iob', trial 1.")
        assert "final\n# holdout was not used" in text
        assert "--checkpoint <trained model>" in text  # fitted trial
        assert yaml.safe_load(text) == export["model_config"]
        # Retraining reads the window from the YAML, not the schema's defaults.
        retrain = create_model(
            "tft", load_model_config_from_yaml(str(output), model_type="tft")
        ).config
        assert (retrain.context_length, retrain.forecast_length) == (256, 96)

        provenance = json.loads(sidecar.read_text())
        assert provenance["validation_values"] == [0.3]
        assert provenance["budget"]["n_trials_counted"] == 2
        assert provenance["selection_config"]["search_space"]["lr_max"] == 1e-2
        assert provenance["evaluation_flags"] == [
            "--model",
            "tft",
            "--context-length",
            "256",
            "--forecast-length",
            "96",
            "--episode-imputation-threshold-mins",
            "45",
            "--covariate-cols",
            "iob",
            "--strict-covariates",
        ]

    def test_schema_failure_writes_nothing(self, tmp_path: Path):
        export = export_best.build_export(*_study_and_best())
        export["model_config"]["not_a_tft_field"] = 1
        output = tmp_path / "bad.yaml"
        with pytest.raises(ValueError, match="TFTModelConfigSchema"):
            export_best.write_export(export, output)
        assert not output.exists()
        assert list(tmp_path.iterdir()) == []

    def test_refuses_study_without_a_recorded_config(self):
        study = optuna.create_study(study_name="unknown")
        study.add_trial(optuna.trial.create_trial(value=1.0))
        with pytest.raises(ValueError, match="no recorded selection_config"):
            export_best.build_export(study, study.best_trial)

    def test_explicit_trial_must_be_complete(self):
        study = _exportable_study()
        study.add_trial(optuna.trial.create_trial(state=optuna.trial.TrialState.FAIL))
        assert export_best.select_trial(study, 0).number == 0
        with pytest.raises(ValueError, match="FAIL"):
            export_best.select_trial(study, 2)
        with pytest.raises(ValueError, match="no trial 9"):
            export_best.select_trial(study, 9)


def _study_and_best():
    study = _exportable_study()
    return study, study.best_trial


def test_sparse_covariates_warn(caplog):
    from experiments.nocturnal.hpo._shared.objective import warn_on_sparse_covariates

    frame = _train_frame({"a": 5, "b": 5})
    frame["iob"] = 1.0
    frame["cob"] = np.where(frame["patient_id"] == "a", 2.0, np.nan)
    with caplog.at_level("WARNING"):
        fractions = warn_on_sparse_covariates(frame, ["iob", "cob", "absent"])
    assert fractions == {"iob": 1.0, "cob": 0.5, "absent": 0.0}
    assert "'cob' has data for only 50%" in caplog.text
    assert "'iob'" not in caplog.text
