"""Manifest compute block and parameter counting (#175)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from src.models.parameters import (
    ParameterCount,
    count_modules,
    count_parameters,
)
from src.workflows.runtime.compute import (
    COMPUTE_FIELDS,
    build_compute_block,
    collect_hardware,
    compute_summary,
)

HARDWARE = {"gpu_available": False, "gpu_count": 0, "gpu_names": []}


class TestComputeBlock:
    def test_fields_and_defaults(self):
        block = build_compute_block(hardware=HARDWARE)
        assert set(block) == set(COMPUTE_FIELDS)
        assert block["n_parameters"] is None
        assert block["parameter_count_reason"] == "not recorded"
        assert block["timings"] == {}
        assert block["compute_proxy"] is None and block["hpo_budget_ref"] is None

    def test_parameter_count_and_timings(self):
        block = build_compute_block(
            parameters=ParameterCount(10, 4, "torch:model"),
            timings={"fit_seconds": 1.5, "load_seconds": None},
            hpo_budget_ref={"study_name": "tft_iob", "storage": "x.journal"},
            hardware=HARDWARE,
        )
        assert block["n_parameters"] == 10
        assert block["n_trainable_parameters"] == 4
        assert block["parameter_count_method"] == "torch:model"
        assert block["parameter_count_reason"] is None
        assert block["timings"] == {"fit_seconds": 1.5}
        assert block["hpo_budget_ref"]["study_name"] == "tft_iob"

    @pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
    def test_rejects_bad_timings(self, value):
        with pytest.raises(ValueError, match="timing"):
            build_compute_block(timings={"fit_seconds": value}, hardware=HARDWARE)

    def test_rejects_incomplete_proxy(self):
        with pytest.raises(ValueError, match="compute_proxy"):
            build_compute_block(compute_proxy={"kind": "flops"}, hardware=HARDWARE)

    def test_collect_hardware(self, monkeypatch):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        info = collect_hardware()
        assert info["cuda_visible_devices"] == "1"
        assert isinstance(info["gpu_names"], list)

    def test_summary_tolerates_missing_or_malformed_blocks(self):
        assert compute_summary(None)["n_parameters"] is None
        assert compute_summary({"timings": [], "hardware": "x"})["gpu_name"] is None


class _Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Linear(3, 2)  # 8 parameters
        self.b = torch.nn.Linear(2, 1)  # 3 parameters
        self.b.weight.requires_grad_(False)  # 2 frozen


class TestCountParameters:
    def test_count_modules_dedupes_shared_tensors(self):
        tiny = _Tiny()
        count = count_modules([tiny, tiny.a], "m")
        assert (count.total, count.trainable) == (11, 9)

    def test_torch_model_attribute(self):
        count = count_parameters(SimpleNamespace(model=_Tiny()))
        assert (count.total, count.trainable, count.method) == (11, 9, "torch:model")

    def test_darts_inner_module(self):
        darts_model = SimpleNamespace(model=_Tiny())
        count = count_parameters(SimpleNamespace(model=darts_model))
        assert count.method == "darts:model.model" and count.total == 11

    def test_chronos2_zero_shot_pipeline(self):
        model = SimpleNamespace(model=None, _zs_pipeline=SimpleNamespace(model=_Tiny()))
        count = count_parameters(model)
        assert count.method == "chronos2:zero_shot_pipeline.model"

    def test_gluonts_predictor(self):
        model = SimpleNamespace(predictor=SimpleNamespace(prediction_net=_Tiny()))
        assert count_parameters(model).method == "gluonts:prediction_net"

    def test_hook_wins_and_failures_become_reasons(self):
        hooked = SimpleNamespace(
            model=_Tiny(), parameter_count=lambda: ParameterCount(0, 0, "hook")
        )
        assert count_parameters(hooked).method == "hook"

        def broken():
            raise RuntimeError("boom")

        count = count_parameters(SimpleNamespace(parameter_count=broken))
        assert count.total is None and "boom" in (count.reason or "")

    def test_unreachable(self):
        count = count_parameters(SimpleNamespace(model=object()))
        assert count.total is None
        assert "not a torch module" in (count.reason or "")
        assert count_parameters(SimpleNamespace()).reason


class _FakeTrainer:
    def __init__(self, model):
        self._model = model

    def load_model(self, name):
        return SimpleNamespace(most_recent_model=self._model)


def _ag_model(inner):
    learner = SimpleNamespace(load_trainer=lambda: _FakeTrainer(inner))
    return SimpleNamespace(predictor=SimpleNamespace(model_best="M", _learner=learner))


def _named(kind, **attrs):
    return type(kind, (), attrs)()


class TestAutoGluon:
    def test_gluonts_network(self):
        inner = _named(
            "TemporalFusionTransformerModel",
            gts_predictor=SimpleNamespace(prediction_net=_Tiny()),
        )
        count = count_parameters(_ag_model(inner))
        assert count.total == 11
        assert count.method == "autogluon:M:prediction_net"

    def test_parameter_free_and_tabular(self):
        assert count_parameters(_ag_model(_named("NaiveModel"))).total == 0
        tabular = count_parameters(_ag_model(_named("DirectTabularModel")))
        assert tabular.total is None and "tree ensemble" in (tabular.reason or "")
        local = count_parameters(_ag_model(_named("AutoARIMAModel")))
        assert local.total is None and "local/per-series" in (local.reason or "")

    def test_chronos2_loads_pipeline(self):
        class Chronos2Model:
            _model_pipeline = None

            def load_model_pipeline(self):
                self._model_pipeline = SimpleNamespace(model=_Tiny())

        count = count_parameters(_ag_model(Chronos2Model()))
        assert count.total == 11 and count.method.endswith("pipeline.model")


def test_baselines_parameter_count():
    from src.models.baselines.config import BaselinesConfig
    from src.models.baselines.model import BaselinesForecaster

    stateless = BaselinesForecaster(
        BaselinesConfig(model_name="naive_last", context_length=8, forecast_length=4)
    )
    assert count_parameters(stateless).total == 0
    linear = BaselinesForecaster(
        BaselinesConfig(model_name="linear", context_length=8, forecast_length=4)
    )
    assert count_parameters(linear).total is None
    linear._ridge = SimpleNamespace(coef_=[[0.0] * 8] * 4, intercept_=[0.0] * 4)
    assert count_parameters(linear).total == 36
