"""TTM predicts on the CPU when ``use_cpu`` is set, also on a machine with a GPU."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch


def _panel(n_rows: int) -> pd.DataFrame:
    """Two made-up patients with a wave of glucose in five-minute steps."""
    steps = np.arange(n_rows)
    return pd.concat(
        pd.DataFrame(
            {
                "patient_id": patient_id,
                "datetime": pd.date_range("2024-01-01", periods=n_rows, freq="5min"),
                "bg_mM": 7.5 + 2 * np.sin(steps * 0.05 + phase),
            }
        )
        for phase, patient_id in enumerate(["a", "b"])
    )


@pytest.mark.parametrize(
    ("use_cpu", "device"),
    [(True, "cpu"), (False, None)],
    ids=["use_cpu", "library-default"],
)
@pytest.mark.parametrize("route", ["fitted", "zero-shot", "zero-shot-with-token"])
def test_predict_gives_the_pipeline_its_device(
    monkeypatch: pytest.MonkeyPatch, route: str, use_cpu: bool, device: str | None
) -> None:
    """Given no device, the library takes the first GPU it sees."""
    from src.models.ttm import TTMConfig
    from src.models.ttm import model as ttm_model
    from src.models.ttm.model import TTMForecaster

    given: dict = {}

    def _pipeline(**kwargs):
        given.update(kwargs)
        return lambda data: pd.DataFrame({"bg_mM": [7.0]})

    def _no_weights(self: TTMForecaster) -> None:
        self.model = SimpleNamespace(
            config=SimpleNamespace(
                resolution_prefix_tuning=route == "zero-shot-with-token"
            )
        )

    monkeypatch.setattr(ttm_model, "TimeSeriesForecastingPipeline", _pipeline)
    monkeypatch.setattr(TTMForecaster, "_initialize_model", _no_weights)
    model = TTMForecaster(
        TTMConfig(training_mode="zero_shot", num_epochs=0, use_cpu=use_cpu)
    )
    if route == "fitted":
        model.is_fitted = True
        model.preprocessor = SimpleNamespace(
            target_columns=["bg_mM"], observable_columns=[]
        )

    model._predict(_panel(n_rows=8))

    assert given.get("device") == device


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU to stay off")
@pytest.mark.parametrize("route", ["fitted", "zero-shot", "zero-shot-with-token"])
def test_use_cpu_keeps_the_real_model_off_the_gpu(tmp_path: Path, route: str) -> None:
    from src.models.ttm import TTMConfig
    from src.models.ttm.model import TTMForecaster

    fit = route == "fitted"
    model = TTMForecaster(
        TTMConfig(
            # At 12 steps the weights are a revision that needs a frequency token.
            forecast_length=12 if route == "zero-shot-with-token" else 96,
            training_mode="fine_tune" if fit else "zero_shot",
            num_epochs=1 if fit else 0,
            use_cpu=True,
            fp16=False,
            dataloader_num_workers=0,
        )
    )
    panel = _panel(n_rows=800)
    if fit:
        model.fit(panel, output_dir=str(tmp_path))

    model.predict(panel[panel["patient_id"] == "a"].tail(512))

    assert {parameter.device.type for parameter in model.model.parameters()} == {"cpu"}
