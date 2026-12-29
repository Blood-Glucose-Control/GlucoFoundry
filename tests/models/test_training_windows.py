"""What every model family trains on (#338, #339).

Glucose is a code: ``participant * OFFSET + step``. Neighbours in a clean
window differ by exactly 1. A larger difference is a jump in time, a huge one
is another participant, and a code that is not in the table was filled in.

Each family is asked for the windows it trains on, through ``fit()``. A family
whose library cuts its own windows is asked for the series it hands over, and
every window of those is checked. Families that need their own environment run
there and are skipped elsewhere.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, NamedTuple, Optional

import numpy as np
import pandas as pd
import pytest

from src.config.schemas.model_configs import MODEL_REGISTRY

CONTEXT, FORECAST = 144, 72
WINDOW = CONTEXT + FORECAST
OFFSET = 100_000
PER_HOUR = 12
PER_DAY = 24 * PER_HOUR
LIMIT_STEPS = 9  # 45 minutes


def _participant(number: int, days: int) -> pd.DataFrame:
    steps = np.arange(days * PER_DAY)
    return pd.DataFrame(
        {
            "patient_id": f"p{number}",
            "datetime": pd.Timestamp("2024-01-01") + steps * pd.Timedelta(minutes=5),
            "bg_mM": number * OFFSET + steps.astype(float),
            "iob": 1.0,
        }
    )


def _coded_table() -> pd.DataFrame:
    def without(frame: pd.DataFrame, first: int, steps: int) -> None:
        frame.loc[first : first + steps - 1, "bg_mM"] = np.nan

    p1 = _participant(1, days=9)
    without(p1, 1 * PER_DAY, 6)  # 30 minutes: filled
    without(p1, 2 * PER_DAY, 9)  # 45 minutes: filled
    without(p1, 4 * PER_DAY, 10)  # 50 minutes: not filled
    without(p1, 6 * PER_DAY, 10 * PER_HOUR)
    without(p1, 9 * PER_DAY - 36, 36)  # ends without glucose
    p2 = _participant(2, days=6)
    without(p2, 0, 36)  # starts without glucose
    without(p2, 4 * PER_DAY + 7, 24)
    p2 = p2.drop(index=range(3 * PER_DAY, 4 * PER_DAY))  # a day of rows is gone
    p2 = p2.drop(index=PER_DAY + 5)  # and one row, which is filled
    # No gaps, and nothing between p2's last row and p3's first.
    others = [_participant(number, days=3) for number in (3, 4, 5, 6)]
    # Exactly one window, for libraries that cut a piece off every series.
    p7 = _participant(7, days=2)
    without(p7, WINDOW, 2 * PER_DAY - WINDOW)
    return pd.concat([p1, p2, *others, p7], ignore_index=True)


TABLE = _coded_table()
RECORDED = set(TABLE["bg_mM"].dropna().astype(int))
PARTICIPANTS = {1, 2, 3, 4, 5, 6, 7}


class Windows(NamedTuple):
    """Glucose of each window: context, then forecast."""

    train: list[np.ndarray]
    #: None for a model that does not look at the held-out participants.
    early_stopping: Optional[list[np.ndarray]]


def _every_window(series: Iterable[np.ndarray]) -> list[np.ndarray]:
    return [
        values[start : start + WINDOW]
        for values in series
        for start in range(0, len(values) - WINDOW + 1, PER_HOUR)
    ]


def _autogluon(model: Any, data: Any) -> Windows:
    def items(frame: Any) -> list[np.ndarray]:
        # The predictor puts the data on its own grid like this.
        frame = frame.convert_frequency("5min")
        return [frame.loc[i]["target"].to_numpy() for i in frame.item_ids]

    train, tuning, _ = model._prepare_training_data(data)
    return Windows(_every_window(items(train)), _every_window(items(tuning)))


def _darts(model: Any, data: Any) -> Windows:
    series, _, _ = model._prepare_training_data(data)
    return Windows(_every_window(s.values().ravel() for s in series), None)


def _baselines(model: Any, data: Any) -> Windows:
    contexts, forecasts, _ = model._prepare_training_data(data)
    return Windows(list(np.hstack([contexts, forecasts])), None)


def _cgm_jepa(model: Any, data: Any) -> Windows:
    def glucose(loader: Any) -> list[np.ndarray]:
        windows = np.concatenate(loader.dataset.tensors, axis=1)
        return list(windows.astype(float) / 18.018)  # it works in mg/dL

    train, early_stopping, _ = model._prepare_training_data(data)
    return Windows(glucose(train), glucose(early_stopping))


def _moment(model: Any, data: Any) -> Windows:
    def glucose(loader: Any) -> list[np.ndarray]:
        return [
            np.concatenate([window["context"][:, 0], window["target"]])
            for window in loader.dataset
        ]

    train, early_stopping, _ = model._prepare_training_data(data)
    return Windows(glucose(train), glucose(early_stopping))


def _moirai(model: Any, data: Any) -> Windows:
    # Before the uni2ts model packs them into patches.
    past, future, *_ = model._prepare_training_tensors(data.train)
    return Windows(
        [np.concatenate(window) for window in zip(past[..., 0], future[..., 0])], None
    )


def _timegrad(model: Any, data: Any) -> Windows:
    dataset, _, _ = model._prepare_training_data(data)
    return Windows(_every_window(entry["target"][0] for entry in dataset), None)


def _timesfm(model: Any, data: Any) -> Windows:
    def glucose(loader: Any) -> list[np.ndarray]:
        return [np.concatenate(sample) for sample in loader.dataset.samples]

    train, evaluation, _ = model._prepare_training_data(data)
    return Windows(glucose(train), glucose(evaluation))


def _timesfm3(model: Any, data: Any) -> Windows:
    def glucose(windows: Any) -> list[np.ndarray]:
        return [np.concatenate([context, future]) for context, _, future in windows]

    train, early_stopping, _ = model._prepare_training_data(data)
    return Windows(glucose(train), glucose(early_stopping))


def _toto(model: Any, data: Any) -> Windows:
    # It learns to predict one patch at a time.
    model._patch_size = FORECAST

    def glucose(loader: Any) -> list[np.ndarray]:
        dataset = loader.dataset
        return [dataset[i].series[0].numpy() for i in range(len(dataset))]

    train, early_stopping, _ = model._prepare_training_data(data)
    return Windows(glucose(train), glucose(early_stopping))


def _ttm(model: Any, data: Any) -> Windows:
    model.model = model.preprocessor = None

    def glucose(loader: Any) -> list[np.ndarray]:
        (scaler,) = model.preprocessor.target_scaler_dict.values()
        return [
            scaler.inverse_transform(
                np.concatenate([window["past_values"], window["future_values"]])
            ).ravel()
            for window in loader.dataset
        ]

    train, early_stopping, _ = model._prepare_training_data(data)
    return Windows(glucose(train), glucose(early_stopping))


#: The windows each family trains on, given its model and what fit() hands it.
CASES: dict[str, Callable[[Any, Any], Windows]] = {
    "baselines": _baselines,
    "cgm_jepa": _cgm_jepa,
    "chronos2": _autogluon,
    "deepar": _autogluon,
    "gbm": _autogluon,
    "moirai": _moirai,
    "moirai2": _moirai,
    "moment": _moment,
    "naive_baseline": _autogluon,
    "patchtst": _autogluon,
    "statistical": _autogluon,
    "tft": _autogluon,
    "tide": _autogluon,
    "timegrad": _timegrad,
    "timesfm": _timesfm,
    "timesfm3": _timesfm3,
    "toto": _toto,
    "tsmixer": _darts,
    "ttm": _ttm,
}

#: Settings a family needs for the small windows here.
SETTINGS: dict[str, dict[str, Any]] = {
    "baselines": {"model_name": "linear"},  # the only one that trains
    # It asks for 48 steps more than a window, for its lags.
    "timegrad": {"min_segment_length": WINDOW},
}

#: Families that never train.
ZERO_SHOT_ONLY = {"sundial"}


def test_every_model_that_trains_has_a_case() -> None:
    assert set(CASES) == set(MODEL_REGISTRY) - ZERO_SHOT_ONLY


@pytest.fixture(scope="module")
def trained_on(tmp_path_factory) -> Callable[[str], tuple[Windows, set[int]]]:
    """The windows of a model type, and who was held out."""
    known: dict[str, tuple[Windows, set[int]]] = {}

    def windows_of(model_type: str) -> tuple[Windows, set[int]]:
        if model_type not in known:
            known[model_type] = _windows_of(model_type, tmp_path_factory.mktemp("fit"))
        return known[model_type]

    return windows_of


def _windows_of(model_type: str, output_dir: Any) -> tuple[Windows, set[int]]:
    seen: dict[str, Any] = {}

    def record(self: Any, data: Any, output_dir: str, **kwargs: Any) -> dict:
        seen["windows"] = CASES[model_type](self, data)
        seen["held_out"] = {int(p[1:]) for p in data.early_stopping_participants}
        return {}

    try:
        forecaster = MODEL_REGISTRY[model_type].forecaster_class()
        # Without __init__, which loads the pretrained weights.
        model = object.__new__(
            type("Recorded", (forecaster,), {"_train_model": record})
        )
        model.config = forecaster.config_class(
            context_length=CONTEXT,
            forecast_length=FORECAST,
            early_stopping_seed=43,  # holds out participant 4
            **SETTINGS.get(model_type, {}),
        )
        model.fit(TABLE, output_dir=str(output_dir))
    except ImportError as exc:
        cause = exc if isinstance(exc, ModuleNotFoundError) else exc.__cause__
        missing = getattr(cause, "name", None) or ""
        if not missing or missing.split(".")[0] in ("src", "experiments"):
            raise
        pytest.skip(f"{model_type} needs {missing}")
    return seen["windows"], seen["held_out"]


def _people(windows: list[np.ndarray]) -> set[int]:
    return {int(round(v)) // OFFSET for w in windows for v in (w.min(), w.max())}


@pytest.mark.parametrize("model_type", sorted(CASES))
def test_a_window_is_one_participants_consecutive_steps(model_type, trained_on) -> None:
    windows, _ = trained_on(model_type)

    assert windows.train
    for window in windows.train + (windows.early_stopping or []):
        assert len(window) == WINDOW
        # Also fails on a missing value.
        np.testing.assert_allclose(np.diff(window), 1, atol=0.2)


@pytest.mark.parametrize("model_type", sorted(CASES))
def test_no_window_has_a_filled_gap_over_the_limit(model_type, trained_on) -> None:
    windows, _ = trained_on(model_type)

    longest = 0
    for window in windows.train + (windows.early_stopping or []):
        run = 0
        for code in np.rint(window).astype(int):
            run = 0 if code in RECORDED else run + 1
            longest = max(longest, run)
    # The table has a gap of exactly the limit, so it is reached.
    assert longest == LIMIT_STEPS


@pytest.mark.parametrize("model_type", sorted(CASES))
def test_the_model_learns_from_everyone_who_is_not_held_out(
    model_type, trained_on
) -> None:
    """Participant 7 has exactly one window, which no library may drop."""
    windows, held_out = trained_on(model_type)

    assert held_out == {4}
    assert _people(windows.train) == PARTICIPANTS - held_out


@pytest.mark.parametrize("model_type", sorted(CASES))
def test_early_stopping_uses_the_held_out_participants(model_type, trained_on) -> None:
    windows, held_out = trained_on(model_type)

    if windows.early_stopping is None:
        pytest.skip(f"{model_type} trains without early stopping")
    assert _people(windows.early_stopping) == held_out
