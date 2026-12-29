"""TimeGrad's own rules on top of the shared training step."""

from __future__ import annotations

import pytest

pytest.importorskip("pts")

from src.models.timegrad.config import TimeGradConfig  # noqa: E402


def test_a_timegrad_series_also_covers_the_longest_lag() -> None:
    config = TimeGradConfig(context_length=512, forecast_length=96)

    assert config.required_series_length == 512 + 96 + 48
