# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

import json

import numpy as np
import pytest

from experiments.nocturnal._old_runs import OldRunError
from experiments.nocturnal.visualization import (
    DEFAULT_BOXPLOT_QUANTILES,
    DEFAULT_IQR_QUANTILES,
    DEFAULT_PROBABILISTIC_INNER_INTERVAL,
    DEFAULT_PROBABILISTIC_OUTER_INTERVAL,
    VISUALIZATION_QUANTILE_DEFAULTS,
    compute_horizon_rmse_quantiles,
    compute_horizon_rmse_stats,
    interpolate_quantile_trace,
    load_prediction_actual_arrays,
    load_probabilistic_forecast_arrays,
)


def test_load_prediction_actual_arrays_from_npz(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    predictions = np.array([[2.0, 3.0], [2.0, 3.0]])
    actuals = np.array([[1.0, 1.0], [1.0, 1.0]])
    np.savez(run_dir / "forecasts.npz", predictions=predictions, actuals=actuals)

    loaded_predictions, loaded_actuals = load_prediction_actual_arrays(run_dir)
    np.testing.assert_allclose(loaded_predictions, predictions)
    np.testing.assert_allclose(loaded_actuals, actuals)


def test_load_prediction_actual_arrays_rejects_single_file_results(tmp_path):
    """The old ``nocturnal_results.json`` is refused, as a folder or a file."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    payload = {
        "per_episode": [
            {"pred": [2.0, 3.0], "target_bg": [1.0, 1.0]},
            {"pred": [2.0, 3.0], "target_bg": [1.0, 1.0]},
        ]
    }
    json_path = run_dir / "nocturnal_results.json"
    json_path.write_text(json.dumps(payload))

    for path in (run_dir, json_path):
        with pytest.raises(ValueError, match="forecasts.npz") as excinfo:
            load_prediction_actual_arrays(path)
        assert "nocturnal_results.json" in str(excinfo.value)


def test_load_prediction_actual_arrays_missing_outputs(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_prediction_actual_arrays(tmp_path)


def test_horizon_rmse_helpers_return_expected_values():
    predictions = np.array([[2.0, 3.0], [2.0, 3.0]])
    actuals = np.array([[1.0, 1.0], [1.0, 1.0]])

    quantiles = compute_horizon_rmse_quantiles(predictions, actuals)
    assert len(quantiles) == 2
    assert quantiles[0]["horizon_minutes"] == 5.0
    assert quantiles[1]["horizon_minutes"] == 10.0
    assert quantiles[0]["rmse"] == pytest.approx(1.0)
    assert quantiles[1]["rmse"] == pytest.approx(2.0)
    assert quantiles[0]["median"] == pytest.approx(1.0)
    assert quantiles[1]["median"] == pytest.approx(2.0)
    assert quantiles[0]["whisker_low"] == pytest.approx(1.0)
    assert quantiles[1]["whisker_high"] == pytest.approx(2.0)
    assert quantiles[0]["q50"] == pytest.approx(1.0)
    assert quantiles[1]["q50"] == pytest.approx(2.0)

    stats = compute_horizon_rmse_stats(predictions, actuals)
    np.testing.assert_allclose(stats["hours"], np.array([1 / 12, 1 / 6]))
    np.testing.assert_allclose(stats["mean"], np.array([1.0, 2.0]))
    np.testing.assert_allclose(stats["band_low"], np.array([1.0, 2.0]))
    np.testing.assert_allclose(stats["band_high"], np.array([1.0, 2.0]))
    np.testing.assert_allclose(stats["q25"], np.array([1.0, 2.0]))
    np.testing.assert_allclose(stats["q75"], np.array([1.0, 2.0]))
    np.testing.assert_allclose(stats["cumulative"], np.array([1.0, np.sqrt(2.5)]))


def test_horizon_rmse_helpers_allow_custom_quantiles():
    predictions = np.array([[1.0, 3.0], [3.0, 5.0]])
    actuals = np.array([[1.0, 1.0], [1.0, 1.0]])

    custom_boxplot = (5.0, 20.0, 50.0, 80.0, 95.0)
    quantiles = compute_horizon_rmse_quantiles(
        predictions,
        actuals,
        quantiles=custom_boxplot,
    )
    assert "q5" in quantiles[0]
    assert "q95" in quantiles[0]
    assert quantiles[0]["whisker_low"] == pytest.approx(quantiles[0]["q5"])
    assert quantiles[0]["box_low"] == pytest.approx(quantiles[0]["q20"])
    assert quantiles[0]["box_high"] == pytest.approx(quantiles[0]["q80"])
    assert quantiles[0]["whisker_high"] == pytest.approx(quantiles[0]["q95"])

    custom_iqr = (10.0, 90.0)
    stats = compute_horizon_rmse_stats(predictions, actuals, iqr_quantiles=custom_iqr)
    np.testing.assert_allclose(stats["band_low"], stats["q10"])
    np.testing.assert_allclose(stats["band_high"], stats["q90"])


def test_load_probabilistic_forecast_arrays(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    actuals = np.array([[1.0, 2.0], [3.0, 4.0]])
    quantile_forecasts = np.array(
        [
            [[0.8, 1.8], [1.0, 2.0], [1.2, 2.2]],
            [[2.8, 3.8], [3.0, 4.0], [3.2, 4.2]],
        ]
    )
    quantile_levels = np.array([0.1, 0.5, 0.9])
    episode_ids = np.array(["ep_a", "ep_b"])
    np.savez(
        run_dir / "forecasts.npz",
        actuals=actuals,
        quantile_forecasts=quantile_forecasts,
        quantile_levels=quantile_levels,
        episode_ids=episode_ids,
    )

    loaded_actuals, loaded_qf, loaded_ql, loaded_ids = (
        load_probabilistic_forecast_arrays(run_dir)
    )
    np.testing.assert_allclose(loaded_actuals, actuals)
    np.testing.assert_allclose(loaded_qf, quantile_forecasts)
    np.testing.assert_allclose(loaded_ql, quantile_levels)
    assert list(loaded_ids) == ["ep_a", "ep_b"]


def test_interpolate_quantile_trace():
    quantile_levels = np.array([0.1, 0.5, 0.9])
    quantile_forecast = np.array(
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ]
    )
    q25 = interpolate_quantile_trace(quantile_forecast, quantile_levels, 0.25)
    np.testing.assert_allclose(q25, np.array([1.75, 2.75]))


def test_visualization_quantile_defaults_bundle_is_consistent():
    assert (
        VISUALIZATION_QUANTILE_DEFAULTS.boxplot_quantiles == DEFAULT_BOXPLOT_QUANTILES
    )
    assert VISUALIZATION_QUANTILE_DEFAULTS.iqr_quantiles == DEFAULT_IQR_QUANTILES
    assert (
        VISUALIZATION_QUANTILE_DEFAULTS.probabilistic_outer_interval
        == DEFAULT_PROBABILISTIC_OUTER_INTERVAL
    )
    assert (
        VISUALIZATION_QUANTILE_DEFAULTS.probabilistic_inner_interval
        == DEFAULT_PROBABILISTIC_INNER_INTERVAL
    )


def test_load_probabilistic_forecast_arrays_rejects_archive_without_episode_ids(
    tmp_path,
):
    """The episodes are not numbered 0..n-1 in place of the recorded ids."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    np.savez(
        run_dir / "forecasts.npz",
        actuals=np.array([[1.0, 2.0], [3.0, 4.0]]),
        quantile_forecasts=np.zeros((2, 3, 2)),
        quantile_levels=np.array([0.1, 0.5, 0.9]),
    )

    for path in (run_dir, run_dir / "forecasts.npz"):
        with pytest.raises(OldRunError, match="episode_ids") as error:
            load_probabilistic_forecast_arrays(path)
        assert str(run_dir) in str(error.value)
