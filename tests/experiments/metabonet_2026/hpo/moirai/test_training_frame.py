# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""What the MetaboNet Moirai sweeps hand to fit()."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import optuna
import pandas as pd
import pytest

from experiments.metabonet_2026.hpo._shared.data import PatientData
from experiments.metabonet_2026.hpo._shared.features import TARGET_COL
from experiments.metabonet_2026.hpo.moirai.objective import MoiraiObjective
from experiments.metabonet_2026.hpo.moirai2.objective import Moirai2Objective
from experiments.metabonet_2026.hpo.moirai2.search_space import (
    Moirai2SearchSpaceBounds,
)
from src.data.preprocessing.gap_handling import build_training_data

DAY = 288


def _patient() -> PatientData:
    """Four days of training region, then a day of validation."""
    glucose = np.full(5 * DAY, 180.0)
    glucose[DAY : DAY + 6] = np.nan  # 30 minutes
    glucose[3 * DAY : 3 * DAY + 7] = 0.0  # 35 minutes, zero means no reading
    index = pd.date_range("2024-01-01", periods=len(glucose), freq="5min")
    frame = pd.DataFrame({TARGET_COL: glucose}, index=index)
    return PatientData("p1", frame, split_ts=index[4 * DAY - 1])


@pytest.mark.parametrize(
    ("objective_class", "settings"),
    [
        (MoiraiObjective, {}),
        (Moirai2Objective, {"bounds": Moirai2SearchSpaceBounds()}),
    ],
)
def test_the_sweep_leaves_the_gaps_to_fit(
    objective_class, settings, tmp_path, monkeypatch
) -> None:
    fitted: dict[str, Any] = {}

    class Forecaster:
        def __init__(self, config: Any) -> None:
            self.config = config

        def fit(self, frame: pd.DataFrame, **_: Any) -> None:
            fitted.update(frame=frame, config=self.config)
            raise RuntimeError("seen enough")

    monkeypatch.setattr(
        objective_class,
        "_import_wrapper",
        staticmethod(lambda: (lambda **kwargs: SimpleNamespace(**kwargs), Forecaster)),
    )
    data = SimpleNamespace(patients=[_patient()], imputation_threshold_mins=30)
    objective = objective_class(data, str(tmp_path), **settings)
    optuna.create_study().optimize(objective, n_trials=1)

    frame, config = fitted["frame"], fitted["config"]
    assert len(frame) == 4 * DAY
    assert frame["bg_mM"].isna().sum() == 6 + 7
    # The same limit as the other MetaboNet sweeps, and everyone is trained on:
    # the sweep validates on the end of each record.
    assert config.imputation_threshold_mins == 30
    assert config.early_stopping_participants == 0

    training = build_training_data(
        frame,
        min_length=24,
        imputation_threshold_mins=config.imputation_threshold_mins,
        early_stopping_participants=config.early_stopping_participants,
    )
    assert [len(one.frame) for one in training.train] == [3 * DAY, DAY - 7]
    assert training.train[0].frame["bg_mM"].round(2).unique().tolist() == [9.99]
