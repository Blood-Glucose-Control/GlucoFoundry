# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Tests for the nocturnal ``demographics.parquet`` sidecar writer."""

from __future__ import annotations

import pandas as pd

from experiments.nocturnal.storage import write_episode_demographics
from src.data.diabetes_datasets.dataset_base import ATTRIBUTE_INTERVAL_COLUMNS


def _intervals() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "patient_id": ["p1", "p1"],
            "field": ["device", "device"],
            "value": ["A", "B"],
            "valid_from": pd.to_datetime(["2024-01-01", "2024-01-04"]),
            "valid_to": pd.to_datetime(["2024-01-04", None]),
        }
    )


def test_writes_snapshot_joinable_with_episodes(tmp_path) -> None:
    static = pd.DataFrame({"sex": ["F"]}, index=pd.Index(["p1"], name="patient_id"))
    per_episode = [
        {"patient_id": "p1", "anchor": "2024-01-02T00:00:00", "rmse": 1.0},
        {"patient_id": "p1", "anchor": "2024-01-05T00:00:00", "rmse": 2.0},
    ]
    path = write_episode_demographics(per_episode, static, _intervals(), tmp_path)
    assert path == tmp_path / "demographics.parquet"
    out = pd.read_parquet(path)
    assert list(out.columns) == ["patient_id", "anchor", "device", "sex"]
    assert list(out["device"]) == ["A", "B"]
    episodes = pd.DataFrame(per_episode)
    assert len(episodes.merge(out, on=["patient_id", "anchor"])) == 2


def test_no_demographics_writes_nothing(tmp_path) -> None:
    static = pd.DataFrame(index=pd.Index([], name="patient_id"))
    empty = pd.DataFrame({c: [] for c in ATTRIBUTE_INTERVAL_COLUMNS})
    per_episode = [{"patient_id": "p1", "anchor": "2024-01-02T00:00:00"}]
    assert write_episode_demographics(per_episode, static, empty, tmp_path) is None
    assert not (tmp_path / "demographics.parquet").exists()
