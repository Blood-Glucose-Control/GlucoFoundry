"""Parameter counts recorded on nocturnal HPO trials (#175)."""

from __future__ import annotations

import optuna
import pytest

from experiments.nocturnal.hpo._shared import objective as objective_mod
from src.models.parameters import ParameterCount
from src.workflows.hpo.engine import _trial_parameters


def test_successful_recount_clears_the_earlier_failure_reason(monkeypatch) -> None:
    """A lazy zero-shot pipeline can't be counted until its first prediction."""
    counts = iter(
        [
            ParameterCount(None, None, "torch:pipeline", reason="not loaded yet"),
            ParameterCount(1_000, 10, "torch:pipeline"),
        ]
    )
    monkeypatch.setattr(objective_mod, "count_parameters", lambda model: next(counts))
    study = optuna.create_study()
    trial = study.ask()

    objective_mod._record_parameters(trial, object())
    assert trial.user_attrs["parameter_count_reason"] == "not loaded yet"
    objective_mod._record_parameters(trial, object())

    attrs = study.trials[0].user_attrs
    assert attrs["n_parameters"] == 1_000
    assert attrs["parameter_count_reason"] is None
    assert _trial_parameters(attrs) == {
        "total": 1_000,
        "trainable": 10,
        "method": "torch:pipeline",
        "reason": None,
    }


def test_counted_first_time_records_no_reason(monkeypatch) -> None:
    monkeypatch.setattr(
        objective_mod,
        "count_parameters",
        lambda model: ParameterCount(5, 5, "torch:model"),
    )
    study = optuna.create_study()
    trial = study.ask()
    objective_mod._record_parameters(trial, object())
    assert "parameter_count_reason" not in study.trials[0].user_attrs


@pytest.fixture(autouse=True)
def _quiet_optuna():
    optuna.logging.set_verbosity(optuna.logging.WARNING)
