# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Optuna storage-backend selection in the HPO engine."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

optuna = pytest.importorskip("optuna")

from optuna.storages import JournalStorage, RDBStorage  # noqa: E402
from optuna.trial import Trial  # noqa: E402

from src.utils.unit import GLUCOSE_CONVERSION_POLICY  # noqa: E402
from src.workflows.hpo.engine import (  # noqa: E402
    GLUCOSE_POLICY_ATTR,
    StudySpec,
    _build_storage,
    _initialize_glucose_policy,
    _resolve_journal_path,
    _warm_start,
    cmd_run,
    create_study,
    policy_qualified_study_name,
)


def test_resolve_journal_path_from_sqlite_url():
    # Legacy sqlite URLs map to a sibling .journal so existing configs keep working.
    assert str(_resolve_journal_path("sqlite:///results/optuna/x.db")) == (
        "results/optuna/x.journal"
    )


def test_resolve_journal_path_from_plain_and_scheme():
    assert str(_resolve_journal_path("results/optuna/x.journal")) == (
        "results/optuna/x.journal"
    )
    # journal:/// mirrors sqlite:///'s convention: 3 slashes -> relative path,
    # 4 slashes -> absolute path.
    assert str(_resolve_journal_path("journal:///tmp/y.journal")) == "tmp/y.journal"
    assert str(_resolve_journal_path("journal:////tmp/y.journal")) == "/tmp/y.journal"


def test_default_backend_is_journal(tmp_path):
    db = tmp_path / "study.db"
    storage = _build_storage({"storage": f"sqlite:///{db}"})
    assert isinstance(storage, JournalStorage)
    # The journal file is created alongside, with a .journal suffix.
    assert (tmp_path / "study.journal").exists()
    assert not db.exists()


def test_journal_backend_round_trips(tmp_path):
    config = {"storage": str(tmp_path / "s.journal"), "storage_backend": "journal"}
    study = optuna.create_study(
        study_name="rt", storage=_build_storage(config), load_if_exists=True
    )
    study.add_trial(
        optuna.trial.create_trial(
            params={"x": 1.0},
            distributions={"x": optuna.distributions.FloatDistribution(0.0, 2.0)},
            value=0.5,
        )
    )
    reopened = optuna.load_study(study_name="rt", storage=_build_storage(config))
    assert len(reopened.trials) == 1


def test_rdb_backend_opt_in(tmp_path):
    db = tmp_path / "study.db"
    storage = _build_storage({"storage": f"sqlite:///{db}", "storage_backend": "rdb"})
    assert isinstance(storage, RDBStorage)
    assert db.exists()


def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="storage_backend"):
        _build_storage({"storage": "sqlite:///x.db", "storage_backend": "bogus"})


def _trial(value: float):
    return optuna.trial.create_trial(
        params={"x": 1.0},
        distributions={"x": optuna.distributions.FloatDistribution(0.0, 2.0)},
        value=value,
        user_attrs={"val_rmse": value},
    )


def test_glucose_policy_stamped_on_new_study_and_legacy_rejected(tmp_path):
    storage = _build_storage({"storage": str(tmp_path / "s.journal")})
    fresh = optuna.create_study(study_name="fresh", storage=storage)
    _initialize_glucose_policy(fresh)
    assert fresh.user_attrs[GLUCOSE_POLICY_ATTR] == GLUCOSE_CONVERSION_POLICY
    _initialize_glucose_policy(fresh)  # idempotent on resume

    legacy = optuna.create_study(study_name="legacy", storage=storage)
    legacy.add_trial(_trial(1.0))
    with pytest.raises(ValueError, match="glucose conversion policy None"):
        _initialize_glucose_policy(legacy)


def test_warm_start_rejects_source_from_other_policy(tmp_path):
    config = {"storage": str(tmp_path / "s.journal"), "warm_start_from": "old"}
    storage = _build_storage(config)
    old = optuna.create_study(study_name="old", storage=storage)
    old.set_user_attr(GLUCOSE_POLICY_ATTR, "legacy-rounded")
    old.add_trial(_trial(1.0))
    new = optuna.create_study(study_name="new", storage=storage)
    with pytest.raises(ValueError, match="legacy-rounded"):
        _warm_start(new, config)
    assert len(new.trials) == 0


def test_study_identity_and_artifacts_are_qualified_by_policy(tmp_path, monkeypatch):
    def build_objective(
        config: dict[str, Any],
        data: Any,
        bounds: Any,
        gpu_label: str,
        metric_names: Sequence[str],
        is_multi: bool,
    ) -> Callable[[Trial], float]:
        def objective(trial: Trial) -> float:
            path = Path(config["output_root"]) / f"trial_{trial.number:05d}"
            path.mkdir(parents=True)
            (path / "checkpoint").write_text(trial.study.study_name, encoding="utf-8")
            return 0.0

        return objective

    spec = StudySpec(
        default_config={},
        build_bounds=lambda _config: {},
        build_objective=build_objective,
        build_data=lambda _config: None,
    )
    config = {
        "study_name": "same-configured-name",
        "storage": str(tmp_path / "studies.journal"),
        "output_root": str(tmp_path / "models"),
    }

    assert cmd_run(spec, config, n_trials=1, gpu_label="") == 0
    current = create_study(spec, config)
    assert current.study_name == (f"same-configured-name__{GLUCOSE_CONVERSION_POLICY}")
    assert policy_qualified_study_name(current.study_name) == current.study_name
    resumed = create_study(spec, config)
    assert resumed.study_name == current.study_name

    monkeypatch.setattr(
        "src.workflows.hpo.engine.GLUCOSE_CONVERSION_POLICY", "glucose-v2"
    )
    assert cmd_run(spec, config, n_trials=1, gpu_label="") == 0
    next_policy = create_study(spec, config)

    assert next_policy.study_name == "same-configured-name__glucose-v2"
    assert next_policy.study_name != current.study_name
    assert current.user_attrs[GLUCOSE_POLICY_ATTR] == GLUCOSE_CONVERSION_POLICY
    for study in (current, next_policy):
        checkpoint = (
            tmp_path / "models" / study.study_name / "trial_00000" / "checkpoint"
        )
        assert checkpoint.read_text(encoding="utf-8") == study.study_name
