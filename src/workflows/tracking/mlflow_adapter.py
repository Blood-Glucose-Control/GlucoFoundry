"""Project a canonical run manifest (schema v2) into an MLflow run.

This module is a *mechanism only*: it is a pure, importable function that
syncs an already-built run manifest into MLflow. It deliberately does **not**
auto-run from any pipeline and does **not** wire Optuna — those are separate
follow-ups.

MLflow is an optional dependency (the ``tracking`` extra). It is imported
lazily inside :func:`sync_manifest_to_mlflow` so that importing
``src.workflows.tracking`` never requires MLflow to be installed.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)

#: Tag used to deduplicate / resume MLflow runs by canonical manifest run id.
GLUCOFOUNDRY_RUN_ID_TAG = "glucofoundry_run_id"

#: Conservative fallbacks if the installed MLflow does not expose the limits.
_DEFAULT_MAX_PARAM_VAL_LENGTH = 6000
_DEFAULT_MAX_TAG_VAL_LENGTH = 5000
_DEFAULT_MAX_ENTITY_KEY_LENGTH = 250

#: Maps a run-manifest status to its terminal MLflow run status. ``interrupted``
#: (e.g. a pruned HPO trial or a KeyboardInterrupt) maps to ``KILLED`` so it
#: stays distinct from genuine failures; unknown statuses are treated as FAILED.
_MLFLOW_RUN_STATUS = {
    "success": "FINISHED",
    "failed": "FAILED",
    "interrupted": "KILLED",
}


def _import_mlflow() -> Any:
    """Import MLflow lazily, with an actionable error when it is missing."""
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise ImportError(
            "MLflow is required to sync run manifests to MLflow. "
            "Install the optional extra with: pip install 'glucofoundry[tracking]'"
        ) from exc
    return mlflow


def _flatten(value: Any, parent_key: str, out: dict[str, Any], sep: str = ".") -> None:
    """Flatten nested mappings into dotted keys; keep lists/scalars as leaves."""
    if isinstance(value, Mapping):
        for key, child in value.items():
            next_key = f"{parent_key}{sep}{key}" if parent_key else str(key)
            _flatten(child, next_key, out, sep)
    else:
        out[parent_key] = value


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _stringify(value: Any, limit: int) -> str:
    text = str(value)
    return text[:limit]


def _filter_literal(value: Any) -> str:
    """Quote a value as an MLflow search-filter string literal.

    MLflow's filter grammar has no in-literal escape for quotes, so a value
    containing a single quote (e.g. a ``--study-name`` with an apostrophe)
    would otherwise produce an invalid filter and make ``search_runs`` raise.
    Wrap in double quotes when the value contains a single quote (and no double
    quote); otherwise use single quotes. A value containing *both* quote
    characters cannot be represented at all, so fail fast with a clear error.
    """
    text = str(value)
    if "'" in text and '"' in text:
        raise ValueError(
            "Cannot build an MLflow search filter for a run id containing both "
            f"single and double quotes: {text!r}. MLflow's filter grammar has no "
            "in-literal escape; use a run id without mixed quote characters."
        )
    if "'" in text:
        return f'"{text}"'
    return f"'{text}'"


def _compute_metrics(compute: Mapping[str, Any]) -> dict[str, Any]:
    """The compute block's comparable numbers, so MLflow can sort and plot them.

    A compute proxy is named by its ``kind`` (e.g. ``forward_flops_per_episode``).
    """
    proxy = compute.get("compute_proxy") or {}
    return {
        "n_parameters": compute.get("n_parameters"),
        "n_trainable_parameters": compute.get("n_trainable_parameters"),
        **(compute.get("timings") or {}),
        **({proxy["kind"]: proxy["value"]} if proxy else {}),
    }


def _compute_params(compute: Mapping[str, Any]) -> dict[str, Any]:
    """The rest of the compute block (hardware, methods, budget reference)."""
    logged_as_metrics = {"n_parameters", "n_trainable_parameters", "timings"}
    flat: dict[str, Any] = {}
    _flatten(
        {k: v for k, v in compute.items() if k not in logged_as_metrics},
        "compute",
        flat,
    )
    return {key: value for key, value in flat.items() if value is not None}


def _build_params(
    manifest: Mapping[str, Any], key_limit: int, val_limit: int
) -> dict[str, str]:
    """Flatten runtime config, compute context and provenance into MLflow params."""
    params: dict[str, str] = {}

    flat: dict[str, Any] = {}
    _flatten(manifest.get("resolved_runtime_config") or {}, "", flat)
    for key, value in flat.items():
        if not key:
            continue
        params[key[:key_limit]] = _stringify(value, val_limit)

    for key, value in _compute_params(manifest.get("compute") or {}).items():
        params[key[:key_limit]] = _stringify(value, val_limit)

    seed = manifest.get("seed")
    if seed is not None:
        params["seed"] = _stringify(seed, val_limit)

    for name in ("model_config_path", "experiment_config_path"):
        value = manifest.get(name)
        if value:
            params[name] = _stringify(value, val_limit)

    for name in ("data_config_paths", "data_snapshot_ids"):
        values = manifest.get(name) or []
        if values:
            params[name] = _stringify(", ".join(str(v) for v in values), val_limit)

    return params


def _build_tags(manifest: Mapping[str, Any], tag_limit: int) -> dict[str, str]:
    """Collect provenance / execution / status tags from the manifest."""
    raw: dict[str, Any] = {
        GLUCOFOUNDRY_RUN_ID_TAG: manifest.get("run_id"),
        "schema_version": manifest.get("schema_version"),
        "workflow_name": manifest.get("workflow_name"),
        "workflow_version": manifest.get("workflow_version"),
        "git_commit": manifest.get("git_commit"),
        "git_branch": manifest.get("git_branch"),
        "git_dirty": manifest.get("git_dirty"),
        "repository": manifest.get("repository"),
        "launcher_type": manifest.get("launcher_type"),
        "host": manifest.get("host"),
        "user": manifest.get("user"),
        "python_version": manifest.get("python_version"),
        "cuda_visible_devices": manifest.get("cuda_visible_devices"),
        "status": manifest.get("status"),
    }
    return {
        key: _stringify(value, tag_limit)
        for key, value in raw.items()
        if value is not None
    }


def _resolve_tracking_uri(manifest: Mapping[str, Any], tracking_uri: str | None) -> str:
    import os

    if tracking_uri:
        return tracking_uri
    env_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    artifact_root = manifest.get("artifact_root") or os.environ.get(
        "GLUCOFOUNDRY_ARTIFACTS_ROOT"
    )
    base = Path(artifact_root).expanduser() if artifact_root else Path(".")
    return str(base / "mlruns")


def _allow_file_store_if_needed(tracking_uri: str) -> None:
    """Opt into MLflow's file-store backend when the URI resolves to one.

    MLflow 3.x gates the local filesystem tracking backend behind
    ``MLFLOW_ALLOW_FILE_STORE``. Because this adapter's documented default (and
    fallback) is a local ``mlruns`` file store, enable it when the resolved URI
    is a file store. ``setdefault`` respects an explicit user override, and the
    flag is a harmless no-op on database/HTTP backends and on MLflow 2.x.

    A Windows drive-letter path (e.g. ``C:\\mlruns``) parses with a
    single-letter ``scheme`` (``c``), so single-letter schemes are treated as
    file stores too; real backend schemes (``sqlite``, ``http``, ...) are
    always multi-character.
    """
    import os
    from urllib.parse import urlparse

    scheme = urlparse(tracking_uri).scheme
    if scheme in ("", "file") or len(scheme) == 1:
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")


def sync_manifest_to_mlflow(
    manifest: Mapping[str, Any],
    *,
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    register_model: bool = True,
) -> str | None:
    """Project a canonical run manifest (schema v2) into an MLflow run.

    Parameters
    ----------
    manifest:
        A run manifest as produced by
        :func:`src.workflows.runtime.manifest.build_run_manifest`.
    tracking_uri:
        MLflow tracking URI. Precedence: this argument ->
        ``MLFLOW_TRACKING_URI`` env var -> a local ``mlruns`` file store under
        the manifest's ``artifact_root`` or ``GLUCOFOUNDRY_ARTIFACTS_ROOT``
        (falling back to ``./mlruns`` only when neither is set).
    experiment_name:
        MLflow experiment name. Defaults to the manifest ``workflow_name``.
    register_model:
        When ``True`` (default) and the manifest has an existing checkpoint,
        best-effort register the first checkpoint in the MLflow Model Registry.
        The default local file store does *not* support the registry, so
        registration failures are swallowed (logged at DEBUG); the run and its
        artifacts still succeed. Only database/HTTP backends support it.

    Returns
    -------
    str | None
        The MLflow run id of the synced run.

    Notes
    -----
    The sync is idempotent: runs are deduplicated by the
    ``glucofoundry_run_id`` tag. Re-syncing the same manifest resumes the
    existing MLflow run instead of creating a duplicate, and does not re-log
    params/metrics/artifacts (written once when the run is created), so metric
    histories and registered model versions are never duplicated.
    """
    mlflow = _import_mlflow()
    from mlflow.tracking import MlflowClient

    try:
        from mlflow.utils.mlflow_tags import MLFLOW_PARENT_RUN_ID
    except ImportError:  # pragma: no cover - defensive for older MLflow
        MLFLOW_PARENT_RUN_ID = "mlflow.parentRunId"

    try:
        from mlflow.utils.validation import (
            MAX_ENTITY_KEY_LENGTH,
            MAX_PARAM_VAL_LENGTH,
            MAX_TAG_VAL_LENGTH,
        )
    except ImportError:  # pragma: no cover - defensive for older MLflow
        MAX_ENTITY_KEY_LENGTH = _DEFAULT_MAX_ENTITY_KEY_LENGTH
        MAX_PARAM_VAL_LENGTH = _DEFAULT_MAX_PARAM_VAL_LENGTH
        MAX_TAG_VAL_LENGTH = _DEFAULT_MAX_TAG_VAL_LENGTH

    run_id = manifest.get("run_id")
    if not run_id:
        raise ValueError("Manifest is missing a 'run_id'; cannot sync to MLflow.")

    resolved_uri = _resolve_tracking_uri(manifest, tracking_uri)
    _allow_file_store_if_needed(resolved_uri)
    mlflow.set_tracking_uri(resolved_uri)
    exp_name = experiment_name or manifest.get("workflow_name") or "Default"
    experiment = mlflow.set_experiment(exp_name)

    client = MlflowClient()

    # Idempotent dedup: reuse an existing run tagged with this manifest run id.
    existing = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.{GLUCOFOUNDRY_RUN_ID_TAG} = {_filter_literal(run_id)}",
        max_results=1,
    )
    existing_run_id = existing[0].info.run_id if existing else None

    # Resolve the MLflow parent run (if any) by its own manifest-run-id tag.
    parent_mlflow_run_id: str | None = None
    parent_run_id = manifest.get("parent_run_id")
    if parent_run_id:
        parent_matches = client.search_runs(
            [experiment.experiment_id],
            filter_string=(
                f"tags.{GLUCOFOUNDRY_RUN_ID_TAG} = {_filter_literal(parent_run_id)}"
            ),
            max_results=1,
        )
        if parent_matches:
            parent_mlflow_run_id = parent_matches[0].info.run_id

    is_new_run = existing_run_id is None
    active = mlflow.start_run(run_id=existing_run_id)
    mlflow_run_id = active.info.run_id
    try:
        if parent_mlflow_run_id:
            mlflow.set_tag(MLFLOW_PARENT_RUN_ID, parent_mlflow_run_id)

        mlflow.set_tags(_build_tags(manifest, MAX_TAG_VAL_LENGTH))

        # Content (params, metrics, artifacts, model) is immutable for a given
        # manifest, and ``log_metric`` appends rather than replaces. Populate it
        # only when the run is first created so re-syncing the same manifest is
        # a true no-op that never duplicates metric points or model versions.
        if is_new_run:
            mlflow.log_params(
                _build_params(manifest, MAX_ENTITY_KEY_LENGTH, MAX_PARAM_VAL_LENGTH)
            )

            # Merged first: HPO trials also report their counts and timings as
            # key metrics, and logging a name twice would add a second point.
            metrics = {
                **_compute_metrics(manifest.get("compute") or {}),
                **(manifest.get("key_metrics") or {}),
            }
            for key, value in metrics.items():
                metric = _coerce_float(value)
                if metric is not None:
                    mlflow.log_metric(str(key)[:MAX_ENTITY_KEY_LENGTH], metric)

            for record in manifest.get("metrics_history") or []:
                metric_name = record.get("metric")
                metric_value = _coerce_float(record.get("value"))
                if metric_name is None or metric_value is None:
                    continue
                split = record.get("split") or "train"
                full_name = f"{split}_{metric_name}"[:MAX_ENTITY_KEY_LENGTH]
                step = record.get("step")
                if step is None:
                    step = record.get("epoch")
                if step is None:
                    step = 0
                mlflow.log_metric(full_name, metric_value, step=int(step))

            # Register the model first so its ``model/`` upload is the single
            # copy of that checkpoint; the artifact logging below then skips it
            # to avoid uploading the same checkpoint twice.
            registered_path = None
            if register_model:
                registered_path = _maybe_register_model(
                    mlflow, manifest, mlflow_run_id, exp_name
                )
            _log_output_artifacts(mlflow, manifest, skip=registered_path)
    except Exception:
        mlflow.end_run(status="FAILED")
        raise

    final_status = _MLFLOW_RUN_STATUS.get(str(manifest.get("status")), "FAILED")
    mlflow.end_run(status=final_status)
    return mlflow_run_id


def _log_output_artifacts(
    mlflow: Any, manifest: Mapping[str, Any], *, skip: str | None = None
) -> None:
    """Upload existing output paths from the manifest, skipping missing ones.

    ``skip`` (if given) is a checkpoint path already uploaded elsewhere (e.g.
    under ``model/`` by the registry step) and is not re-uploaded here.
    """
    skip_resolved = str(Path(skip)) if skip else None
    for field in ("checkpoint_paths", "prediction_paths", "plot_paths"):
        for raw_path in manifest.get(field) or []:
            if skip_resolved is not None and str(Path(raw_path)) == skip_resolved:
                continue
            path = Path(raw_path)
            if path.is_dir():
                mlflow.log_artifacts(str(path))
            elif path.is_file():
                mlflow.log_artifact(str(path))


def _maybe_register_model(
    mlflow: Any,
    manifest: Mapping[str, Any],
    mlflow_run_id: str,
    registry_name: str,
) -> str | None:
    """Best-effort register the first existing checkpoint in the registry.

    Logs the checkpoint under a ``model/`` artifact subdir and registers it.
    The local file store does not support the Model Registry, so failures are
    caught and logged at DEBUG — the run and its artifacts still succeed. Only
    database/HTTP backends support the registry.

    Returns the checkpoint path that was uploaded under ``model/`` (so the
    caller can avoid uploading it a second time), or ``None`` when there is no
    existing checkpoint.
    """
    first_existing = next(
        (p for p in (manifest.get("checkpoint_paths") or []) if Path(p).exists()),
        None,
    )
    if first_existing is None:
        return None

    checkpoint = Path(first_existing)
    if checkpoint.is_dir():
        mlflow.log_artifacts(str(checkpoint), artifact_path="model")
    else:
        mlflow.log_artifact(str(checkpoint), artifact_path="model")

    try:
        _register_model_version(mlflow, mlflow_run_id, registry_name)
    except mlflow.exceptions.MlflowException as exc:
        logger.debug(
            "MLflow model registration skipped (backend lacks a registry): %s", exc
        )
    except Exception as exc:  # noqa: BLE001 - registration must never break sync
        logger.debug("MLflow model registration skipped: %s", exc)

    return str(first_existing)


def _register_model_version(
    mlflow: Any, mlflow_run_id: str, registry_name: str
) -> None:
    """Register the run's ``model/`` artifact as a Model Registry version.

    Prefers ``mlflow.register_model(runs:/<id>/model)``; MLflow 3.x only accepts
    a flavored *logged model* there, so a raw checkpoint falls back to
    ``create_model_version`` against the logged artifact directory. On a backend
    without a registry (the default file store) both paths raise and the caller
    skips registration.
    """
    from mlflow.tracking import MlflowClient

    model_uri = f"runs:/{mlflow_run_id}/model"
    try:
        mlflow.register_model(model_uri, name=registry_name)
        return
    except mlflow.exceptions.MlflowException:
        # No flavored logged model under ``model/``; register the raw artifact.
        pass

    client = MlflowClient()
    try:
        client.create_registered_model(registry_name)
    except mlflow.exceptions.MlflowException:
        # Already exists (or the backend has no registry; the next call surfaces
        # that by raising, which the caller then skips on).
        pass
    client.create_model_version(
        name=registry_name,
        source=mlflow.get_artifact_uri("model"),
        run_id=mlflow_run_id,
    )
