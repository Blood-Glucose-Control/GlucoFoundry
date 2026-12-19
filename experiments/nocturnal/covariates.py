# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Covariate bucketing and model-capability lookup for the nocturnal recipe.

Extracted from the (removed) grand-summary table builder: the reusable pieces the
core evaluation/summarization path depends on — the per-model capability registry
(:data:`MODEL_PROPERTIES`), covariate-bucket classification
(:func:`bucket_from_covariates`), and run-config covariate reading
(:func:`read_covariate_cols`).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


# Buckets for the covariate configuration of a run.
COV_BUCKETS: tuple[str, ...] = ("zero_shot", "bg_only", "iob", "iob_cob")

# Architecture-level capabilities per model family.
# Keys match the `model` column emitted by NocturnalSummarizer (multi-variant
# models keep their `parent/variant` form, e.g. `statistical/AutoARIMA`).
#
# Booleans:
#   zero_shot_capable       -- pretrained weights usable with no fine-tune?
#   fine_tunable            -- supports per-dataset fine-tune in our pipeline?
#   supports_past_covariates-- accepts past covariates (IOB / COB / IA)?
#   univariate_only         -- forced to single channel?
#   probabilistic           -- emits quantiles / sample paths?
MODEL_PROPERTIES: dict[str, dict[str, Any]] = {
    # ---- Naive baselines ----
    # Naive baselines are deterministic; we evaluate them through the same
    # pipeline as fine-tuned models (mode=finetuned) so we mark them
    # fine_tunable rather than zero_shot_capable to match how the runs are
    # recorded.  Conceptually they have no learnable parameters either way.
    "naive_baseline/Naive": {
        "class": "naive",
        "zero_shot_capable": False,
        "fine_tunable": True,
        "supports_past_covariates": False,
        "univariate_only": True,
        "probabilistic": False,
        "architecture_summary": (
            "Last-observation-carried-forward. Deterministic; no learnable parameters."
        ),
    },
    "naive_baseline/Average": {
        "class": "naive",
        "zero_shot_capable": False,
        "fine_tunable": True,
        "supports_past_covariates": False,
        "univariate_only": True,
        "probabilistic": False,
        "architecture_summary": (
            "Mean of the context window. Deterministic; no learnable parameters."
        ),
    },
    # ---- Statistical ----
    "statistical/AutoARIMA": {
        "class": "statistical",
        "zero_shot_capable": False,
        "fine_tunable": True,
        "supports_past_covariates": False,
        "univariate_only": True,
        "probabilistic": True,
        "architecture_summary": (
            "Box-Jenkins ARIMA with automated (p,d,q) order selection per series; "
            "Gaussian predictive distribution."
        ),
    },
    "statistical/Theta": {
        "class": "statistical",
        "zero_shot_capable": False,
        "fine_tunable": True,
        "supports_past_covariates": False,
        "univariate_only": True,
        "probabilistic": False,
        "architecture_summary": (
            "Theta decomposition: drift line + simple exponential smoothing of "
            "deseasonalised series. Point forecasts only."
        ),
    },
    "statistical/NPTS": {
        "class": "statistical",
        "zero_shot_capable": False,
        "fine_tunable": True,
        "supports_past_covariates": False,
        "univariate_only": True,
        "probabilistic": True,
        "architecture_summary": (
            "Non-Parametric Time Series: empirical resampling of historical values "
            "with kernel-weighted recency."
        ),
    },
    # ---- Deep learning (trained from scratch / on our data) ----
    "deepar": {
        "class": "deep_learning",
        "zero_shot_capable": False,
        "fine_tunable": True,
        "supports_past_covariates": False,
        "univariate_only": False,
        "probabilistic": True,
        "architecture_summary": (
            "Autoregressive LSTM emitting parametric (Student-t/Gaussian) "
            "likelihood per step. AutoGluon only exposes known (future-available) "
            "covariates for DeepAR; past-only covariates like IOB/COB cannot be "
            "used without data leakage."
        ),
    },
    "tft": {
        "class": "deep_learning",
        "zero_shot_capable": False,
        "fine_tunable": True,
        "supports_past_covariates": True,
        "univariate_only": False,
        "probabilistic": True,
        "architecture_summary": (
            "Temporal Fusion Transformer: variable-selection networks + LSTM "
            "encoder/decoder + multi-head interpretable attention + quantile head."
        ),
    },
    "patchtst": {
        "class": "deep_learning",
        "zero_shot_capable": False,
        "fine_tunable": True,
        "supports_past_covariates": False,
        "univariate_only": False,
        "probabilistic": True,
        "architecture_summary": (
            "Patch-tokenised transformer encoder, channel-independent; quantile "
            "(probabilistic) forecasts. AutoGluon only exposes known "
            "(future-available) covariates for PatchTST, so past-only IOB/COB "
            "are dropped."
        ),
    },
    "tide": {
        "class": "deep_learning",
        "zero_shot_capable": False,
        "fine_tunable": True,
        "supports_past_covariates": False,
        "univariate_only": False,
        "probabilistic": False,
        "architecture_summary": (
            "Time-series Dense Encoder: pure MLP encoder-decoder with residual "
            "connections; no attention. Point forecasts. AutoGluon only exposes "
            "known (future-available) covariates for TiDE; past-only covariates "
            "like IOB/COB cannot be used without data leakage."
        ),
    },
    "gbm": {
        "class": "deep_learning",
        "zero_shot_capable": False,
        "fine_tunable": True,
        "supports_past_covariates": False,
        "univariate_only": False,
        "probabilistic": True,
        "architecture_summary": (
            "Gradient-boosted trees over lag features (AutoGluon tabular "
            "forecasting). AutoGluon only exposes known (future-available) "
            "covariates for these models, so past-only IOB/COB are dropped."
        ),
    },
    "cgm_jepa": {
        "class": "deep_learning",
        "zero_shot_capable": False,
        "fine_tunable": True,
        "supports_past_covariates": False,
        "univariate_only": True,
        "probabilistic": False,
        "architecture_summary": (
            "Frozen CGM-JEPA encoder with a trained forecasting head; consumes "
            "glucose only."
        ),
    },
    "tsmixer": {
        "class": "deep_learning",
        "zero_shot_capable": False,
        "fine_tunable": True,
        "supports_past_covariates": True,
        "univariate_only": False,
        "probabilistic": True,
        "architecture_summary": (
            "Time-Series Mixer (all-MLP): stacked temporal/feature mixing blocks "
            "without attention. Darts-backed implementation supports past "
            "covariate channels (e.g., IOB/COB) and quantile forecasts."
        ),
    },
    "timegrad": {
        "class": "deep_learning",
        "zero_shot_capable": False,
        "fine_tunable": True,
        "supports_past_covariates": False,
        "univariate_only": True,
        "probabilistic": True,
        "architecture_summary": (
            "Autoregressive denoising-diffusion RNN: LSTM hidden state conditions "
            "a per-step DDPM that samples next observation. Uses the pts library "
            "directly (not AutoGluon); only BG context is consumed — no covariate "
            "inputs are wired in."
        ),
    },
    # ---- Foundation (pre-trained) ----
    "chronos2": {
        "class": "foundation",
        "zero_shot_capable": True,
        "fine_tunable": True,
        "supports_past_covariates": True,
        "univariate_only": False,
        "probabilistic": True,
        "architecture_summary": (
            "T5 encoder-decoder over quantised value tokens (Chronos-2). "
            "Native past + static covariates; quantile sampling."
        ),
    },
    "moirai": {
        "class": "foundation",
        "zero_shot_capable": True,
        "fine_tunable": True,
        "supports_past_covariates": True,
        "univariate_only": False,
        "probabilistic": True,
        # Moirai's backend is built with ``past_covariate_dim`` channels.
        "covariate_dim_field": "past_covariate_dim",
        "architecture_summary": (
            "Masked encoder transformer with patch embeddings and multi-patch-size "
            "attention; any-variate forecasting."
        ),
    },
    "moirai2": {
        "class": "foundation",
        "zero_shot_capable": True,
        "fine_tunable": True,
        "supports_past_covariates": True,
        "univariate_only": False,
        "probabilistic": True,
        "covariate_dim_field": "past_covariate_dim",
        "architecture_summary": (
            "Moirai 2.0: decoder-only successor to Moirai with the same "
            "past-covariate interface (past_covariate_dim must match the "
            "covariate list)."
        ),
    },
    "toto": {
        "class": "foundation",
        "zero_shot_capable": True,
        "fine_tunable": True,
        "supports_past_covariates": True,
        "univariate_only": False,
        "probabilistic": True,
        "architecture_summary": (
            "Datadog Toto: decoder-only transformer foundation model with "
            "proprietary tokeniser, trained on observability time-series."
        ),
    },
    "timesfm": {
        "class": "foundation",
        "zero_shot_capable": True,
        "fine_tunable": True,
        "supports_past_covariates": False,
        "univariate_only": True,
        "probabilistic": True,
        "architecture_summary": (
            "Google TimesFM: decoder-only transformer with input/output patching; "
            "univariate; quantile head."
        ),
    },
    "timesfm3": {
        "class": "foundation",
        "zero_shot_capable": True,
        "fine_tunable": True,
        "supports_past_covariates": True,
        "univariate_only": False,
        "probabilistic": True,
        "architecture_summary": (
            "Google TimesFM 3: decoder-only transformer with native past "
            "covariates; zero-shot or LoRA fine-tuned; quantile head."
        ),
    },
    "ttm": {
        "class": "foundation",
        "zero_shot_capable": True,
        "fine_tunable": True,
        "supports_past_covariates": True,
        # TTM reads its exogenous channels from ``input_features``.
        "covariate_config_field": "input_features",
        "univariate_only": False,
        "probabilistic": False,
        "architecture_summary": (
            "TinyTimeMixer (IBM): mixer-style channel/patch MLPs (no attention); "
            "very small (~1M params). Point forecasts."
        ),
    },
    "sundial": {
        "class": "foundation",
        "zero_shot_capable": True,
        "fine_tunable": False,
        "supports_past_covariates": False,
        "univariate_only": True,
        "probabilistic": True,
        "architecture_summary": (
            "THUML Sundial: generative diffusion-based transformer foundation model "
            "(ICML 2025). Draws sample paths via autoregressive generation; "
            "quantiles derived from samples. Used zero-shot only in this study."
        ),
    },
    "moment": {
        "class": "foundation",
        "zero_shot_capable": True,
        "fine_tunable": True,
        "supports_past_covariates": True,
        "univariate_only": False,
        "probabilistic": False,
        "architecture_summary": (
            "MOMENT (CMU): masked-reconstruction transformer foundation model "
            "with patch embeddings; channel-independent variant supports past "
            "covariates via concatenation. Point forecasts."
        ),
    },
}


def model_supports_past_covariates(model_name: str) -> bool:
    """Return True if *model_name* can consume past covariate columns.

    Looks up ``MODEL_PROPERTIES`` by exact key first, then by the base model
    name (stripping any ``/variant`` suffix).  Returns ``False`` for unknown
    models so that unrecognised names are treated conservatively.
    """
    if model_name in MODEL_PROPERTIES:
        return MODEL_PROPERTIES[model_name]["supports_past_covariates"]
    base = model_name.split("/")[0]
    if base in MODEL_PROPERTIES:
        return MODEL_PROPERTIES[base]["supports_past_covariates"]
    return False


def read_covariate_cols(run_path: str | Path) -> list[str] | None:
    """Read `cli_args.covariate_cols` from a run's experiment_config.json."""
    cfg_path = Path(run_path) / "experiment_config.json"
    if not cfg_path.exists():
        return None
    try:
        with cfg_path.open() as f:
            cfg = json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        log.warning("Could not read %s: %s", cfg_path, exc)
        return None
    cli = cfg.get("cli_args", {}) or {}
    cols = cli.get("covariate_cols")
    if cols is None:
        # Fall back to model_config.covariate_cols (populated when covariates
        # are specified in the model YAML rather than as CLI args).
        model_cfg = cfg.get("model_config", {}) or {}
        cols = model_cfg.get("covariate_cols")
    if cols is None:
        return []
    if isinstance(cols, list):
        return [str(c) for c in cols]
    return []


_CARB_COVARIATES: frozenset[str] = frozenset({"cob", "carb_availability", "carbs"})
# Insulin-related (beyond plain IOB) covariates that count as IOB-family signal.
_INSULIN_COVARIATES: frozenset[str] = frozenset({"iob", "ia", "insulin_availability"})


def bucket_from_covariates(mode: str, cov_cols: Iterable[str] | None) -> str:
    """Map (mode, covariate_cols) to one of COV_BUCKETS.

    ``mode`` should be the normalised string produced by the summarizer
    (hyphens stripped, lower-cased), e.g. ``"zeroshot"`` or ``"finetuned"``.

    Buckets:
        zero_shot -- model run in zero-shot mode
        iob_cob   -- both insulin (IOB / insulin_availability) and carb signals present
        iob       -- insulin signal only: any of iob, ia, insulin_availability
        bg_only   -- no non-BG covariates (cob-only configurations are not valid
                     and are treated as bg_only with a warning)
    """
    if mode == "zeroshot":
        return "zero_shot"
    cset = {c.lower() for c in (cov_cols or [])}
    # Drop time-feature names that aren't clinical BG covariates
    cset -= {"hour_sin", "hour_cos", "minute_sin", "minute_cos", "day_sin", "day_cos"}
    if not cset:
        return "bg_only"
    has_carb = bool(cset & _CARB_COVARIATES)
    has_insulin = bool(cset & _INSULIN_COVARIATES)
    if has_carb and has_insulin:
        return "iob_cob"
    if has_insulin:
        return "iob"
    if has_carb:
        # COB-only is not a valid configuration; flag and fall back to bg_only
        log.warning(
            "Carb-only covariate set %s — no insulin covariates present. "
            "COB-only is not a valid bucket; bucketing as bg_only.",
            sorted(cset),
        )
        return "bg_only"
    # Unknown covariate set: treat as BG-only and warn
    log.warning("Unrecognised covariate set %s — bucketing as bg_only", sorted(cset))
    return "bg_only"


# Input sets for covariate-controlled comparisons (#179). Unlike the
# cov_bucket, an input set is independent of mode, so zero-shot runs that
# consume covariates are not labelled as glucose-only.
INPUT_SETS: tuple[str, ...] = ("glucose", "iob", "iob_cob", "other")

# Calendar features are allowed in every arm; they are not clinical covariates.
_TIME_FEATURES: frozenset[str] = frozenset(
    {"hour_sin", "hour_cos", "minute_sin", "minute_cos", "day_sin", "day_cos"}
)


def input_set_from_covariates(cov_cols: Iterable[str] | None) -> str:
    """Name the input set of the covariates a model actually consumed.

    ``glucose`` means no clinical covariates; ``iob`` an insulin signal only;
    ``iob_cob`` insulin and carbohydrate signals. Any other combination (for
    example carbohydrates without insulin, or covariates outside the insulin
    and carbohydrate families) is ``other`` so it is never mistaken for a
    matched arm.
    """
    cset = {c.lower() for c in (cov_cols or [])} - _TIME_FEATURES
    if not cset:
        return "glucose"
    unknown = cset - _CARB_COVARIATES - _INSULIN_COVARIATES
    has_carb = bool(cset & _CARB_COVARIATES)
    has_insulin = bool(cset & _INSULIN_COVARIATES)
    if unknown or not has_insulin:
        return "other"
    return "iob_cob" if has_carb else "iob"


def _model_properties(model_name: str) -> dict[str, Any] | None:
    if model_name in MODEL_PROPERTIES:
        return MODEL_PROPERTIES[model_name]
    return MODEL_PROPERTIES.get(model_name.split("/")[0])


def covariate_config_field(model_name: str) -> str | None:
    """Config attribute that lists the covariates *model_name* consumes.

    ``None`` when the model consumes no past covariates.
    """
    props = _model_properties(model_name)
    if not props or not props["supports_past_covariates"]:
        return None
    return str(props.get("covariate_config_field", "covariate_cols"))


def consumed_covariates(model_name: str, config: Any) -> list[str]:
    """Covariates the model is configured to consume (before data filtering).

    A multi-target config (Chronos-2 ``joint_target_cols``) ignores its
    covariate list and instead conditions on the history of its co-targets, so
    those co-targets are what it consumes.
    """
    field = covariate_config_field(model_name)
    if field is None:
        return []
    if getattr(config, "is_multitarget", False):
        target = getattr(config, "target_col", None)
        return [str(c) for c in getattr(config, "joint_target_cols", []) if c != target]
    return [str(c) for c in (getattr(config, field, None) or [])]


def covariate_config_overrides(
    model_name: str, covariates: Iterable[str]
) -> dict[str, Any]:
    """Config values that make *model_name* consume exactly *covariates*.

    Sets the model's own covariate field (``input_features`` for TTM,
    ``covariate_cols`` otherwise) and any channel-count field that must match
    it (Moirai's ``past_covariate_dim``). Empty for models without past
    covariates.
    """
    field = covariate_config_field(model_name)
    if field is None:
        return {}
    cols = [str(c) for c in covariates]
    overrides: dict[str, Any] = {field: cols}
    dim_field = (_model_properties(model_name) or {}).get("covariate_dim_field")
    if dim_field:
        overrides[str(dim_field)] = len(cols)
    return overrides


def trained_covariate_config(
    model_name: str, checkpoint: str | Path
) -> dict[str, Any] | None:
    """Covariate fields of the config *checkpoint* was trained with.

    Read from the checkpoint's own files, because some families load weights
    into a config built from the run's settings and schema defaults, which says
    nothing about training. Looks at ``config.json``, then the config inside
    ``metadata.json`` and ``training_metadata.json``: a TTM checkpoint's
    ``config.json`` is Hugging Face's and has no covariate field.

    Returns ``{}`` for models without past covariates and ``None`` when the
    checkpoint does not record its covariates.
    """
    # Imported here: the model package loads torch, which reports don't need.
    from src.models.base.checkpoint_helpers import (
        checkpoint_bundle_paths,
        read_checkpoint_json,
    )

    field = covariate_config_field(model_name)
    if field is None:
        return {}
    dim_field = (_model_properties(model_name) or {}).get("covariate_dim_field")
    names = [field, "joint_target_cols", *([str(dim_field)] if dim_field else [])]
    paths = checkpoint_bundle_paths(str(checkpoint))
    for path, key in (
        (paths.config_json, None),
        (paths.metadata_json, "config"),
        (paths.training_metadata_json, "config"),
    ):
        if not Path(path).is_file():
            continue
        payload = read_checkpoint_json(path)
        saved: dict[str, Any] = (payload.get(key) or {}) if key else payload
        if field in saved:
            return {name: saved[name] for name in names if name in saved}
    return None


def narrow_to_trained_channels(model_name: str, model: Any) -> None:
    """Make a loaded checkpoint's config list only the covariates it was fitted on.

    TTM's ``input_features`` is a menu: fitting keeps the entries the training
    data had, and records them on the preprocessor saved with the checkpoint.
    Other families' covariate lists are already exact.
    """
    field = covariate_config_field(model_name)
    fitted = getattr(getattr(model, "preprocessor", None), "observable_columns", None)
    if field == "input_features" and fitted is not None:
        setattr(model.config, field, [str(c) for c in fitted])


#: ``input_set`` of a run whose model expects covariates the run does not give
#: it (e.g. a checkpoint trained with IOB evaluated glucose-only). Such a run
#: belongs to no arm, so it is never pooled or paired with one.
MISMATCH_INPUT_SET = "mismatch"


@dataclass(frozen=True)
class CovariateCheck:
    """Requested, configured and effective covariates for one evaluation run.

    The run's arm (``input_set``) follows what the model is *configured* to
    receive. Data coverage is kept separate: a requested covariate that is
    missing or all-NaN in the evaluation data does not move the run to another
    arm. It shows up in ``effective``, in ``data_problems`` and in per-episode
    ``covariates_present``, which the uplift report gates on.

    Attributes:
        requested: Covariates requested for the run (CLI or config).
        consumed: Covariates the model is configured to consume.
        configured: Requested covariates the model is configured to consume;
            what it receives wherever the data has them.
        effective: Configured covariates present (not all-NaN) somewhere in the
            evaluation data.
        input_set: :func:`input_set_from_covariates` of ``configured``, or
            :data:`MISMATCH_INPUT_SET` when the model expects covariates the
            run does not pass.
        config_problems: Why the model's configuration differs from the
            request (unsupported or ignored covariates, checkpoint mismatch).
        data_problems: Requested covariates missing from the evaluation data.
    """

    requested: tuple[str, ...]
    consumed: tuple[str, ...]
    configured: tuple[str, ...]
    effective: tuple[str, ...]
    input_set: str
    config_problems: tuple[str, ...]
    data_problems: tuple[str, ...]

    @property
    def problems(self) -> tuple[str, ...]:
        """Every reason ``effective`` differs from ``requested``."""
        return self.config_problems + self.data_problems

    def record(self) -> dict[str, Any]:
        """The covariate fields every run artifact records (see
        :data:`COVARIATE_RECORD_FIELDS`)."""
        return {
            "requested_covariates": list(self.requested),
            "configured_covariates": list(self.configured),
            "effective_covariates": list(self.effective),
            "input_set": self.input_set,
            "covariate_problems": list(self.problems),
        }


#: Keys of :meth:`CovariateCheck.record`.
COVARIATE_RECORD_FIELDS = (
    "requested_covariates",
    "configured_covariates",
    "effective_covariates",
    "input_set",
    "covariate_problems",
)


def check_covariate_inputs(
    model_name: str,
    config: Any,
    requested: Iterable[str],
    available: Iterable[str],
) -> CovariateCheck:
    """Compare requested covariates with what the model will actually use.

    Args:
        model_name: Model family (``MODEL_PROPERTIES`` key or ``family/variant``).
        config: The model's runtime config (after any checkpoint load).
        requested: Covariates requested for the run.
        available: Columns present with at least one non-NaN value in the
            evaluation data.
    """
    req = [str(c) for c in requested]
    avail = set(available)
    consumed = consumed_covariates(model_name, config)
    configured = [c for c in consumed if c in req]
    effective = [c for c in configured if c in avail]
    config_problems: list[str] = []
    data_problems: list[str] = []
    missing = [c for c in req if c not in avail]
    if missing:
        data_problems.append(f"not present in the evaluation data: {missing}")
    field = covariate_config_field(model_name)
    expects_unrequested = False
    if req and field is None:
        config_problems.append(f"{model_name} does not consume past covariates")
    if field is not None:
        ignored = [c for c in req if c not in consumed]
        if ignored:
            config_problems.append(
                f"requested but not consumed by the model: {ignored}"
            )
        unrequested = [
            c for c in consumed if c not in req and c.lower() not in _TIME_FEATURES
        ]
        if unrequested:
            expects_unrequested = True
            config_problems.append(
                "the model is configured for covariates that were not requested: "
                f"{unrequested}"
            )
    return CovariateCheck(
        requested=tuple(req),
        consumed=tuple(consumed),
        configured=tuple(configured),
        effective=tuple(effective),
        input_set=(
            MISMATCH_INPUT_SET
            if expects_unrequested
            else input_set_from_covariates(configured)
        ),
        config_problems=tuple(config_problems),
        data_problems=tuple(data_problems),
    )


def run_model_label(summary: Any) -> str | None:
    """Model label for a run, distinguishing covariate arms.

    Glucose-only runs, and older runs that predate ``input_set``, keep the bare
    ``model`` name; covariate runs become ``"<model>+<input_set>"`` (for example
    ``tft+iob_cob``), so tables that group by model never pool different arms.
    ``None`` when the summary has no ``model``.
    """
    if not isinstance(summary, dict) or summary.get("model") is None:
        return None
    model = str(summary["model"])
    input_set = summary.get("input_set")
    if input_set is None or input_set == "glucose":
        return model
    return f"{model}+{input_set}"
