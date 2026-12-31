# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""
Nocturnal hypoglycemia evaluation utilities.

Provides midnight-anchored evaluation of glucose forecasting models — the primary
clinical evaluation mode for this project. Context ends at midnight (00:00), and
the model forecasts 6 hours overnight when hypoglycemia risk is highest.

These functions back the nocturnal evaluation entry point
(``experiments/nocturnal/scripts/evaluation/nocturnal_hypo_eval.py`` → ``experiments.nocturnal.run_evaluation``).

Distinct from sliding-window evaluation (general forecast accuracy across all
times of day): these two modes produce different RMSE numbers and must never
be compared on the same leaderboard.
"""

import logging
from datetime import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.nocturnal.episodes import (
    Anchor,
    SleepEvidenceConfig,
    build_overnight_episodes,
    context_state,
)
from src.data.preprocessing.data_splitting import split_multipatient_dataframe
from src.data.preprocessing.gap_handling import DEFAULT_IMPUTATION_THRESHOLD_MINS
from src.data.utils import get_patient_column
from src.evaluation.episode_builders import SAMPLING_INTERVAL_MINUTES
from src.evaluation.metrics import compute_regression_metrics
from src.evaluation.metrics.probabilistic import (
    compute_brier_score,
    compute_coverage,
    compute_coverage_by_step,
    compute_mace,
    compute_sharpness,
    compute_sharpness_by_step,
    compute_wql,
)
from src.evaluation.metrics.shape import DILATE_COLUMNS, compute_dilate_metrics
from src.models.flops import count_torch_flops, forward_flops_proxy

# Constants
STEPS_PER_HOUR = 60 // SAMPLING_INTERVAL_MINUTES
HYPO_THRESHOLD_MMOL = 3.9

logger = logging.getLogger(__name__)


def _covariate_coverage(
    covariate_cols: Optional[List[str]], present: List[str]
) -> Dict[str, float]:
    """Fraction of episodes whose model context has data for each covariate."""
    if not covariate_cols or not present:
        return {}
    sets = [set(p.split(",")) if p else set() for p in present]
    return {c: sum(c in s for s in sets) / len(sets) for c in covariate_cols}


def _probe_forward_flops(
    model: Any,
    panel_df: pd.DataFrame,
    episode_col: str,
    predict_kwargs: Dict[str, Any],
    n_episodes: int,
) -> Optional[Dict[str, Any]]:
    """Forward FLOPs per episode of predicting the first *n_episodes* episodes."""
    episode_ids = list(pd.unique(pd.Series(panel_df[episode_col])))[:n_episodes]
    if not episode_ids:
        return None
    probe = panel_df[panel_df[episode_col].isin(episode_ids).to_numpy()]
    total = count_torch_flops(
        lambda: model.predict_batch(probe, episode_col=episode_col, **predict_kwargs)
    )
    proxy = forward_flops_proxy(total, len(episode_ids))
    if proxy is None:
        logger.info("FLOP probe: no torch operators counted for this model")
    else:
        logger.info("Forward FLOPs per episode: %.3g", proxy["value"])
    return proxy


def evaluate_nocturnal_forecasting(
    model,
    holdout_data: pd.DataFrame,
    context_length: int,
    forecast_length: int,
    target_col: str = "bg_mM",
    covariate_cols: Optional[List[str]] = None,
    interval_mins: int = SAMPLING_INTERVAL_MINUTES,
    probabilistic: bool = False,
    compute_dilate: bool = True,
    episode_context_length: Optional[int] = None,
    anchor: Anchor = time(0, 0),
    sleep_evidence: Optional[SleepEvidenceConfig] = None,
    flop_probe_episodes: int = 0,
    episode_imputation_threshold_mins: int = DEFAULT_IMPUTATION_THRESHOLD_MINS,
) -> Dict[str, Any]:
    """Evaluate model on overnight-anchored nocturnal forecasting task.

    Builds midnight episodes per patient and calls model.predict_batch() to
    forecast all episodes in a single call. When probabilistic=True, passes
    quantile_levels to predict_batch(), extracts the median (0.5 quantile) as
    the point forecast for RMSE, and computes WQL and Brier@3.9 from the full
    quantile distribution.

    Also computes per-episode discontinuity (absolute jump between last context
    BG and first predicted BG) and the glucose state at forecast start
    (``context_last_bg`` and the 30-minute least-squares ``context_roc``, see
    :func:`~experiments.nocturnal.episodes.context_state`).

    Args:
        model: Model implementing predict_batch(panel_df, episode_col).
            Must support probabilistic forecasting (supports_probabilistic_forecast)
            when probabilistic=True.
        holdout_data: Flat DataFrame with all holdout patients.
        context_length: Context window size in steps.
        forecast_length: Forecast horizon in steps.
        target_col: BG column name.
        covariate_cols: Covariate column names (e.g., ["iob"]).
        interval_mins: Sampling interval in minutes.
        probabilistic: If True, pass quantile_levels to predict_batch() and
            compute WQL/Brier alongside RMSE.
        compute_dilate: If False, skip Soft-DTW/DILATE metrics (saves
            O(n_episodes * forecast_length^2) work on large runs).
        flop_probe_episodes: When positive, re-predict the first this-many
            episodes under torch's FLOP counter after the main prediction (so
            stochastic models' forecasts are unaffected) and add
            ``compute_proxy`` (forward FLOPs per episode, or ``None``) to the
            results.
        episode_context_length: When set to a value larger than context_length,
            episodes are built requiring this many steps of history (stricter
            filtering). Each episode's context_df is then trimmed to the last
            context_length rows before model inference. This ensures all context
            ablation configs (e.g., 64/128/256/512) are evaluated on identical
            midnight anchors — only those valid for the maximum context window.
        episode_imputation_threshold_mins: Longest gap in glucose that is filled
            in a night; a night with a longer one is not scored (see
            :func:`~experiments.nocturnal.episodes.build_overnight_episodes`).
            It belongs to the evaluation and not to the model, so that all
            models are scored on the same nights, and is part of the results.
        sleep_evidence: How to tell a quiet night from an awake one. When
            ``None``, ``quiet_night`` is ``None`` for every episode, and the
            sleep-robustness analysis leaves these episodes out.

    Returns:
        Dict with overall_rmse, mean_discontinuity, total_episodes, per_patient,
        per_episode and episode_imputation_threshold_mins. When
        probabilistic=True, also includes overall_wql, overall_brier, and
        quantile_levels.
    """
    patient_col = get_patient_column(holdout_data)
    patient_frames = split_multipatient_dataframe(holdout_data, patient_col)
    patients = list(patient_frames)

    # --- Phase 1: Build episodes for all patients ---
    # Collect episodes and track which patient each belongs to.
    episode_col = "episode_id"
    episode_metadata = []
    context_dfs = []
    nights = too_long = start_gap = 0

    for patient_id in patients:
        patient_df = patient_frames[patient_id]

        # Set DatetimeIndex if not already set
        if not isinstance(patient_df.index, pd.DatetimeIndex):
            time_col = "datetime" if "datetime" in patient_df.columns else None
            if time_col:
                patient_df[time_col] = pd.to_datetime(patient_df[time_col])
                patient_df = patient_df.set_index(time_col).sort_index()
            else:
                logger.warning(
                    "Patient %s: no datetime column or DatetimeIndex, skipping",
                    patient_id,
                )
                continue

        # In multi-target mode, joint_target_cols (e.g. ["bg_mM", "iob"]) must be
        # included as covariates so they appear in context_df for stacking.
        # Known future covariates (e.g. hour_sin, hour_cos) must also be in the
        # context so AutoGluon sees them at predict time.
        effective_covs = list(covariate_cols) if covariate_cols else []
        if hasattr(model, "config"):
            if getattr(model.config, "is_multitarget", False):
                for col in getattr(model.config, "joint_target_cols", []):
                    if col != target_col and col not in effective_covs:
                        effective_covs.append(col)
            for col in getattr(model.config, "known_covariate_cols", []):
                if col not in effective_covs:
                    effective_covs.append(col)
        # Use episode_context_length (if larger) so only anchors valid for the
        # maximum context window are included — fair cross-context comparison.
        _ep_ctx = (
            episode_context_length
            if episode_context_length and episode_context_length > context_length
            else context_length
        )
        episodes, stats = build_overnight_episodes(
            patient_df,
            context_length=_ep_ctx,
            forecast_length=forecast_length,
            target_col=target_col,
            covariate_cols=effective_covs or None,
            interval_mins=interval_mins,
            imputation_threshold_mins=episode_imputation_threshold_mins,
            anchor=anchor,
            sleep_evidence=sleep_evidence,
        )
        nights += stats["total_anchors"]
        too_long += stats["skipped_bg_nan"]
        start_gap += stats["skipped_start_gap"]

        if not episodes:
            logger.info("  Patient %s: no valid midnight episodes", patient_id)
            continue

        for i, ep in enumerate(episodes):
            if len(ep["target_bg"]) < forecast_length:
                continue
            ep_id = f"{patient_id}::ep{i:03d}"
            ctx = ep["context_df"].copy().reset_index(names="datetime")
            # Trim to model's actual context length when episode was built
            # with a longer window for fair multi-context comparison.
            if _ep_ctx > context_length:
                ctx = ctx.iloc[-context_length:].reset_index(drop=True)
            ctx["patient_id"] = patient_id
            ctx[episode_col] = ep_id
            context_dfs.append(ctx)
            # Requested covariates with data in this episode's model context.
            present = [
                c
                for c in (covariate_cols or [])
                if c in ctx.columns and ctx[c].notna().any()
            ]
            episode_metadata.append(
                {
                    "episode_id": ep_id,
                    "patient_id": str(patient_id),
                    "anchor": ep["anchor"],
                    "target_bg": ep["target_bg"],
                    "quiet_night": ep.get("quiet_night"),
                    "covariates_present": ",".join(present),
                }
            )

    logger.info(
        "Left out %d of %d nights: %d with a gap that cannot be filled (limit: %d "
        "minutes), %d without a reading at the forecast start",
        too_long + start_gap,
        nights,
        too_long,
        episode_imputation_threshold_mins,
        start_gap,
    )

    if not episode_metadata:
        logger.warning("No valid midnight episodes found across all patients")
        return {
            "overall_rmse": float("nan"),
            "mean_discontinuity": float("nan"),
            "total_episodes": 0,
            "episode_imputation_threshold_mins": episode_imputation_threshold_mins,
            "per_patient": [],
            "per_episode": [],
        }

    # --- Phase 2: Predict ---
    n_unique_patients = len(set(m["patient_id"] for m in episode_metadata))
    logger.info(
        "Evaluating %d midnight episodes across %d patients",
        len(episode_metadata),
        n_unique_patients,
    )

    panel_df = pd.concat(context_dfs, ignore_index=True)

    if probabilistic:
        quantile_levels = (
            getattr(model.config, "quantile_levels", None)
            or model.DEFAULT_QUANTILE_LEVELS
        )
        # Ensure 0.5 is present so we can extract the median as point forecast.
        if 0.5 not in quantile_levels:
            quantile_levels = sorted(set(quantile_levels) | {0.5})
        median_idx = quantile_levels.index(0.5)

        # Determine which coverage levels (50/80/90/95) the model's quantile
        # range actually supports.  A level L requires bounds at (1-L)/2 and
        # (1+L)/2; if those fall outside [min_q, max_q] the metric would be
        # silently clamped, so we skip it entirely.
        _CANDIDATE_LEVELS = (0.5, 0.80, 0.90, 0.95)
        q_min, q_max = min(quantile_levels), max(quantile_levels)
        supported_levels = []
        for lvl in _CANDIDATE_LEVELS:
            lo, hi = (1.0 - lvl) / 2.0, (1.0 + lvl) / 2.0
            if lo >= q_min - 1e-9 and hi <= q_max + 1e-9:
                supported_levels.append(lvl)
            else:
                logger.info(
                    "Skipping %d%% coverage/sharpness — needs quantiles "
                    "%.4f/%.4f but model range is [%.3f, %.3f]",
                    int(lvl * 100),
                    lo,
                    hi,
                    q_min,
                    q_max,
                )

        logger.info(
            "Probabilistic mode — computing WQL and Brier@%.1f (quantiles: %s)",
            HYPO_THRESHOLD_MMOL,
            quantile_levels,
        )
        predict_kwargs: Dict[str, Any] = {"quantile_levels": quantile_levels}
    else:
        predict_kwargs = {}
    batch_results = model.predict_batch(
        panel_df, episode_col=episode_col, **predict_kwargs
    )
    compute_proxy = (
        _probe_forward_flops(
            model, panel_df, episode_col, predict_kwargs, flop_probe_episodes
        )
        if flop_probe_episodes > 0
        else None
    )

    # Build episode_id -> context-BG lookups for quick access
    ctx_bg_by_id = {
        m[episode_col]: ctx[target_col].values
        for ctx, m in zip(context_dfs, episode_metadata)
        if target_col in ctx.columns
    }

    all_episode_results = []
    patient_episodes: Dict[str, list] = {}
    discontinuities = []

    # Accumulators for Tier 3 raw arrays
    all_q_forecasts: List[np.ndarray] = []  # probabilistic only
    all_predictions: List[
        np.ndarray
    ] = []  # point forecasts (median when probabilistic)
    all_actuals_arrays: List[np.ndarray] = []
    all_episode_ids: List[str] = []

    for ctx_df, meta in zip(context_dfs, episode_metadata):
        ep_id = meta["episode_id"]
        target = np.asarray(meta["target_bg"])
        context_bg = ctx_bg_by_id.get(ep_id)

        raw = batch_results.get(ep_id)
        if raw is None:
            logger.warning("Episode %s: no prediction returned, skipping", ep_id)
            continue
        raw = np.asarray(raw)

        if probabilistic:
            q_forecast = raw[:, : len(target)]
            pred = q_forecast[median_idx]  # median as point forecast
            ep_wql = float(compute_wql(q_forecast, target, quantile_levels))
            ep_brier = float(compute_brier_score(q_forecast, target, quantile_levels))

            ep_prob = {}
            for lvl in supported_levels:
                suffix = str(int(lvl * 100))
                ep_prob[f"coverage_{suffix}"] = float(
                    compute_coverage(q_forecast, target, quantile_levels, level=lvl)
                )
                ep_prob[f"sharpness_{suffix}"] = float(
                    compute_sharpness(q_forecast, quantile_levels, level=lvl)
                )

            all_q_forecasts.append(q_forecast)
        else:
            pred = raw[: len(target)]

        # Accumulate arrays for Tier 3 storage (every episode, all modes)
        all_predictions.append(pred)
        all_actuals_arrays.append(target)
        all_episode_ids.append(ep_id)

        ep_rmse = compute_regression_metrics(pred, target)["rmse"]

        # Shape-aware metrics (DILATE at 3 gamma values → 9 scalars)
        ep_dilate = compute_dilate_metrics(pred, target) if compute_dilate else {}

        # Discontinuity: absolute BG jump at the context-forecast boundary.
        disc = float("nan")
        if context_bg is not None and len(context_bg) > 0 and len(pred) > 0:
            disc = abs(float(context_bg[-1]) - float(pred[0]))
        discontinuities.append(disc)

        context_last_bg, context_roc = context_state(context_bg, interval_mins)

        ep_result = {
            "episode_id": ep_id,
            "patient_id": meta["patient_id"],
            "anchor": meta["anchor"].isoformat(),
            "rmse": ep_rmse,
            "discontinuity": disc,
            "context_last_bg": context_last_bg,
            "context_roc": context_roc,
            "covariates_present": meta["covariates_present"],
            **ep_dilate,
            "pred": pred.tolist(),
            "target_bg": target.tolist(),
            "context_bg": context_bg.tolist() if context_bg is not None else None,
        }
        if probabilistic:
            ep_result["wql"] = ep_wql
            ep_result["brier"] = ep_brier
            ep_result.update(ep_prob)

        # Always written, so that every episodes.parquet has the column: None when
        # the signal was not requested or the night could not be classified (no
        # insulin data).
        qn = meta.get("quiet_night")
        ep_result["quiet_night"] = None if qn is None else bool(qn)

        all_episode_results.append(ep_result)

        pid = meta["patient_id"]
        patient_episodes.setdefault(pid, []).append((pred, target))

    if not all_episode_results:
        logger.warning("All episodes were dropped — no predictions")
        return {
            "overall_rmse": float("nan"),
            "mean_discontinuity": float("nan"),
            "total_episodes": 0,
            "episode_imputation_threshold_mins": episode_imputation_threshold_mins,
            "per_patient": [],
            "per_episode": [],
        }

    # Per-patient aggregate
    all_patient_results = []
    for pid, ep_list in patient_episodes.items():
        preds = np.concatenate([p for p, _ in ep_list])
        targets = np.concatenate([t for _, t in ep_list])
        metrics = compute_regression_metrics(preds, targets)

        patient_result = {
            "patient_id": pid,
            "episodes": len(ep_list),
            **metrics,
        }

        if probabilistic:
            pid_eps = [ep for ep in all_episode_results if ep["patient_id"] == pid]
            patient_result["wql"] = float(np.mean([ep["wql"] for ep in pid_eps]))
            patient_result["brier"] = float(np.mean([ep["brier"] for ep in pid_eps]))

        all_patient_results.append(patient_result)

        log_msg = (
            f"  Patient {pid}: RMSE={metrics['rmse']:.3f}, MAE={metrics['mae']:.3f}"
        )
        if probabilistic:
            log_msg += f", WQL={patient_result['wql']:.4f}, Brier={patient_result['brier']:.4f}"
        log_msg += f" ({len(ep_list)} midnight episodes)"
        logger.info(log_msg)

    # Overall metrics (concatenated predictions, consistent with per-patient)
    all_preds = np.concatenate([ep["pred"] for ep in all_episode_results])
    all_targets = np.concatenate([ep["target_bg"] for ep in all_episode_results])
    overall_rmse = compute_regression_metrics(all_preds, all_targets)["rmse"]

    # Mean discontinuity (ignoring NaN)
    valid_discs = [d for d in discontinuities if not np.isnan(d)]
    mean_disc = float(np.mean(valid_discs)) if valid_discs else float("nan")

    results = {
        "overall_rmse": overall_rmse,
        "mean_discontinuity": mean_disc,
        "total_episodes": len(all_episode_results),
        "episode_imputation_threshold_mins": episode_imputation_threshold_mins,
        "per_patient": all_patient_results,
        "per_episode": all_episode_results,
        # Internal: raw arrays for Tier 3 storage (underscore = not JSON-serializable)
        "_predictions": np.stack(all_predictions),  # (n_eps, fh)
        "_actuals_array": np.stack(all_actuals_arrays),  # (n_eps, fh)
        "_episode_ids": all_episode_ids,
        "covariate_coverage": _covariate_coverage(
            covariate_cols, [ep["covariates_present"] for ep in all_episode_results]
        ),
    }
    if flop_probe_episodes > 0:
        results["compute_proxy"] = compute_proxy

    # Overall DILATE means (computed for all modes — only needs point forecasts)
    if compute_dilate:
        for col in DILATE_COLUMNS:
            vals = [
                ep[col]
                for ep in all_episode_results
                if not np.isnan(ep.get(col, float("nan")))
            ]
            results[f"overall_{col}"] = float(np.mean(vals)) if vals else float("nan")

    log_msg = f"Nocturnal evaluation: {overall_rmse:.4f} RMSE, {mean_disc:.4f} mean discontinuity"
    if probabilistic:
        results["overall_wql"] = float(
            np.mean([ep["wql"] for ep in all_episode_results])
        )
        results["overall_brier"] = float(
            np.mean([ep["brier"] for ep in all_episode_results])
        )
        for lvl in supported_levels:
            suffix = str(int(lvl * 100))
            results[f"overall_coverage_{suffix}"] = float(
                np.mean([ep[f"coverage_{suffix}"] for ep in all_episode_results])
            )
            results[f"overall_sharpness_{suffix}"] = float(
                np.mean([ep[f"sharpness_{suffix}"] for ep in all_episode_results])
            )
        # MACE computed from stacked arrays (all timesteps, all quantiles)
        q_stacked = np.concatenate(all_q_forecasts, axis=1)  # (n_q, total_timesteps)
        actuals_concat = np.concatenate(all_actuals_arrays)  # (total_timesteps,)
        results["overall_mace"] = float(
            compute_mace(q_stacked, actuals_concat, quantile_levels)
        )
        results["quantile_levels"] = quantile_levels
        results["_q_forecasts"] = np.stack(all_q_forecasts)  # (n_eps, n_q, fh)

        # Per-step coverage and sharpness across all episodes (shape: (fh,) each).
        # Stored in Tier 3 for calibration plots; not in summary.csv.
        # Only computed for levels the model's quantile range supports.
        q_batch = results["_q_forecasts"]  # (n_eps, n_q, fh)
        act_batch = results["_actuals_array"]  # (n_eps, fh)
        for lvl in supported_levels:
            suffix = str(int(lvl * 100))
            results[f"_coverage_by_step_{suffix}"] = compute_coverage_by_step(
                q_batch, act_batch, quantile_levels, level=lvl
            )
            results[f"_sharpness_by_step_{suffix}"] = compute_sharpness_by_step(
                q_batch, quantile_levels, level=lvl
            )

        log_msg += (
            f", {results['overall_wql']:.4f} WQL"
            f", {results['overall_brier']:.4f} Brier@{HYPO_THRESHOLD_MMOL}"
            f", {results['overall_mace']:.4f} MACE"
        )
        for lvl in supported_levels:
            suffix = str(int(lvl * 100))
            log_msg += f", cov{suffix}={results[f'overall_coverage_{suffix}']:.3f}"
    log_msg += f" over {len(all_episode_results)} midnight episodes"
    logger.info(log_msg)

    return results


def plot_stage_comparison_auto(
    stage1_per_episode: List[Dict[str, Any]],
    stage2_per_episode: List[Dict[str, Any]],
    stage1_rmse: float,
    stage2_rmse: float,
    output_path: Path,
    model_name: str,
    dataset_name: str,
    patient_id: str,
    context_hours_to_show: int = 3,
) -> None:
    """Generate Stage 1 vs Stage 2 comparison plot.

    Args:
        stage1_per_episode: Episode results from Stage 1 evaluate_nocturnal_forecasting.
        stage2_per_episode: Episode results from Stage 2 evaluate_nocturnal_forecasting.
        stage1_rmse: Overall Stage 1 RMSE.
        stage2_rmse: Overall Stage 2 RMSE.
        output_path: Directory to save plot.
        model_name: Model type string (e.g. "chronos2").
        dataset_name: Dataset name.
        patient_id: Target patient ID.
        context_hours_to_show: Hours of context to display.
    """
    s1_by_anchor = {
        ep["anchor"]: ep for ep in stage1_per_episode if ep.get("context_bg")
    }
    s2_by_anchor = {
        ep["anchor"]: ep for ep in stage2_per_episode if ep.get("context_bg")
    }
    common_anchors = sorted(set(s1_by_anchor.keys()) & set(s2_by_anchor.keys()))

    if not common_anchors:
        logger.warning("No common episodes with context data for comparison plot")
        return

    n_episodes = len(common_anchors)
    ncols = min(4, n_episodes)
    nrows = (n_episodes + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.5 * ncols, 4.5 * nrows), squeeze=False
    )
    axes = axes.flatten()

    context_steps = context_hours_to_show * STEPS_PER_HOUR

    for i, anchor in enumerate(common_anchors):
        if i >= len(axes):
            break
        ax = axes[i]
        s1 = s1_by_anchor[anchor]
        s2 = s2_by_anchor[anchor]

        ctx_full = np.array(s2["context_bg"])
        ctx = ctx_full[-context_steps:] if len(ctx_full) > context_steps else ctx_full
        tgt = np.array(s2["target_bg"])
        pred_s1 = np.array(s1["pred"])
        pred_s2 = np.array(s2["pred"])

        t_ctx = (np.arange(len(ctx)) - len(ctx)) / STEPS_PER_HOUR
        t_pred = np.arange(len(tgt)) / STEPS_PER_HOUR

        ax.plot(t_ctx, ctx, "b-", lw=1.5, label="Context")
        ax.plot(t_pred, tgt, "k-", lw=2, label="Actual")
        ax.plot(
            t_pred,
            pred_s1,
            color="orange",
            lw=1.5,
            ls="--",
            alpha=0.9,
            label=f"S1 ({s1['rmse']:.2f})",
        )
        ax.plot(
            t_pred,
            pred_s2,
            color="#1f77b4",
            lw=2,
            alpha=0.9,
            label=f"S2 ({s2['rmse']:.2f})",
        )

        ax.axvline(0, color="gray", ls=":", lw=1)
        ax.axhline(HYPO_THRESHOLD_MMOL, color="crimson", ls="--", alpha=0.3, lw=1)
        ax.set_ylim(0, 18)
        ax.set_xlabel("Hours from midnight", fontsize=9)
        ax.set_ylabel("BG (mmol/L)", fontsize=9)
        ax.set_title(anchor[:10], fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")

    for j in range(n_episodes, len(axes)):
        axes[j].set_visible(False)

    delta = stage1_rmse - stage2_rmse
    direction = "improvement" if delta > 0 else "regression"
    fig.suptitle(
        f"{model_name.upper()} Stage 1 vs Stage 2 — {patient_id} ({dataset_name})\n"
        f"Population RMSE: {stage1_rmse:.3f}  |  Personalized RMSE: {stage2_rmse:.3f}  |  "
        f"Delta: {abs(delta):.3f} ({direction})",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()

    plot_file = Path(output_path) / "stage_comparison.png"
    plt.savefig(plot_file, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Comparison plot saved to: %s", plot_file)


def plot_best_worst_episodes(
    per_episode: List[Dict[str, Any]],
    output_path: Path,
    model_name: str,
    dataset_name: str,
    is_finetuned: bool,
    n_best: int = 4,
    n_worst: int = 4,
    context_hours_to_show: int = 3,
) -> None:
    """Plot the best and worst RMSE midnight episodes for visual inspection.

    Args:
        per_episode: List of episode result dicts (from evaluate_nocturnal_forecasting).
        output_path: Directory to save plot.
        model_name: Name of the model.
        dataset_name: Name of the dataset.
        is_finetuned: Whether using fine-tuned or zero-shot model.
        n_best: Number of best episodes to plot.
        n_worst: Number of worst episodes to plot.
        context_hours_to_show: Hours of context to display in plot.
    """
    episodes_with_context = [ep for ep in per_episode if ep.get("context_bg")]
    if not episodes_with_context:
        logger.warning("No episodes with context data available for plotting")
        return

    sorted_episodes = sorted(episodes_with_context, key=lambda x: x["rmse"])
    best_episodes = sorted_episodes[:n_best]
    worst_episodes = sorted_episodes[-n_worst:]

    examples = []
    for ep in best_episodes:
        examples.append({"label": "BEST", **ep})
    for ep in worst_episodes:
        examples.append({"label": "WORST", **ep})

    n = len(examples)
    if n == 0:
        return

    ncols = 4
    nrows = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).flatten()

    context_steps_to_show = context_hours_to_show * STEPS_PER_HOUR

    for i, ex in enumerate(examples):
        if i >= len(axes):
            break
        ax = axes[i]
        ctx_full = np.array(ex["context_bg"])
        tgt = np.array(ex["target_bg"])
        pred = np.array(ex["pred"])

        ctx = (
            ctx_full[-context_steps_to_show:]
            if len(ctx_full) > context_steps_to_show
            else ctx_full
        )

        t_ctx = (np.arange(len(ctx)) - len(ctx)) / STEPS_PER_HOUR
        t_pred = np.arange(len(tgt)) / STEPS_PER_HOUR

        ax.plot(t_ctx, ctx, "b-", lw=1.5, label="BG (context)")
        ax.plot(t_pred, tgt, "g-", lw=2, label="BG (actual)")
        ax.plot(t_pred, pred, "r--", lw=2, alpha=0.8, label="BG (forecast)")
        ax.axvline(0, color="gray", ls=":", lw=1.5, label="Midnight")
        ax.axhline(
            HYPO_THRESHOLD_MMOL,
            color="crimson",
            ls="--",
            alpha=0.4,
            lw=1,
            label="Hypo threshold",
        )

        ax.set_ylabel("BG (mmol/L)", fontsize=9)
        ax.set_ylim(0, 18)
        ax.set_xlabel("Hours from midnight", fontsize=9)

        label_color = "green" if ex["label"] == "BEST" else "red"
        ax.set_title(
            f"{ex['label']}: {ex['patient_id']}\nRMSE={ex['rmse']:.2f} mmol/L",
            fontsize=10,
            color=label_color,
        )
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    if n > 0:
        axes[0].legend(fontsize=7, loc="upper right")

    mode_str = "Fine-tuned" if is_finetuned else "Zero-Shot"
    fig.suptitle(
        f"{model_name.upper()} {mode_str} Nocturnal Forecasts - {dataset_name}\n"
        f"Top {n_best} Best and {n_worst} Worst RMSE Episodes",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()

    plot_file = Path(output_path) / "best_worst_forecasts.png"
    plt.savefig(plot_file, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Plot saved to: %s", plot_file)
