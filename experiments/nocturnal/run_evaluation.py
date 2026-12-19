#!/usr/bin/env python3
r"""
Nocturnal Hypoglycemia Evaluation Script.

Evaluates models on the midnight-anchored nocturnal forecasting task — a clinically
meaningful evaluation where context ends at midnight and the model forecasts 6 hours
of overnight blood glucose when hypoglycemia risk is highest.

This is fundamentally different from general sliding-window evaluation, which
measures forecast accuracy across all times of day. These two evaluation modes
produce DIFFERENT RMSE numbers and must never be compared on the same leaderboard.

Usage:
    # Zero-shot:
    python experiments/nocturnal/scripts/evaluation/nocturnal_hypo_eval.py --model chronos2 --dataset brown_2019

    # Fine-tuned with checkpoint:
    python experiments/nocturnal/scripts/evaluation/nocturnal_hypo_eval.py \
        --model chronos2 --dataset tamborlane_2008 \
        --checkpoint trained_models/artifacts/chronos2/.../model.pt

    # Full options:
    python experiments/nocturnal/scripts/evaluation/nocturnal_hypo_eval.py \
        --model chronos2 --dataset brown_2019 \
        --config-dir configs/data/holdout_10pct \
        --context-length 512 --forecast-length 96 \
        --cuda-device 0 --covariate-cols iob

    # Exact commands for past experiments are saved in each run's
    # experiment_config.json under "reproducibility_command".
"""

import argparse
import json
import logging
import os
import shlex
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from experiments.nocturnal.covariates import (
    COVARIATE_RECORD_FIELDS,
    bucket_from_covariates,
    check_covariate_inputs,
    consumed_covariates,
    covariate_config_field,
    covariate_config_overrides,
    model_supports_past_covariates,
    narrow_to_trained_channels,
    trained_covariate_config,
)
from experiments.nocturnal.episodes import (
    SleepEvidenceConfig,
    anchor_label,
    parse_anchor,
)
from experiments.nocturnal.eval import (
    STEPS_PER_HOUR,
    evaluate_nocturnal_forecasting,
    plot_best_worst_episodes,
)
from experiments.nocturnal.storage import (
    write_episode_demographics,
    write_nocturnal_results,
)
from src.data.utils import get_patient_column
from src.data.versioning.dataset_registry import DatasetRegistry
from src.experiments.registry import get_experiment_paths
from src.models.parameters import ParameterCount, count_parameters
from src.utils import get_git_commit_hash, setup_file_logging
from src.workflows.forecasting.modeling import (
    create_model_and_config,
    load_model_config_from_yaml,
)
from src.workflows.runtime.compute import build_compute_block
from src.workflows.runtime.manifest import (
    build_run_manifest,
    utc_now,
    write_run_manifest,
)

# Configure root logger for console output
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def setup_output_directory(
    model_name: str,
    dataset_name: str,
    context_length: int,
    forecast_length: int,
    checkpoint: Optional[str] = None,
    output_dir: Optional[str] = None,
    anchor_lbl: str = "0000",
) -> Path:
    """Create and return output directory path."""
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        mode = "finetuned" if checkpoint else "zeroshot"
        results_root = get_experiment_paths("nocturnal").results
        output_dir = str(
            results_root
            / "nocturnal_forecasting"
            / f"{context_length}ctx_{forecast_length}fh"
            / model_name
            / f"{timestamp}_{dataset_name}_{mode}_a{anchor_lbl}"
        )

    output_path = Path(output_dir)
    output_path = _resolve_output_dir_collision(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def _resolve_output_dir_collision(output_path: Path) -> Path:
    """Avoid overwriting previous eval artifacts.

    If *output_path* already contains nocturnal evaluation outputs, append a
    deterministic ``_rerunNN`` suffix and return the first available path.
    """
    marker_files = (
        "nocturnal_results.json",
        "experiment_config.json",
        "nocturnal_evaluation.log",
    )

    if not output_path.exists():
        return output_path

    if not any((output_path / marker).exists() for marker in marker_files):
        return output_path

    idx = 1
    while True:
        candidate = Path(f"{output_path}_rerun{idx:02d}")
        if not candidate.exists():
            logger.warning(
                "Output directory %s already contains results; writing to %s",
                output_path,
                candidate,
            )
            return candidate
        idx += 1


def save_experiment_config(
    args: argparse.Namespace,
    model_config: Dict[str, Any],
    output_path: Path,
) -> None:
    """Save experiment configuration for reproducibility."""
    config = {
        "evaluation_type": "nocturnal_hypoglycemia",
        "cli_args": vars(args),
        "model_config": model_config,
        "environment": {
            "git_commit": get_git_commit_hash(),
            "python_version": sys.version.split()[0],
            "timestamp": datetime.now().isoformat(),
        },
        "reproducibility_command": shlex.join(sys.argv),
    }

    config_file = output_path / "experiment_config.json"
    with open(config_file, "w") as f:
        json.dump(config, f, indent=2)
    logger.info(f"Experiment config saved to: {config_file}")


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Nocturnal hypoglycemia evaluation (midnight-anchored forecasting)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ttm",
        choices=[
            "sundial",
            "ttm",
            "chronos2",
            "moirai",
            "moment",
            "timegrad",
            "timesfm",
            "tide",
            "toto",
            "naive_baseline",
            "statistical",
            "deepar",
            "patchtst",
            "tft",
            "tsmixer",
            "gbm",
            "moirai2",
            "timesfm3",
        ],
        help="Model type to use for evaluation",
    )
    parser.add_argument(
        "--model-config",
        type=str,
        default=None,
        help="Path to model config YAML file",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="brown_2019",
        help="Dataset name",
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default="configs/data/holdout_10pct",
        help="Holdout config directory",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to fine-tuned checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory",
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=512,
        help="Context window length in steps (default: 512)",
    )
    parser.add_argument(
        "--flop-probe-episodes",
        type=int,
        default=8,
        help=(
            "Re-predict this many episodes under torch's FLOP counter after the "
            "main prediction and record forward FLOPs per episode in the run "
            "manifest (0 disables)."
        ),
    )
    parser.add_argument(
        "--episode-context-length",
        type=int,
        default=None,
        help=(
            "Minimum history (steps) required for an episode to be included. "
            "When larger than --context-length, episodes are selected at this "
            "length (a fixed anchor set) while the model only sees "
            "--context-length steps — enabling apples-to-apples context-ablation "
            "comparisons. Defaults to --context-length."
        ),
    )
    parser.add_argument(
        "--forecast-length",
        type=int,
        default=72,
        help="Forecast horizon in steps (default: 72 = 6 hours)",
    )
    parser.add_argument(
        "--anchor",
        type=str,
        default="00:00",
        help=(
            "Episode anchor: a wall-clock time 'HH:MM' (default 00:00 = midnight) "
            "or 'meal' for meal-relative (announcement-based) anchoring."
        ),
    )
    parser.add_argument(
        "--covariate-cols",
        type=str,
        nargs="*",
        default=None,
        help=(
            "Covariate column names (e.g., iob cob). Pass the flag with no names "
            "for a glucose-only run. Default: the model YAML's covariate list "
            "(covariate_cols, or input_features for TTM); zero-shot runs "
            "otherwise use glucose only, checkpoints the covariates they were "
            "trained with."
        ),
    )
    parser.add_argument(
        "--strict-covariates",
        action="store_true",
        default=False,
        help=(
            "Fail instead of warning when the model is not configured for exactly "
            "the requested covariates (a model that ignores some, or a checkpoint "
            "trained with others). Requested covariates missing or all-NaN in "
            "the evaluation data only warn: the run keeps its arm and records "
            "per-episode coverage for the uplift report to gate on."
        ),
    )
    parser.add_argument(
        "--patients",
        type=str,
        nargs="+",
        default=None,
        help="Subset of patient IDs to evaluate (default: all holdout patients)",
    )
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=1,
        help="CUDA device ID to use (default: 1)",
    )
    parser.add_argument(
        "--probabilistic",
        action="store_true",
        default=False,
        help="Use predict_quantiles() and compute WQL + Brier@3.9 "
        "(model must support probabilistic forecasting)",
    )
    parser.add_argument(
        "--no-dilate",
        action="store_true",
        default=False,
        help="Skip DILATE (Soft-DTW shape) metrics. Useful for large runs "
        "where the O(n_episodes * forecast_length^2) cost is prohibitive.",
    )
    return parser.parse_args()


def resolve_requested_covariates(
    cli_covariates: Optional[list[str]],
    config_dict: Dict[str, Any],
    *,
    has_checkpoint: bool,
    model_name: Optional[str] = None,
) -> Optional[list[str]]:
    """Covariates requested for a run: the CLI, else the model YAML.

    *config_dict* holds only what the YAML sets (no schema defaults), so a YAML
    that omits its covariates counts as not specifying them.
    The YAML field is the one *model_name* reads its covariates from
    (``input_features`` for TTM, ``covariate_cols`` otherwise).
    ``--covariate-cols`` with no names requests a glucose-only run. When
    neither specifies covariates, zero-shot runs use glucose only (``[]``) and
    checkpoints return ``None``: they use what they were trained with, which is
    only known once the checkpoint is loaded.
    """
    if cli_covariates is not None:
        return [str(c) for c in cli_covariates]
    field = (covariate_config_field(model_name) if model_name else None) or (
        "covariate_cols"
    )
    configured = config_dict.get(field)
    if configured is not None:
        return [str(c) for c in configured]
    return None if has_checkpoint else []


def covariate_model_overrides(
    model_name: str,
    requested: Optional[list[str]],
    checkpoint: Optional[str],
) -> Dict[str, Any]:
    """Model config values that fix which covariates the model consumes.

    Zero-shot models are configured for exactly the requested covariates, so
    class defaults (Chronos-2 and TimesFM3 default to ``["iob"]``, TTM to an
    IOB/COB menu) never add covariates the run did not ask for, and Moirai's
    channel count follows the list. A checkpoint keeps the covariates it was
    trained with, whatever the run requests, so that a request for others is
    reported as a mismatch instead of rewriting the trained config.
    """
    if not checkpoint:
        return covariate_config_overrides(model_name, requested or [])
    trained = trained_covariate_config(model_name, checkpoint)
    if trained is None:
        logger.warning(
            "%s does not record the covariates it was trained with; "
            "using the run's model config",
            checkpoint,
        )
        return {}
    return trained


def _safe_int_from_env(name: str) -> Optional[int]:
    value = os.environ.get(name)
    if value is None or value == "":
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _infer_eval_run_id(args: argparse.Namespace, output_path: Path) -> str:
    env_run_id = os.environ.get("RUN_ID")
    if env_run_id:
        return env_run_id
    timestamp = utc_now().strftime("%Y%m%d_%H%M%S")
    return f"{args.model}_{args.dataset}_{timestamp}_{output_path.name}"


def _collect_eval_output_paths(
    output_path: Path,
    checkpoint_path: Optional[str],
    written_results: Optional[Dict[str, Path]],
) -> Dict[str, list[str]]:
    checkpoint_paths = []
    if checkpoint_path:
        checkpoint_paths.append(str(Path(checkpoint_path)))

    prediction_paths: list[str] = []
    if written_results:
        prediction_paths = sorted(str(path) for path in written_results.values())

    plot_suffixes = {".png", ".svg", ".pdf"}
    plot_paths = sorted(
        str(path)
        for path in output_path.rglob("*")
        if path.is_file() and path.suffix.lower() in plot_suffixes
    )

    return {
        "checkpoint_paths": checkpoint_paths,
        "prediction_paths": prediction_paths,
        "plot_paths": plot_paths,
    }


def _summarize_eval_metrics(results: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(results, dict):
        return {}
    summary: Dict[str, Any] = {}
    for key in (
        "overall_rmse",
        "overall_wql",
        "overall_brier",
        "overall_mace",
        "total_episodes",
        "total_patients",
    ):
        value = results.get(key)
        if isinstance(value, (int, float)):
            summary[key] = value
    return summary


def hpo_budget_ref(model_config: Optional[str]) -> Optional[Dict[str, Any]]:
    """Point at the sweep a model config came from, via its export sidecar.

    ``experiments.nocturnal.hpo.export_best`` writes ``<config>.provenance.json``
    next to the YAML; without one the config wasn't selected by a sweep.
    """
    if not model_config:
        return None
    sidecar = Path(model_config).with_suffix(".provenance.json")
    if not sidecar.is_file():
        return None
    try:
        provenance = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Ignoring unreadable %s: %s", sidecar, exc)
        return None
    if not isinstance(provenance, dict):
        return None
    return {
        key: provenance.get(key)
        for key in ("study_name", "storage", "trial_number")
        if key in provenance
    }


def main() -> int:
    args = parse_arguments()
    created_at_utc = utc_now()
    started_at_utc = utc_now()
    status = "failed"
    failure_message: Optional[str] = None
    results: Optional[Dict[str, Any]] = None
    written_results: Optional[Dict[str, Path]] = None
    resolved_config: Dict[str, Any] = {}
    timings: Dict[str, float] = {}
    model: Any = None
    exit_code = 1

    # Set CUDA device to avoid DataParallel issues
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)

    anchor = parse_anchor(args.anchor)
    anchor_lbl = anchor_label(anchor)

    output_path = setup_output_directory(
        args.model,
        args.dataset,
        args.context_length,
        args.forecast_length,
        args.checkpoint,
        args.output_dir,
        anchor_lbl,
    )
    log_file = setup_file_logging(output_path, "nocturnal_evaluation.log")

    # Load config from file if provided
    config_dict: Dict[str, Any] = {}
    explicit_config: Dict[str, Any] = {}
    if args.model_config:
        explicit_config = load_model_config_from_yaml(
            args.model_config, model_type=args.model, explicit_only=True
        )
        # A checkpoint already has a config: only settings the YAML makes may
        # override it, never the schema's defaults.
        config_dict = (
            explicit_config
            if args.checkpoint
            else load_model_config_from_yaml(args.model_config, model_type=args.model)
        )

    try:
        # Prepare model kwargs — pop model_type to avoid collision with the
        # positional argument in create_model_and_config()
        model_kwargs = {
            **config_dict,
            "context_length": args.context_length,
            "forecast_length": args.forecast_length,
        }
        model_kwargs.pop("model_type", None)

        requested_covariates = resolve_requested_covariates(
            args.covariate_cols,
            explicit_config,
            has_checkpoint=bool(args.checkpoint),
            model_name=args.model,
        )
        model_kwargs.update(
            covariate_model_overrides(args.model, requested_covariates, args.checkpoint)
        )

        # Early check: covariate columns were passed for a model that cannot use them.
        # Fail immediately before loading weights to prevent silent data leakage bugs.
        if requested_covariates and not model_supports_past_covariates(args.model):
            logger.error(
                "%s does not support past covariates but --covariate-cols %s was "
                "passed. Remove --covariate-cols or use a model that accepts "
                "past covariates (e.g., chronos2, tft, tsmixer).",
                args.model,
                requested_covariates,
            )
            raise ValueError(
                f"{args.model} does not support past covariates: {requested_covariates}"
            )

        # Initialize model
        logger.info(f"\n--- Initializing {args.model.upper()} ---")
        phase_start = time.perf_counter()
        model, config = create_model_and_config(
            args.model, checkpoint=args.checkpoint, **model_kwargs
        )
        timings["load_seconds"] = time.perf_counter() - phase_start

        if args.checkpoint:
            narrow_to_trained_channels(args.model, model)

        # Early check: ensure model supports probabilistic forecasting if requested
        if args.probabilistic and not model.supports_probabilistic_forecast:
            logger.error(
                "%s does not support probabilistic forecasting. "
                "Remove --probabilistic or use a model that supports it "
                "(e.g., chronos2).",
                args.model,
            )
            raise ValueError("Model does not support probabilistic forecasting")

        context_length = args.context_length
        forecast_length = args.forecast_length
        mode = "Fine-tuned" if args.checkpoint else "Zero-shot"

        # Log configuration (captured by both console and file handlers)
        logger.info("=" * 60)
        logger.info("NOCTURNAL HYPOGLYCEMIA EVALUATION")
        logger.info("=" * 60)
        logger.info(f"Model: {args.model} ({mode})")
        logger.info(f"Dataset: {args.dataset}")
        logger.info(f"Checkpoint: {args.checkpoint}")
        logger.info(
            f"Context: {context_length} steps ({context_length / STEPS_PER_HOUR:.1f} hours)"
        )
        logger.info(
            f"Forecast: {forecast_length} steps ({forecast_length / STEPS_PER_HOUR:.1f} hours)"
        )
        logger.info(f"Output: {output_path}")
        logger.info(f"Log file: {log_file}")

        # Load holdout data
        logger.info("\n--- Loading Holdout Data ---")
        phase_start = time.perf_counter()
        registry = DatasetRegistry(holdout_config_dir=args.config_dir)
        holdout_data = registry.load_holdout_data_only(args.dataset)
        timings["data_load_seconds"] = time.perf_counter() - phase_start

        patient_col = get_patient_column(holdout_data)
        if args.patients:
            requested = set(args.patients)
            available = set(holdout_data[patient_col].unique())
            missing = requested - available
            if missing:
                logger.warning(
                    f"Requested patients not found in holdout data: {sorted(missing)}"
                )
            holdout_data = holdout_data[holdout_data[patient_col].isin(args.patients)]
        patients = holdout_data[patient_col].unique()
        if args.patients:
            logger.info(
                f"Filtered to {len(patients)} of {len(args.patients)} requested patients: {list(patients)}"
            )
        logger.info(f"Evaluating patients: {list(patients)}")
        logger.info(f"Total samples: {len(holdout_data):,}")

        # Checkpoints without an explicit request use the covariates they were
        # trained with: they need the same columns at predict time.
        if requested_covariates is None:
            requested_covariates = consumed_covariates(args.model, config)
            if requested_covariates:
                logger.info(
                    "Using covariates from the checkpoint config: %s",
                    requested_covariates,
                )
        covariate_cols = list(requested_covariates)
        has_data = holdout_data.notna().to_numpy().any(axis=0)
        available_columns = [
            str(c) for c, present in zip(holdout_data.columns, has_data) if present
        ]
        covariate_check = check_covariate_inputs(
            args.model, config, covariate_cols, available_columns
        )
        if covariate_check.problems:
            message = (
                f"Covariates for {args.model}: requested {covariate_cols}, "
                f"configured {list(covariate_check.configured)}, "
                f"effective {list(covariate_check.effective)}; "
                + "; ".join(covariate_check.problems)
            )
            if args.strict_covariates and covariate_check.config_problems:
                raise ValueError(message)
            logger.warning(message)
        logger.info(
            "Covariates: requested %s, configured %s, effective %s (input set: %s)",
            covariate_cols,
            list(covariate_check.configured),
            list(covariate_check.effective),
            covariate_check.input_set,
        )

        # Build resolved config dict once (used in experiment_config.json and results)
        resolved_config = {
            **config_dict,
            "context_length": context_length,
            "forecast_length": forecast_length,
            "covariate_cols": covariate_cols,
            **covariate_check.record(),
        }

        # Save experiment configuration
        save_experiment_config(args, resolved_config, output_path)

        # Run nocturnal evaluation
        logger.info("\n--- Running Nocturnal Evaluation ---")
        phase_start = time.perf_counter()
        results = evaluate_nocturnal_forecasting(
            model=model,
            holdout_data=holdout_data,
            context_length=context_length,
            forecast_length=forecast_length,
            covariate_cols=covariate_cols,
            probabilistic=args.probabilistic,
            compute_dilate=not args.no_dilate,
            episode_context_length=args.episode_context_length,
            anchor=anchor,
            sleep_evidence=SleepEvidenceConfig(),
            flop_probe_episodes=args.flop_probe_episodes,
        )
        # Episodes, prediction and metrics (plus DILATE and the FLOP probe).
        timings["evaluate_seconds"] = time.perf_counter() - phase_start

        # Log overall results
        logger.info("\n")
        logger.info("=" * 60)
        logger.info("OVERALL RESULTS")
        logger.info("=" * 60)
        logger.info(f"Overall RMSE: {results['overall_rmse']:.4f}")
        if "overall_wql" in results:
            logger.info(f"Overall WQL:  {results['overall_wql']:.4f}")
            logger.info(f"Overall Brier@3.9: {results['overall_brier']:.4f}")
            logger.info(f"Overall MACE: {results['overall_mace']:.4f}")
            for lvl in (50, 80, 90, 95):
                key = f"overall_coverage_{lvl}"
                if key in results:
                    logger.info(f"Coverage {lvl}%%: {results[key]:.3f}")
            for lvl in (50, 80, 90, 95):
                key = f"overall_sharpness_{lvl}"
                if key in results:
                    logger.info(f"Sharpness {lvl}%%: {results[key]:.3f}")
        logger.info(f"Total midnight episodes: {results['total_episodes']}")

        # Save results (3-tier storage)
        tier_metadata = {
            "evaluation_type": "nocturnal_hypoglycemia",
            "model": args.model,
            "mode": mode.lower(),
            "checkpoint": args.checkpoint,
            "dataset": args.dataset,
            "anchor": anchor_lbl,
            "timestamp": datetime.now().isoformat(),
            "config": resolved_config,
            "cov_bucket": bucket_from_covariates(
                mode.lower().replace("-", ""), covariate_check.configured
            ),
            **covariate_check.record(),
        }
        written_results = write_nocturnal_results(results, output_path, tier_metadata)
        for tier_name, tier_path in written_results.items():
            logger.info(f"  {tier_name}: {tier_path}")

        # Best-effort sidecar: a demographics failure must not fail the run.
        try:
            static_demo, demo_intervals = registry.get_patient_demographics(
                args.dataset
            )
            write_episode_demographics(
                results["per_episode"], static_demo, demo_intervals, output_path
            )
        except Exception:
            logger.warning("Skipping demographics.parquet", exc_info=True)

        # Generate best/worst episode plots
        logger.info("\n--- Generating Plots ---")
        plot_best_worst_episodes(
            per_episode=results["per_episode"],
            output_path=output_path,
            model_name=args.model,
            dataset_name=args.dataset,
            is_finetuned=bool(args.checkpoint),
        )

        logger.info("\n")
        logger.info("=" * 60)
        logger.info("EVALUATION COMPLETE")
        logger.info("=" * 60)

        status = "success"
        failure_message = None
        exit_code = 0
        return exit_code
    except KeyboardInterrupt:
        status = "interrupted"
        failure_message = "Evaluation interrupted by user."
        logger.info("\n\nEvaluation interrupted by user")
        exit_code = 1
        return exit_code
    except Exception as e:
        status = "failed"
        failure_message = str(e)
        logger.error("Evaluation failed: %s", e)
        logger.exception("Nocturnal evaluation failed")
        exit_code = 1
        return exit_code
    finally:
        ended_at_utc = utc_now()
        # Here, so failed runs record it too, and after any prediction, so
        # lazily loaded pipelines are counted.
        parameter_count: Optional[ParameterCount] = None
        if model is not None:
            parameter_count = count_parameters(model)
            logger.info(
                "Parameters: %s (%s)",
                parameter_count.total,
                parameter_count.reason or parameter_count.method,
            )
        output_paths = _collect_eval_output_paths(
            output_path=output_path,
            checkpoint_path=args.checkpoint,
            written_results=written_results,
        )
        manifest = build_run_manifest(
            run_id=_infer_eval_run_id(args, output_path),
            parent_run_id=os.environ.get("PARENT_RUN_ID"),
            workflow_name="nocturnal_hypo_eval",
            workflow_version="v1",
            created_at_utc=created_at_utc,
            started_at_utc=started_at_utc,
            ended_at_utc=ended_at_utc,
            data_config_paths=[str(Path(args.config_dir) / f"{args.dataset}.yaml")],
            model_config_path=args.model_config,
            experiment_config_path=str(output_path / "experiment_config.json"),
            seed=_safe_int_from_env("SEED"),
            resolved_runtime_config={
                "model": args.model,
                "dataset": args.dataset,
                "config_dir": args.config_dir,
                "context_length": args.context_length,
                "forecast_length": args.forecast_length,
                "anchor": anchor_lbl,
                "patients": args.patients or [],
                "cuda_device": args.cuda_device,
                "probabilistic": args.probabilistic,
                "no_dilate": args.no_dilate,
                "flop_probe_episodes": args.flop_probe_episodes,
                "covariate_cols": resolved_config.get("covariate_cols", []),
                **{key: resolved_config.get(key) for key in COVARIATE_RECORD_FIELDS},
                "strict_covariates": args.strict_covariates,
            },
            artifact_root=str(output_path),
            checkpoint_paths=output_paths["checkpoint_paths"],
            prediction_paths=output_paths["prediction_paths"],
            plot_paths=output_paths["plot_paths"],
            key_metrics=_summarize_eval_metrics(results),
            status=status,
            failure_message=failure_message,
            compute=build_compute_block(
                parameters=parameter_count,
                timings=timings,
                compute_proxy=(results or {}).get("compute_proxy"),
                hpo_budget_ref=hpo_budget_ref(args.model_config),
            ),
        )
        manifest_path = write_run_manifest(output_dir=output_path, manifest=manifest)
        logger.info("Run manifest saved to: %s", manifest_path)


if __name__ == "__main__":
    raise SystemExit(main())
