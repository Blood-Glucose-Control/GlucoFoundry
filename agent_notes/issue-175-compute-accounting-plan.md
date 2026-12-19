# #175 — Compute accounting: implementation plan

Status: planned (2026-12-18). Follows #179 PR B, which records the HPO budget
(planned cap, actual trials, elapsed time, hardware). Stacked after the #179
PRs. See [issue-179-covariate-comparison-plan.md](./issue-179-covariate-comparison-plan.md).

## 1. What exists

- Run manifest v2.0 (`src/workflows/runtime/manifest.py:197-264`):
  `duration_seconds`, git, host, Python, CUDA devices, data snapshot hashes,
  `resolved_runtime_config`. No GPU model, parameter count, FLOPs or budget.
  `tests/workflows/runtime/test_manifest.py:24-82` pins the exact field set.
- Manifest reader (#149/#153): `src/workflows/runtime/manifest_reader.py`,
  CLI `src/cli/runs.py`; `SUMMARY_FIELDS` includes `duration_seconds`.
- `BaseTimeSeriesFoundationModel.get_model_info()` counts `self.model`
  parameters (`src/models/base/base_model.py:649-686`), but nothing calls it.
- `hardware.get_gpu_info` exists and is unused by the manifest.
- Nocturnal eval `duration_seconds` covers data loading, evaluation and plots.
- No FLOP counting anywhere; no FLOP library in the dependencies.

## 2. Work

1. **Manifest schema 2.1**: a `compute` block:
   - `n_parameters` and `n_trainable_parameters` (or `null` + `parameter_count_reason`);
   - `compute_proxy`: `{kind, value, method}` (for example forward FLOPs per episode);
   - `timings`: `load_seconds`, `fit_seconds`, `predict_seconds`;
   - `hardware`: GPU model and count;
   - `hpo_budget_ref`: study name and storage, when the config came from a sweep.
   Bump `MANIFEST_SCHEMA_VERSION`, update the field-set test, keep the reader
   tolerant of 2.0 manifests.
2. **Parameter counting** (`src/models/base/` helper + per-family hooks):
   - torch-module families (ttm, sundial, timesfm, timesfm3, toto, moment,
     moirai/moirai2, cgm_jepa): count the module;
   - Chronos-2: the zero-shot pipeline's inner model; fine-tuned via AutoGluon;
   - TSMixer: Darts' inner `.model` after fit;
   - AutoGluon families: through predictor internals, best effort;
   - GBM: trees and leaves; statistical: per-series parameters; naive: 0.
   Never guess: `null` + reason when unavailable.
3. **FLOPs**: `torch.utils.flop_counter.FlopCounterMode` on one forward batch,
   normalised per episode. Training FLOPs only as a documented approximation.
4. **Reporting**: compute columns in `manifest_reader` summaries, `runs` CLI and
   the nocturnal summarizer (which doesn't read `run_manifest.json` today);
   `src/evaluation/compute.py` with a Pareto front (score vs cost) and a plot.
5. **HPO search-space size**: product of choices when finite, otherwise
   "continuous" + dimension count, stored on the study.
6. **Docs**: `experiment-tracking.md` (manifest), `model-benchmarking.md`
   (budget rule and compute tradeoffs).

## 3. Risk points

- Wall-clock time is noisy on a shared machine: record hardware; prefer FLOPs.
- Pretraining compute of foundation models isn't ours: report it separately
  from our fine-tuning and inference compute (don't add it in).
- `FlopCounterMode` misses custom kernels (flash attention): validate against a
  model with a known count, and record the method.
- MoE (moirai2-moe): active vs total parameters. LoRA: trainable vs total.

## 4. Edge cases

- Models with no reachable torch module; CPU-only runs.
- Failed and pruned trials count towards the budget.
- Parallel workers: span vs summed wall-clock.
- Old manifests (2.0) without a compute block must still load.

## 5. Definition of done

- Each benchmarked run records a parameter count (or a reason) and a compute
  proxy with its method.
- Each sweep records its budget and search-space size.
- The benchmark summary can show score vs compute, including a Pareto view.
