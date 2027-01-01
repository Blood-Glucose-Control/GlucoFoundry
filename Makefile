SHELL := /bin/bash
ROOT_DIR := $(shell pwd)
VENVS_DIR := $(ROOT_DIR)/.venvs
# Base branch for the CI Pyright step; forks use BASE_REF=upstream/main.
BASE_REF ?= origin/main

# ─────────────────────────────────────────────────────────────────────────────
# Model-specific test targets
# Most models have their own venv; AutoGluon-backed models share .venvs/autogluon.
# ─────────────────────────────────────────────────────────────────────────────

.PHONY: test-ttm test-sundial test-timesfm test-timesfm3 test-cgm_jepa test-timegrad test-moirai test-darts test-moment test-toto test-autogluon test-chronos2 test-models test lint ci help smoke smoke-hpo

test-ttm:
	$(VENVS_DIR)/ttm/bin/python -m pytest tests/models/ -v -k ttm

test-sundial:
	$(VENVS_DIR)/sundial/bin/python -m pytest tests/models/ -v -k "not ttm and not timesfm and not chronos2"

test-timesfm:
	$(VENVS_DIR)/timesfm/bin/python -m pytest tests/models/ -v -k timesfm

# TimesFM 3.0 is a separate family in its own env (.venvs/timesfm3). The
# TORCH_DISABLE_NATIVE_JIT env var forces the covariate `bmm` path onto standard
# aten kernels on hosts without CUDA/Python build headers for Triton.
test-timesfm3:
	TORCH_DISABLE_NATIVE_JIT=1 $(VENVS_DIR)/timesfm3/bin/python -m pytest tests/models/ -v -k timesfm3

test-cgm_jepa:
	$(VENVS_DIR)/cgm_jepa/bin/python -m pytest tests/models/ -v -k cgm_jepa

# TimeGrad has its own Python 3.11 environment (.venvs/timegrad, pandas 1.5),
# built by `source scripts/setup_model_env.sh timegrad`.
test-timegrad:
	$(VENVS_DIR)/timegrad/bin/python -m pytest tests/models/ -v -k timegrad

# Moirai, Moirai 2 and Moirai-MoE share .venvs/moirai.
test-moirai:
	$(VENVS_DIR)/moirai/bin/python -m pytest tests/models/ -v -k moirai

# TSMixer runs on Darts (.venvs/darts).
test-darts:
	$(VENVS_DIR)/darts/bin/python -m pytest tests/models/ -v -k "darts or tsmixer"

# MOMENT: the test_moment_real_library tests run the real momentfm library and
# download AutonLab/MOMENT-1-small (about 145 MB) from the Hugging Face hub on
# first use. -rs lists every skipped test with its reason: a run in which the
# real-library tests skipped has not tested MOMENT.
test-moment:
	$(VENVS_DIR)/moment/bin/python -m pytest tests/models/ -v -rs -k moment

# Toto has its own environment (.venvs/toto, pandas 2.2.3), built by
# `source scripts/setup_model_env.sh toto`.
test-toto:
	$(VENVS_DIR)/toto/bin/python -m pytest tests/models/ -v -k toto

test-autogluon:
	$(VENVS_DIR)/autogluon/bin/python -m pytest tests/models/ -v -k "chronos2 or autogluon_base or deepar or patchtst or tft or naive_baseline or statistical or gbm or tide"

test-chronos2: test-autogluon

## Run all per-model tests sequentially with their correct venvs
test-models: test-ttm test-sundial test-timesfm test-moment test-autogluon

# ─────────────────────────────────────────────────────────────────────────────
# General tests (main venv — no model-specific deps required)
# ─────────────────────────────────────────────────────────────────────────────

test:
	.venv/bin/python -m pytest tests/ -v --ignore=tests/models

## Run everything: common tests + all model tests
test-all: test test-models

# ─────────────────────────────────────────────────────────────────────────────
# Linting / CI
# ─────────────────────────────────────────────────────────────────────────────

## Run CI's pre-commit hooks except Pyright on all files (hooks may auto-fix files)
lint:
	SKIP=pyright .venv/bin/python -m pre_commit run --all-files

## Run the "You shall not pass" CI sequence locally (forks: make ci BASE_REF=upstream/main)
ci: lint
	.venv/bin/python -m pre_commit run pyright --from-ref $(BASE_REF) --to-ref HEAD
	.venv/bin/python -m pytest tests/ -q --ignore=tests/models

# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility smoke (base venv — no model-specific deps or downloads)
# ─────────────────────────────────────────────────────────────────────────────

## Run the self-contained example experiment end-to-end and write artifacts
smoke:
	.venv/bin/python -m experiments.example.run

## Run the example's Optuna sweep (shared HPO engine) with tiny smoke settings
smoke-hpo:
	.venv/bin/python -m experiments.example.hpo.ridge.study run --n-trials 5 --smoke

help:
	@grep -E '^## ' $(MAKEFILE_LIST) | sed 's/## /  /'
	@echo ""
	@echo "Targets:"
	@echo "  test-ttm       Run TTM tests using .venvs/ttm"
	@echo "  test-sundial   Run Sundial tests using .venvs/sundial"
	@echo "  test-timesfm   Run TimesFM tests using .venvs/timesfm"
	@echo "  test-timesfm3  Run TimesFM 3.0 tests using .venvs/timesfm3"
	@echo "  test-timegrad  Run TimeGrad tests using .venvs/timegrad"
	@echo "  test-moirai    Run Moirai, Moirai 2 and Moirai-MoE tests using .venvs/moirai"
	@echo "  test-darts     Run TSMixer (Darts) tests using .venvs/darts"
	@echo "  test-moment    Run MOMENT tests using .venvs/moment"
	@echo "  test-toto      Run Toto tests using .venvs/toto"
	@echo "  test-autogluon Run AutoGluon-family tests using .venvs/autogluon"
	@echo "  test-chronos2  Alias for test-autogluon (backward compatible)"
	@echo "  test-models    Run all model tests (all venvs)"
	@echo "  test           Run non-model tests (main venv)"
	@echo "  test-all       Run all tests"
	@echo "  lint           Run CI's pre-commit hooks except Pyright (may auto-fix files)"
	@echo "  ci             Run the full CI sequence (BASE_REF=upstream/main for forks)"
	@echo "  smoke          Run the example experiment end-to-end (reproducibility)"
	@echo "  smoke-hpo      Run the example's Optuna sweep (shared HPO engine)"
