# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Nocturnal (midnight-anchored) hypoglycemia forecasting experiment recipe.

Self-contained recipe: evaluation (``eval``), summarization (``summarize``),
episode/holdout analysis, and the CLI entry point (``run_evaluation``).
Registered with the core via :mod:`.register`. Forecast-visualization helpers
for this recipe's post-run scripts live in :mod:`.visualization`.
"""
