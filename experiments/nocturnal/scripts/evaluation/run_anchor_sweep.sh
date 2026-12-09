#!/usr/bin/env bash
# Nocturnal episode-anchor sensitivity sweep.
#
# Evaluates one model/dataset at each overnight wall-clock anchor (22:00-01:00
# every 30 minutes) plus the meal-relative ("announcement-based") anchor, one run
# per anchor. Results are tagged by anchor in each run's results_summary.json and
# run directory, ready for the cross-anchor robustness report.
#
# Usage:
#   experiments/nocturnal/scripts/evaluation/run_anchor_sweep.sh \
#       --model ttm --dataset brown_2019 [extra eval args...]
#
# Any extra arguments are forwarded unchanged to the evaluation CLI.
set -euo pipefail

ANCHORS=("22:00" "22:30" "23:00" "23:30" "00:00" "00:30" "01:00" "meal")
EVAL="experiments/nocturnal/scripts/evaluation/nocturnal_hypo_eval.py"

for anchor in "${ANCHORS[@]}"; do
  echo "=================================================================="
  echo "=== anchor: ${anchor}"
  echo "=================================================================="
  python "${EVAL}" --anchor "${anchor}" "$@"
done
