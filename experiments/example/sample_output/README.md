# Committed sample output

A small, committed snapshot of what `make smoke` produces (seed `0`, default
settings), so the example's results are visible without running anything.
Regenerate with:

```bash
python -m experiments.example.run
```

- `metrics.csv` — the trained `linear` Ridge model vs. the `naive_last`
  baseline, both from the `src/models/baselines` family (lower is better).
- `forecast_comparison.png` — one test window: context history, the actual
  future, and each model's forecast.

Full live run artifacts (per-run `metrics.json`, `predictions.csv`, timestamped
run directories, and the Optuna journal) are written under `../results/` and are
gitignored — only this folder is committed.
