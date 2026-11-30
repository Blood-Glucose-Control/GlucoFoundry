# `example` run artifacts

Run outputs for the `example` smoke experiment land here (gitignored). One run
directory per model, plus an aggregated `summary.csv` under the experiment-type
folder:

```
example_forecasting/
    <ctx>ctx_<fh>fh/
        carry_forward/<timestamp>_synthetic_smoke/
            metrics.json
            predictions.csv
        ridge_linear/<timestamp>_synthetic_smoke/
            metrics.json
            predictions.csv
        forecast_comparison.png
    summary.csv
optuna/
    example_ridge_hpo.journal      # written by the Optuna sweep
```

Generate them with `make smoke` (or `python -m experiments.example.run`), and
the sweep artifacts with `make smoke-hpo`. Only this `README.md` is tracked;
everything else under `results/` is scratch.
