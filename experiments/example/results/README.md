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
    summary.csv
```

Generate them with `make smoke` (or `python -m experiments.example.run`). Only
this `README.md` is tracked; everything else under `results/` is scratch.
