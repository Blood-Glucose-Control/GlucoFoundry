# `example` run artifacts

Run outputs for the `example` smoke experiment land here (gitignored):

```
example_forecasting/<ctx>ctx_<fh>fh/carry_forward/<timestamp>_synthetic_smoke/
    metrics.json
    predictions.csv
summary.csv
```

Generate them with `make smoke` (or `python -m experiments.example.run`). Only
this `README.md` is tracked; everything else under `results/` is scratch.
