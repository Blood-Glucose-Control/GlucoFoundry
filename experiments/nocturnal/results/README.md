# experiments/nocturnal/results/

Run **output** for the nocturnal-hypoglycemia forecasting experiment lives here
— it is **not** committed. Everything under this directory is gitignored except
this README; experiment runs populate it locally.

Keeping run artifacts out of version control is deliberate: GlucoFoundry ships
reusable **code**, while the artifacts of any given run belong to that run (and
to the experiment fork that produced them).

## Layout

```
results/
  studies/<study>/                 a study run stage by stage
    <stage>/<task>/                the task's record, log and outputs
    tables/<analysis>/*.csv        the final tables
    figures/                       the final figures
  nocturnal_forecasting/           runs of run_evaluation.py on its own
    <context>ctx_<horizon>fh/<model>/<timestamp>_<dataset>_<mode>/
      results_summary.json
      ...
```

## Reproducing

[`experiments/nocturnal/README.md`](../README.md) goes through the study, from
the raw data to the final tables and figures.

For single runs, use `experiments/nocturnal/run_evaluation.py` or the forecasting
workflow with `--experiment nocturnal`, and summarize them with
`experiments/nocturnal/scripts/analysis/summarize_experiments.py`.

Paths resolve through the experiment path contract
(`src.experiments.registry.get_experiment_paths`), so setting
`GLUCOFOUNDRY_ARTIFACTS_ROOT` redirects large artifacts to external/scratch
storage without moving the versioned `configs/`.
