# The nocturnal study

Which model forecasts the night best? The study tunes each model, trains it with
its best settings, and scores its forecasts of the 8 hours after midnight on
people and nights it has not seen. It covers 13 models and three public
type 1 diabetes datasets, with and without insulin and carbohydrates as inputs.

This page goes from the raw data to the final tables and figures. The study is a
series of **stages**. You start each one yourself, in this order, when you are
ready for it:

| Stage | What it does | What it leaves for the next stage |
|---|---|---|
| [`prepare`](#1-prepare) | Checks the environments, builds the data caches | Data and environments that work |
| [`tune`](#2-tune) | Searches each model's settings | The trials of each search |
| [`export`](#3-export) | Picks the best trial of each search | One model config per model and input set |
| [`retrain`](#4-retrain) | Trains each model with its best settings | Trained models |
| [`evaluate`](#5-evaluate) | Scores the trained models on the holdout | Forecasts and scores of every night |
| [`analyse`](#6-analyse) | Compares the models | **The final tables and figures** |

The full study takes a long time, perhaps weeks. Nothing has to run in one go:
stop whenever you like and start the same command again.

**Real runs should wait for
[#338](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/338).** It
affects the training data of the `retrain` stage; [see there](#4-retrain).

- [Before you start](#before-you-start)
- [How the commands work](#how-the-commands-work)
- [The stages](#the-stages)
- [The final tables and figures](#the-final-tables-and-figures)
- [The models](#the-models)
- [Your own study](#your-own-study)

## Before you start

You need Linux, an NVIDIA GPU, and Python 3.12 (and 3.11 for TimeGrad).

### Disk

| What | Size |
|---|---|
| Raw data of the three datasets | 1.9 GB |
| Their processed caches | 0.3 GB |
| The five model environments | 4 to 7 GB each, 26 GB together |
| Pretrained weights, in the Hugging Face cache | 2.5 GB |
| Trained models | 10 GB for TimesFM; the others are small (smoke: under 100 MB each) |
| Everything else the study writes | about 10 GB, almost all of it forecasts |

The study writes to `experiments/nocturnal/results/` and
`experiments/nocturnal/trained_models/`. Git ignores both. To keep them on
another disk, set `GLUCOFOUNDRY_ARTIFACTS_ROOT` to a folder there, **the same one
in every shell you use for the study**.

### Install

Everything here is run from the root of the repository, with this environment
active:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e .
```

The models have dependencies that exclude each other, so each family has its own
environment. Build the ones you need. The parentheses keep your shell in the
environment above:

```bash
(source scripts/setup_model_env.sh autogluon)  # naive_baseline, statistical, gbm, deepar, patchtst, tide, tft, chronos2
(source scripts/setup_model_env.sh darts)      # tsmixer
(source scripts/setup_model_env.sh timesfm)    # timesfm
(source scripts/setup_model_env.sh moirai)     # moirai, moirai2
(source scripts/setup_model_env.sh timegrad)   # timegrad
```

The stages pick the right environment for each model. You never have to activate
one.

### Get the data

The datasets are free, but they have to be downloaded by hand: Jaeb asks who you
are and has terms to accept. Follow the download instructions of each:

| Dataset | Goes to |
|---|---|
| [`aleppo_2017`](/src/data/diabetes_datasets/aleppo_2017/README.md) (REPLACE-BG) | `cache/data/aleppo_2017/raw/` |
| [`brown_2019`](/src/data/diabetes_datasets/brown_2019/README.md) (DCLP3) | `cache/data/brown_2019/raw/` |
| [`lynch_2022`](/src/data/diabetes_datasets/lynch_2022/README.md) (IOBP2) | `cache/data/lynch_2022/raw/` |

Which people and nights are held out for the evaluation is fixed in
[`configs/data/holdout_10pct/`](/configs/data/holdout_10pct).

The pretrained weights of TimesFM, Chronos-2, Moirai and Moirai 2 are downloaded
from Hugging Face the first time they are used, so that needs an internet
connection.

### Try the smoke study first

A study is described by a config file. There are two:

- [`nocturnal.yaml`](configs/studies/nocturnal.yaml): the study.
- [`smoke.yaml`](configs/studies/smoke.yaml): a tiny version, with the same
  models and stages. It uses two datasets (Brown 2019 and Lynch 2022), three
  people from each, two trials per search and almost no training. **Its numbers
  mean nothing.** It shows that everything works on your machine, in
  about an hour on one GPU. It needs 6 GB of disk.

Go through this page once with the smoke config, then again with the real one.
The two do not touch each other's files. Setting a variable saves typing:

```bash
STUDY=experiments/nocturnal/configs/studies/smoke.yaml
```

## How the commands work

```bash
python -m experiments.nocturnal.study <stage> --config $STUDY
python -m experiments.nocturnal.study status --config $STUDY
```

A stage consists of **tasks**, such as one search for `tft` with the input set
`iob`. A stage works through its tasks one by one, and skips the finished ones.
At the end it says how many are finished. Its exit code is 0 only if all are.

**`status`** shows where the study stands:

```text
study smoke

stage         tasks     finished      running       failed  interrupted     outdated  not started
prepare          15           15            -            -            -            -            -
tune             19            3            -            -            1            -           15
export           19            -            -            -            -            -           19
retrain          19            -            -            -            -            -           19
evaluate         76            -            -            -            -            -           76
analyse          13            -            -            -            -            -           13

interrupted: tune deepar/glucose (started 2026-12-27T19:03:33+00:00 and was stopped)
    log: .../results/studies/smoke/tune/deepar/glucose/log.txt

next stage: tune
```

| State | What it means | What to do |
|---|---|---|
| finished | Done, and still up to date | Nothing |
| running | A process is working on it | Wait |
| failed | It ended with an error; `status` shows it, and where the log is | Fix the cause, start the stage again |
| interrupted | It was stopped, or the machine went down | Start the stage again |
| outdated | Done, but its settings or its inputs have changed since | Start the stage again to redo it. A search is never redone by itself: [see `tune`](#2-tune) |
| not started | | Start the stage |

**Stop and resume.** Press Ctrl-C, or send the process SIGTERM. To go on, start
the same command again. That is all there is to resuming, for every stage. At
most the task that was running starts from its beginning; a search keeps its
finished trials.

**Long runs.** A stage runs in your shell and ends with it. Start it inside `tmux`,
or in the background with `nohup ... &`, so that it goes on when your connection
drops. A background command is stopped with `kill <pid>`.

**Split the work.** A stage can be limited to some of its tasks:

```bash
python -m experiments.nocturnal.study tune --config $STUDY --model tft --input-set iob --gpu 1
```

| Option | |
|---|---|
| `--model tft chronos2` | Only these models. Every stage but `analyse` |
| `--input-set glucose iob` | Only these input sets. `tune` to `evaluate` |
| `--dataset brown_2019`, `--anchor 0000 meal` | `evaluate`: only these runs |
| `--analysis models figures` | `analyse`: only these |
| `--gpu 1` | The GPU to use (default 0). `-1` is the CPU |
| `--dry-run` | Only say what would run |

Several commands can run at the same time, also for the same stage. A task that
one is working on is skipped by the others. They count it as running when they
end, so look at `status` afterwards to see whether everything is finished.

**Logs.** Each task has a folder,
`experiments/nocturnal/results/studies/<study>/<stage>/<task>/`, with everything
its programs printed in `log.txt`.

**Undo a task.** Delete its folder. It counts as not started, and what was built
on it as outdated.

## The stages

The times below were measured with the smoke study, on one RTX PRO 6000 in a
machine that was doing other work too. Nobody has run the real study yet, so
there are no times for it; each stage says how to work out yours.

### 1. `prepare`

```bash
python -m experiments.nocturnal.study prepare --config $STUDY
```

- **Does:** loads each dataset, which builds its processed cache the first time.
  Imports what the later stages need, in each model's environment.
- **Needs:** the environments and the raw data from above.
- **Writes:** the caches in `cache/data/<dataset>/processed/`, and
  `prepare/data/<dataset>/data.json`: people, rows, and how often glucose,
  insulin on board (IOB) and carbohydrates on board (COB) are known.
- **Worked if:** it ends with `16 finished` (smoke: `15 finished`). Look at the
  `data.json` files: are the numbers of people what you expect?
- **Resume:** start it again.
- **Takes:** 1 to 3 minutes per dataset the first time, under a minute per model.
  No GPU.

You can go on with some models while others have no environment yet. The later
stages say which models they cannot start.

### 2. `tune`

```bash
python -m experiments.nocturnal.study tune --config $STUDY --gpu 0
```

- **Does:** for each model and input set, an Optuna search for the settings with
  the lowest weighted quantile loss (WQL). It uses training data only: part of it
  is kept aside to score the trials. The holdout is not touched
  ([more](/docs/user-guide/benchmarking/model-benchmarking.md#nocturnal-sweeps-selection-without-the-holdout)).
- **Needs:** `prepare`.
- **Writes:** `tune/<model>/<input set>/`, with the trials in `optuna.journal`
  and the search's settings in `sweep.yaml`. The models of the trials are deleted.
- **Worked if:** it ends with every search finished (23; smoke: 19). A search is
  finished when it has all its trials. Failed trials count, so look at how many
  failed: `values` in `record.json` has the numbers. One can fail through unlucky
  settings. If many fail, something is wrong: read `log.txt` before you go on.
- **Resume:** start it again. It continues with the trials that are missing.
- **Takes:** by far the longest. The study has 4,240 trials: 200 for each model
  and input set, 16 for `naive_baseline` and 24 for `statistical`. To see what a
  trial costs, start one search, wait for a few trials, and read their times in
  `log.txt`. Smoke: 1 to 3 minutes per search. While a trial runs, it needs disk
  space for one trained model (see `retrain`).

`--gpu 0 1` puts one worker on each GPU, and both work on the same search. For
two workers on one GPU, repeat it: `--gpu 0 0`.

**If you change the search after it has started** (its settings, the datasets or
the data), the stage refuses to go on, because old and new trials cannot be
compared. Undo the change, give the study another name, or delete the search's
folder to start over.

### 3. `export`

```bash
python -m experiments.nocturnal.study export --config $STUDY
```

- **Does:** takes the best trial of each search and writes it as a model config.
- **Needs:** `tune`, for the models you want to go on with.
- **Writes:** `export/<model>/<input set>/model.yaml`, and
  `model.provenance.json` with the trial it comes from and what the search cost.
- **Worked if:** every search has a `model.yaml`. Its first lines name the trial
  and its score.
- **Resume:** start it again.
- **Takes:** seconds. No GPU.

### 4. `retrain`

```bash
python -m experiments.nocturnal.study retrain --config $STUDY --gpu 0
```

- **Does:** trains each model with its exported config on all training data of
  all datasets together.
- **Needs:** `export`.
- **Writes:** the model in
  `experiments/nocturnal/trained_models/studies/<study>/<model>/<input set>/`.
- **Worked if:** every model is finished (23; smoke: 19).
- **Resume:** start it again. Finished models are skipped; a model that was
  stopped is trained from its beginning, in a new folder next to the old one.
  You can delete the old one.
- **Takes:** about as long as one trial of the same model, or longer, because it
  uses more data. Smoke: 1 to 3 minutes per model. Disk, in the smoke study:
  under 100 MB per model, but 5 GB for TimesFM. Trained for longer, TimesFM takes
  10 GB, because it keeps its last three checkpoints.

> **Wait for [#338](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/338)
> before you run this for real.** Before it trains, this stage fills every gap in
> the glucose data with a straight line, however long the gap is, even from the
> last reading of one person to the first of the next. The `tune` stage does not
> do that. So the settings are chosen on data with gaps, and the model is then
> trained on invented glucose. Glucose is missing in 8% of the training rows of
> Brown 2019 and in 21% of Lynch 2022, mostly in gaps of more than 3 hours.
> `tune` and `evaluate` are not affected. Once #338 is fixed, only this stage and
> the ones after it have to be run again.
>
> A second, smaller problem is
> [#339](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/339): in
> fine-tuning, a training example can run across a gap in time. It affects Moirai
> on every dataset and TimesFM on Aleppo 2017, in `tune` as well as here.

### 5. `evaluate`

```bash
python -m experiments.nocturnal.study evaluate --config $STUDY --gpu 0
```

- **Does:** lets each trained model forecast the nights of the holdout, for each
  dataset, and scores them. Then it does the same with nights that start at
  another time: at 22:00 to 01:00, and (`meal`) so that they end half an hour
  before breakfast. That shows whether the choice of midnight matters. Every model
  gets the same nights.
- **Needs:** `retrain`.
- **Writes:** one folder per run,
  `evaluate/<model>/<input set>/<dataset>/<start>/run_*/`, with the forecasts
  (`forecasts.npz`), the scores of each night (`episodes.parquet`) and a summary
  (`results_summary.json`).
- **Worked if:** all runs are finished (552; smoke: 76).
- **Resume:** start it again. A run that was stopped is done again from its
  beginning.
- **Takes:** smoke: about half a minute per run. A single run on the full holdout
  took 2 minutes for Brown 2019 and 8 for Aleppo 2017, the largest, with TFT. So
  count on one to three days for all 552 runs, and more for TimeGrad, which draws
  many samples step by step. Disk: about 15 MB per run.

The runs that start at midnight come first, for all models. They are enough for
every table and figure but `anchors`, so you can already analyse them. To do only
those:

```bash
python -m experiments.nocturnal.study evaluate --config $STUDY --anchor 0000
```

`meal` needs to know when people ate, in grams of carbohydrate. Of the three
datasets only Aleppo 2017 has that. For the other two these runs finish without a
single night, and the analyses leave them out.

### 6. `analyse`

```bash
python -m experiments.nocturnal.study analyse --config $STUDY
```

- **Does:** compares the models, and writes the final tables and figures.
- **Needs:** the midnight runs of **all** models from `evaluate`. The `anchors`
  table and figure need all runs. To go on without a model, take it out of the
  config.
- **Writes:** `tables/<analysis>/*.csv` and `figures/`, both in
  `experiments/nocturnal/results/studies/<study>/`.
- **Worked if:** it ends with `13 finished`: eight analyses and five figures.
  Every analysis also writes a `notes.json`; read it for what was left out and
  why. A figure without data is not drawn, and its log says so.
- **Resume:** start it again.
- **Takes:** a minute for the smoke study, some minutes for the real one. No GPU.

## The final tables and figures

All of them come from the `analyse` stage. `<metric>` is `wql` (weighted quantile
loss: how good the whole forecast distribution is) or `rmse` (how good the point
forecast is), both in mmol/L, lower is better. Intervals are 95% bootstrap
intervals over people, not nights.

| In `tables/` | Answers | Tables |
|---|---|---|
| `leaderboard/` | How does each model score on every metric, how large is it, and how long does it take? | `leaderboard` |
| `models/` | Which models are better than others? | `<metric>_by_model`, `<metric>_vs_reference`, `<metric>_ranks` |
| `covariates/` | What do insulin and carbohydrates as inputs change? | `uplift`, `glucose_means`, `skipped` |
| `errors/` | When do the forecasts fail: which glucose range, trend, hour, people? | `by_regime`, `failure_modes`, `systematic_failures`, `by_cohort`, `cohort_comparisons`, `cohort_summary`, `metadata_coverage`, `by_patient`, `patient_consistency`, `skipped` |
| `alarms/` | How well would the forecasts warn of hypoglycemia? | `alarms`, `by_cohort`, `by_patient`, `point_vs_risk` |
| `risk/` | Does the ranking depend on how a night's risk is summed up? | `by_aggregation`, `ranking_stability`, `summary` |
| `sleep/` | Does it depend on nights with signs of being awake? | `<metric>_by_subset`, `<metric>_summary` |
| `anchors/` | Does it depend on when the night starts? | `<metric>_by_anchor`, `<metric>_ranking_stability`, `<metric>_summary` |

| In `figures/` (PNG and PDF) | Shows | Drawn from |
|---|---|---|
| `scores` | WQL of every model | `models/wql_by_model` |
| `covariates` | WQL saved by the extra inputs | `covariates/uplift` |
| `lead_time` | Error in each hour of the night | `errors/by_regime` |
| `calibration` | How often the glucose is inside the 80% interval | `leaderboard/leaderboard` |
| `anchors` | WQL by the start of the night | `anchors/wql_by_anchor` |

The columns and the methods are explained in
[Statistical analysis](/docs/user-guide/benchmarking/statistical-analysis.md).

- **Do not publish** `errors/by_patient`, `errors/patient_consistency` and
  `alarms/by_patient`, nor anything from the other stages' folders without
  looking: they hold data of single participants. The terms of the datasets apply.
- `errors/cohort_comparisons` is empty. It needs a choice of reference groups,
  which the study does not make; see the page above.
- Brown 2019 has no carbohydrate data. `covariates/skipped` lists its `iob_cob`
  runs as `low_coverage`.
- In the smoke study some tables and figures have little or nothing to show.

## The models

| Model | Input sets | Notes |
|---|---|---|
| `naive_baseline` | glucose | What the others are compared with |
| `statistical`, `gbm`, `deepar`, `patchtst`, `tide`, `timegrad` | glucose | |
| `timesfm` | glucose | Pretrained, fine-tuned here |
| `tft`, `tsmixer` | glucose, iob, iob_cob | |
| `chronos2`, `moirai`, `moirai2` | glucose, iob, iob_cob | Pretrained, fine-tuned here |

`iob` adds insulin on board, `iob_cob` insulin and carbohydrates on board. A
model that has only `glucose` cannot use past insulin and carbohydrates.

**Not every model works yet:**

- **`moirai` and `moirai2`** fail in `prepare`, because their environment cannot
  read the data (`buffer source array is read-only`).
  [#306](https://github.com/Blood-Glucose-Control/GlucoFoundry/pull/306) fixes
  that. `moirai2` also needs `peft`, which
  [#308](https://github.com/Blood-Glucose-Control/GlucoFoundry/pull/308) adds to
  its environment.
- **`timegrad`** runs, but its environment cannot be built with the command above
  until [#321](https://github.com/Blood-Glucose-Control/GlucoFoundry/pull/321) is
  merged.

Until then, take them out of the `models` of your config: `analyse` waits for
every model in it.

**Left out:** TTM, Sundial, Toto, MOMENT and TimesFM 3 have no search for this
study. They can be added with fixed settings (`tune: false` and `settings`).

## Your own study

Copy `nocturnal.yaml`, give the copy another `name`, and change it. The name
decides where the outputs go, so two studies never mix. What each setting means
is in [`study/config.py`](study/config.py). Loading the file checks it: a model,
an input set or a setting that does not exist is an error before anything runs.

If you change a config after work has started, `status` shows what is outdated,
and the stages redo only that.

The stages use commands that also work on their own, for example to evaluate one
model by hand:

| Stage | Command |
|---|---|
| `tune` | `python -m experiments.nocturnal.hpo.<model>.study` |
| `export` | `python -m experiments.nocturnal.hpo.export_best` |
| `retrain` | `python -m src.workflows.forecasting.pipeline` |
| `evaluate` | `python -m experiments.nocturnal.run_evaluation` |
| `analyse` | `python -m experiments.nocturnal.analyse`, `python -m experiments.nocturnal.figures` |

How the stages and the record keeping work is described in
[Research workflows](/docs/architecture/workflows.md#4-a-whole-study-stage-by-stage).
