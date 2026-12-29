# Design: one gap rule for all model training (#338, #339)

Written 2026-12-27, revised 2026-12-29 at `main` `f9c0203a`. Status: approved 2026-12-29.
Plan for the first pull request: `issue-338-339-training-plan.md`.

**Confirmed:** one shared step inside `fit()`; the 45-minute limit in evaluation; skipping episodes
where a gap spans the forecast start; scoring filled gaps that lie inside the forecast; training on all the data
by default (TTM, TimesFM 3, MOMENT); the same held-out participants for every model, with the share set per experiment;
deleting Aleppo's day-removal rule.

## Why

Each model family prepares its own training windows. Nothing makes them agree on
missing glucose, on time jumps, or on which rows belong to one person. So:

- the forecasting workflow fills every gap with a straight line, across participants too (#338);
- the nocturnal sweep skips that step, so models are tuned on one version of the data and trained on another;
- Moirai and MOMENT drop empty rows, then treat the rest as continuous (#339);
- TimesFM, TimesFM 3, TTM, Toto, TimeGrad and CGM-JEPA run windows across Aleppo's removed days (#339);
- CGM-JEPA joins all participants into one series, because it separates only by `episode_id`, which training data does not have;
- in some evaluation episodes, models see the future: a gap that spans the forecast start is filled from a reading after it;
- by default, TTM, TimesFM 3 and MOMENT train on a few percent of the data, and the others on nearly all of it.

The last three are in neither issue.

## Goals

- A training window holds one participant, consecutive 5-minute steps, and no filled gap above the limit. This is true for every model, on every dataset.
- All models in a study train on the same data and stop on the same held-out participants. Only a model's context length changes which stretches are long enough.
- Tuning and training give a model the same glucose and configured covariates.
- No scored forecast uses glucose from after its start.
- The gap rule is a setting with one value per study.
- A new model gets this without its author doing anything.

## Non-goals

- Training on long gaps with a mask. It would give 1.4 to 1.7 times more windows if up to 25% may be missing, but not every model supports it. It can be added later as an option.
- Missing covariates (#265, #343) and duplicate Aleppo doses (#331).
- MetaboNet's own data preparation. Most of its sweeps segment the data themselves, at 30 minutes, and keep doing so. Its Moirai sweeps are the exception, see section 4.
- Old checkpoints and results. All of them are trial runs.

**It has failed if** a model can still opt out, or cut windows from raw rows, without a test failing.

## Approaches

1. **Patch each model.** Smallest change, but the next model can repeat the mistake.
2. **One shared step inside `fit()`. Chosen.** Workflow and sweep both call `fit()`, so they cannot differ.
3. **Keep gaps and mask them.** More windows, but models would train on different data.

## The path from raw data to a score

| | Step | Where | Today |
|---|---|---|---|
| 1 | An empty row every 5 minutes, from a participant's first reading to the last | dataset loader | done |
| 2 | Put the data in those rows, combining what falls in the same 5 minutes | dataset loader | done, rule below |
| 3 | A row without a reading stays blank | dataset loader | done, except Aleppo's removed days |
| 4 | Fill a gap of up to 45 minutes with a straight line | shared step in `fit()` | differs by model |
| 5 | Split at longer gaps, one `series_id` per stretch | shared step in `fit()` | differs by model |
| 6 | Hold out participants for early stopping | shared step in `fit()` | differs by model |
| 7 | Evaluation: the same 45 minutes; skip an episode where a gap spans the forecast start | episode builder | 55 minutes, no skipping |

**Why steps 1 to 3 are in the loader.** They depend on how each source records its data, they do not
depend on the model or the study, and the result is cached.

**Why steps 4 to 6 are in `fit()`.** The limit is a study setting, so it cannot be baked into the
cache, and `fit()` is the one place that the workflow and the sweep both go through. That is also why loaders
get no `series_id` column: where a record is split depends on the limit.

**Why step 7 is separate.** Evaluation does not call `fit()`, and zero-shot models never do.
Both use the same gap-filling function.

**The rule in step 2** depends on the column (`src/data/preprocessing/sampling.py`):

| Column | Rows in the same 5 minutes are |
|---|---|
| glucose, heart rate | averaged |
| carbohydrates, insulin doses, steps, calories | added up, so that no dose or meal is lost |
| basal rate | the last one, because it stays in effect |
| anything else | the first one |

Most loaders assign a reading to the nearest 5-minute mark. Brown and CGMacros round down. Lynch keeps the
last glucose reading instead of the average. That affects 0.44% of its steps, by 2.5 mg/dL on average;
section 7 fixes it.

## Decided

### 1. The shared step

`fit()` in `src/models/base/base_model.py` takes one thing: a participant table with
`patient_id`, time and glucose. It turns the table into two lists of `TrainingSeries`,
one to learn from and one for early stopping, and hands those to the model.

| `TrainingSeries` field | Meaning |
|---|---|
| `series_id` | one per stretch, for libraries that need an id. Always set, also when a participant has a single stretch |
| `patient_id` | whose stretch it is; several stretches share it |
| `frame` | consecutive steps, glucose never missing, other columns as the loader gave them |

For each participant, in `src/data/preprocessing/gap_handling.py`:

1. Put the rows on the full grid (`interval_mins`). A removed row and a row without glucose are now the same thing.
2. Fill a gap in glucose if the whole gap is within the limit. Never fill at the start or end of the record.
3. Split at every longer gap.
4. Drop stretches shorter than the model needs: context plus forecast, unless the model says otherwise (`naive_baseline` needs only the forecast and one reading, Toto needs whole patches of 64 steps).

Errors, not guesses: a missing `patient_id`, infinite glucose, two rows at one time, a time off the grid, or no stretch long enough. No cached dataset has duplicate or off-grid times today.

The interval always comes from the config. Today it is guessed per participant, so the
one Lynch participant on a 10-minute grid is trained as if on 5 minutes.

Other inputs to `fit()` go: dicts of participants, episode lists, ready-made arrays and
GluonTS datasets. Only tests use them. TTM already refuses dicts (#314).

**A gap at the forecast start, in training.** Evaluation skips these (section 6). Training keeps them: AutoGluon,
Darts, TimeGrad and Toto choose their own windows inside a series, so the rule could not
hold for every model. The last context step is a filled value in 0.3% of possible training windows for Brown, 1.1% for
Aleppo, 3.4% for Shah and 4.1% for Lynch. The sweep's validation score uses the episode builder, so it does skip them.

### 2. Settings

These move to the base `ModelConfig` and its YAML schema. The per-model copies are deleted.

| Setting | Default | Meaning |
|---|---|---|
| `imputation_threshold_mins` | 45 | longest gap to fill; 0 fills nothing |
| `imputation_method` | `linear` | the only method for now; anything else is an error |
| `min_segment_length` | what the model needs | shortest stretch to keep |
| `early_stopping_participants` | 0.1 | share of participants held out while training, section 3; 0 holds out nobody |
| `early_stopping_seed` | 42 | which participants those are |

They sit on the model config because that is what `fit()` can read, but the gap limit and the two early-stopping settings
belong to the experiment. The nocturnal sweep gets each of them once, under `data`, and passes the same value to every
model; the gap limit also goes to evaluation. A model's own config or search space that sets one of them is an error in a study.
The study config in #345 should then hold them for all stages.

### 3. What is the same for every model, and what is not

**The same: the data.** Which rows a model may learn from is part of the study, so it is decided once, in `fit()`.

| | Today | After |
|---|---|---|
| Filled gaps | none, up to 45 minutes, or any length, by model and path | up to the study's limit |
| Long gaps | split, joined up, or kept as missing | split |
| Two participants in one window | possible in CGM-JEPA | never |
| Held out for early stopping | each model has its own rule, below | the same participants |
| Share of the training data used | about 2% to 100% | 100% |

**Different: the recipe.** These belong to the model. Making them equal would mean not using the model as designed.

- context length;
- how windows are drawn from a series: at random (AutoGluon, TimeGrad), or at a fixed stride (the others);
- number of steps or epochs, learning rate and batch size, which the sweep tunes;
- scaling of the inputs;
- whether it takes covariates, and how it marks missing ones.

**Participants held out while training.** Data is held out at three levels. Only the third changes here.

| Level | Question it answers | Who, today | Aleppo, 226 participants |
|---|---|---|---|
| Holdout | how good is the final model? | 10% of participants, and the last 10% of everyone else's record (`configs/data/holdout_10pct`) | 22 |
| Sweep validation | which hyperparameters are best? | the same two shares, of what is left (`data.validation`) | about 20 of the other 204 |
| Early stopping | when does this training run stop, and which weights does it keep? | **a different rule in each model** | about 18 of the other 184 |

After the sweep, the final model trains on all 204: about 20 for early stopping and 184 to learn from.

The third level today:

| Model | Held out while training |
|---|---|
| AutoGluon family, TiDE | the last forecast window of each series |
| Chronos-2 | the same, unless the caller passes validation data |
| TimesFM | 20% of participants |
| CGM-JEPA | 20% of episodes; nothing in a normal training table |
| TimesFM 3 | 20% of windows, at random |
| MOMENT | 20% of windows at random, and another 10% it never uses |
| TTM | 5% of each participant by time, and another 5% for a test |
| Toto | about the last 10% of each series |
| Moirai, TimeGrad, Darts, Ridge | nothing |

Random windows overlap: two neighbouring MOMENT windows share 512 of 608 steps. So its validation
loss is measured on glucose it trained on, and it cannot show overfitting.

The shared step holds out a share of the participants, chosen by a seed. Both are experiment settings (section 2), with one in ten
as the default and at least one participant. Every model gets the same ones. Models that do not use them, such as Moirai, leave
them out of training too, so all models learn from the same people. The settings `split_config` (TTM, MOMENT, Moirai),
`val_patient_ratio` (TimesFM) and `val_fraction` (TimesFM 3, CGM-JEPA) are deleted.

With the share at 0, or a fit on a single participant, nobody is held out. Models then train for their full number of steps
or epochs; AutoGluon falls back to the last window of each series.

**Caps on training windows.** With 512 steps of context, 96 of forecast and each dataset on its own:

| Model | Default today | What that reaches |
|---|---|---|
| TTM | `fewshot_percent` 5 | the last 5% or so of each participant |
| TimesFM 3 | `max_train_windows` 2,048, the first ones it finds | the first 6 of 226 Aleppo participants, 5 of 168 Brown, 15 of 343 Lynch |
| MOMENT | the same 2,048; 4,096 in the nocturnal config | the same 6, 5 and 15; with 4,096: 12, 11 and 33 |

All three use everything by default: TTM at 100%, the other two with no cap, as in CGM-JEPA. The 4,096 goes from
MOMENT's nocturnal config. If a study does set a cap, windows are drawn at random from all participants.
These models then see 10 to 50 times more windows per epoch, so training takes longer.

### 4. What changes in each model

Each model loses its own copy of the data rules and reads the shared series instead.

| Model | Removed | Kept |
|---|---|---|
| AutoGluon family, Chronos-2, TiDE | own call to the segmenter | the library's window sampling. It gets the early-stopping series as `tuning_data` |
| Darts (TSMixer) | own segmenter call, second split on time gaps | the library's window sampling |
| TimesFM | own segmenter call, own participant split | stride and mid-training evaluation |
| TimesFM 3 | grouping of rows, random validation windows, cap | stride |
| Moirai, Moirai 2 | dropping rows without glucose | window length and stride |
| MOMENT | dropping rows without glucose or covariates, random validation windows, cap | rolling windows, which it always uses at 96 steps. A missing covariate takes the last value, then 0, as in AutoGluon and Darts. `predict()` stops using the training step |
| CGM-JEPA | the single joined series | stride |
| TimeGrad | grouping of rows | the library's window sampling |
| Toto | the library's data module. It validates on the end of every series, drops short ones, and draws about one window from each series for the whole training | the library's model inputs. Windows are cut at a fixed stride, and training by steps validates 20 times |
| Ridge baseline | grouping of rows | stride |
| TTM | the library's split of each participant, which pads short series with zeros | the library's dataset class, once per list of series. TTM trains for all its epochs, so the held-out participants only score the trained model |

MetaboNet's two Moirai sweeps also call `fit()`, after dropping empty rows themselves
(`experiments/metabonet_2026/hpo/moirai/objective.py:183`). Remove that and pass their study's 30 minutes.

### 5. The workflow

`step3_load_training_data` stops filling. This covers glucose, heart rate, steps and calories.
It still reports missing values and drops constant columns.

`imputation.py` then has no callers and is deleted, with the `sktime` dependency.

### 6. Evaluation

`build_overnight_episodes` takes minutes instead of steps, with the same 45-minute default
(today 11 steps, 55 minutes). The limit is saved with the results. It belongs to the evaluation, not to
the model, so all models are scored on the same episodes.

**A gap that spans the forecast start.** Its filled values lean towards a reading the model should not have. The
episode is skipped: the last context step must be a real reading. A gap that ends earlier in the context gives
nothing away, because both of its ends are in the past.

**A gap inside the forecast.** It is filled up to the same limit and scored like a reading. Glucose moving in a straight line
between two readings at most 45 minutes apart is a reasonable assumption, and the model never sees those values.
This is how it works today. It touches 7% of Brown's episodes, 19% of Aleppo's, 48% of Shah's and 54% of Lynch's, and
0.3% to 2.3% of all scored steps.

Episodes that remain, with 512 steps of context and 96 of forecast, midnight anchor:

| | Today, 55 min | At 45 min | And no gap across the start | Total change |
|---|---:|---:|---:|---:|
| `aleppo_2017` | 24,468 | 23,708 | 23,484 | -4.0% |
| `brown_2019` | 21,146 | 20,436 | 20,377 | -3.6% |
| `lynch_2022` | 15,703 | 13,277 | 12,928 | **-17.7%** |
| `shah_2019` | 483 | 448 | 435 | -9.9% |

The 45-minute limit alone takes all episodes from two Shah participants, and from nobody in the other three. The rule
for the forecast start takes them from one more Shah participant.

The setting is called `episode_imputation_threshold_mins` in the evaluator, its command and its results, to tell it from
the model's own limit. In a sweep, the validation nights use the study's `data.imputation_threshold_mins`.

### 7. Loaders

**Aleppo.** Delete the rule that removes a day with over 6 hours of missing glucose, and
`erase_consecutive_nan_values` with it. The loader README does not attribute the rule to the
paper. Update the README, rebuild the cache, and check that every
participant in the holdout configs is still in it. List anyone who newly appears: they would join the training data.

In all 226 participants, rebuilt with and without the rule, it removes 2.5% of glucose
readings, 5.4% of insulin and 7.5% of carbohydrates. No participant is added or lost. Without it, Aleppo
has 24,017 episodes to score instead of the 23,484 in section 6, and 3.0% more training windows.

**Lynch.** Average the glucose readings in a 5-minute step, as the other loaders do. Rebuild the cache.

## Tests

Written first, and seen to fail on `main`.

- **Every model family:** made-up data where each glucose value encodes participant and time step. It has a short gap, a long gap, a removed day, and participants that start and end without glucose. No window may hold two people, a jump, or a filled gap over the limit. No training window may hold a participant held out for early stopping, and every other participant must be reached. The test lists families from the model registry, so a new model without a case fails.
- **Same data on both paths:** the workflow and the sweep pass the same glucose and configured covariates to a stand-in model. Other columns may differ: the workflow keeps only those all datasets share.
- **Experiment settings:** two models in one study get the same gap limit and the same held-out participants, and a model config that sets its own is refused.
- **Gap rule:** gaps of 45 and 50 minutes, limit 0, removed rows, duplicate and off-grid times.
- **Evaluation:** changing any reading after the forecast start leaves the context unchanged. A gap across the forecast start skips the episode; one inside the forecast does not.
- **Loaders:** an Aleppo day with 7 empty hours keeps its rows, readings and doses. Two Lynch readings in one step are averaged.

Families that need their own environment run there and are skipped elsewhere, as now.

## Order

Three pull requests:

1. **Training** (sections 1 to 5). Large, because `fit()` must hand every model the same thing at once. One commit per model family.
2. **Evaluation** (section 6).
3. **Loaders** (section 7). Independent of the others.

The TTM pull requests this waited for are merged. On `main`, TTM's tests pass in its own environment (87 passed, 14 skipped)
and it builds training windows there without a workaround.

These open pull requests change the same files as the first one and will probably need updating after it: #311, #318 and #322 (MOMENT),
#353 (TimeGrad), #348 (workflow and sweep), #156 (CGM-JEPA) and #315 (config schema).

## Left to the builder

- Names of helpers, and how a model states its minimum length.
- Whether Toto's and Moirai's fixed 5-minute constants also move to `interval_mins`.

## Not known

- The effect on any model score, of the training faults, the caps or the future glucose.
- How much longer TimesFM 3, MOMENT and TTM take to train on all the data.
- Whether Toto's library ignores missing glucose in training. I found no code for it. After this change it no longer matters, because none reaches it.
