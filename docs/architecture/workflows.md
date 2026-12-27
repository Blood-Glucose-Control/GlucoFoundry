# Research workflows

GlucoFoundry's research loop is three **nested** workflows. From the outside in:

1. **Scaffold a new experiment** — `glucofoundry new-experiment` renders a
   self-contained recipe under `experiments/<name>/`.
2. **Single-model training & evaluation** — the generic forecasting pipeline
   trains one model with one config and scores it on a holdout.
3. **Optuna sweep** — a hyperparameter search that runs the single-model loop
   once per trial and keeps the best configuration.

A study made of many such runs is described in
[section 4](#4-a-whole-study-stage-by-stage).

The diagrams below are published here from their Mermaid sources in
`agent_notes/diagrams/` (`*.mmd`), which remain the editable source-of-truth.
They describe the **experiment-agnostic** toolkit flow; the shipped
`experiments/nocturnal/` recipe is used only as a concrete example.

## Legend

The three diagrams share one visual language. **Colour** encodes a node's
*role*; **shape** encodes its *kind*; **edge style** encodes whether a step is
always taken.

```mermaid
flowchart LR
    classDef io fill:#CFF3EE,stroke:#2C7A7B,color:#1D4044,stroke-width:1.5px;
    classDef core fill:#D6E4FF,stroke:#2B6CB0,color:#1A365D,stroke-width:1.5px;
    classDef model fill:#D7F5DD,stroke:#2F855A,color:#1C4532,stroke-width:1.5px;
    classDef store fill:#FFF4D6,stroke:#D69E2E,color:#744210,stroke-width:1.5px;

    A(["user action / CLI entrypoint"]):::io
    B["toolkit step — experiment-agnostic src/ code"]:::core
    C["model-adapter layer — build / train / evaluate"]:::model
    D[("data · config · artifact")]:::io
    E[("persistent shared state — the Optuna study")]:::store
    A --> B --> C
    B -. "optional / conditional" .-> D
```

| Encoding | Meaning |
|---|---|
| Teal fill | inputs, outputs, and on-disk artifacts |
| Blue fill | an experiment-agnostic toolkit step (`src/` code) |
| Green fill | the model-adapter layer — build / train / fine-tune / evaluate a model |
| Amber fill | persistent shared state (the Optuna study) |
| Stadium `([ ])` | a human action or CLI entrypoint |
| Rectangle `[ ]` | a process step (code) |
| Cylinder `[( )]` | data, a config file, or a stored artifact / database |
| **Solid** arrow → | the primary, always-taken flow |
| **Dashed** arrow ⇢ | an optional or conditional path |

The fill colours above are shown live in the mermaid key; not every diagram uses
every colour — scaffolding, for example, never builds a model, so it has no green
nodes.

## 1. Scaffolding a new experiment

`glucofoundry new-experiment` (see
[`src/cli/new_experiment.py`](/src/cli/new_experiment.py)) drives the interview
declared in [`templates/experiment.yaml`](/templates/experiment.yaml), then
renders [`templates/experiment/`](/templates/experiment) into a new
`experiments/<name>/` recipe that the registry auto-discovers.

```mermaid
flowchart TD
    classDef io fill:#CFF3EE,stroke:#2C7A7B,color:#1D4044,stroke-width:1.5px;
    classDef core fill:#D6E4FF,stroke:#2B6CB0,color:#1A365D,stroke-width:1.5px;

    U(["developer runs<br/>glucofoundry new-experiment"]):::io
    Q["Interview<br/>(templates/experiment.yaml)"]:::core
    F[("--from-file answers.yaml")]:::io
    REG["Resolve choices from registries<br/>datasets · MODEL_REGISTRY"]:::core
    V["Validate + coerce answers<br/>derive tokens (summarizer_class, experiment_type)"]:::core
    T[("templates/experiment/<br/>stubs + baseline configs (.tmpl)")]:::io
    R["Render tree<br/>replace double-brace tokens, strip .tmpl"]:::core

    E[("experiments/&lt;name&gt;/")]:::io
    E1["register.py → ExperimentSpec"]:::io
    E2["episodes.py · eval.py · summarize.py stubs"]:::io
    E3["configs/ + hpo/<br/>(selected models, optional sweeps)"]:::io
    E4["results/ + trained_models/<br/>(README-only, gitignored)"]:::io
    DISC["Auto-discovered at startup<br/>src/experiments/registry.py scans */register.py"]:::core

    U --> Q
    F -. non-interactive .-> V
    Q --> REG --> V --> R
    T --> R
    R --> E
    E --> E1 & E2 & E3 & E4
    E1 --> DISC
```

- The interview questions and their valid choices come from
  `templates/experiment.yaml`; dataset and model options are resolved **at run
  time** from the registries (`list_available_datasets` and
  [`MODEL_REGISTRY`](/src/config/schemas/model_configs.py)) so the manifest never goes
  stale.
- `--from-file answers.yaml` runs the same validation non-interactively.
- A few tokens are **derived**, not asked (`summarizer_class`,
  `experiment_type`).
- Rendering copies the template tree, substitutes `{{ token }}` placeholders, and
  strips the `.tmpl` suffix. `results/` and `trained_models/` ship as
  README-only directories (everything else under them is gitignored).
- The recipe's `register.py` is picked up by
  [`src/experiments/registry.py`](/src/experiments/registry.py), which scans
  `experiments/*/register.py` at startup — so dropping a directory cleanly adds
  or removes an experiment.

## 2. Single-model training & evaluation

This is the generic forecasting pipeline: one model config + one data/holdout
config in, metrics out. The orchestrator
([`scripts/workflows/forecasting/forecasting_workflow_orchestrator.py`](/scripts/workflows/forecasting/forecasting_workflow_orchestrator.py))
is a thin wrapper over
[`src/workflows/forecasting/pipeline.py`](/src/workflows/forecasting/pipeline.py),
which runs a fixed multi-step sequence (holdout checks → load/preprocess → build
→ train → evaluate).

```mermaid
flowchart LR
    classDef io fill:#CFF3EE,stroke:#2C7A7B,color:#1D4044,stroke-width:1.5px;
    classDef core fill:#D6E4FF,stroke:#2B6CB0,color:#1A365D,stroke-width:1.5px;
    classDef model fill:#D7F5DD,stroke:#2F855A,color:#1C4532,stroke-width:1.5px;

    MC[("model config<br/>configs/models/&lt;family&gt;/*.yaml")]:::io
    DC[("data / holdout config<br/>+ --experiment &lt;name&gt;")]:::io
    O["forecasting_workflow_orchestrator.py<br/>→ src/workflows/forecasting/pipeline.py"]:::core
    LD["load + combine + preprocess data<br/>(holdout split + validation)"]:::core
    M["build model<br/>create_model<br/>(ModelAdapter protocol)"]:::model
    TR["fine-tune / train"]:::model
    EV["evaluate holdout → metrics"]:::core
    R[("experiments/&lt;name&gt;/results/<br/>results_summary.json + run_manifest.json")]:::io

    MC --> O
    DC --> O
    O --> LD --> M
    M --> TR --> EV --> R
    M -. "zero-shot: skip training" .-> EV

    NOTE["An Optuna trial runs this same inner loop,<br/>with hyperparameters sampled from the search space."]:::core
    EV -. "one Optuna trial" .- NOTE
```

- Every model is built through the model-adapter layer
  ([`ModelAdapter`](/src/models/adapter.py) protocol, via `create_model` /
  [`create_model_and_config`](/src/workflows/forecasting/modeling.py)), so the
  pipeline is model-family-agnostic.
- **Zero-shot** foundation families (`supports_zero_shot = True`) skip training
  and go straight to evaluation — the dashed path.
- Evaluation writes the canonical `run_manifest.json`
  ([`src/workflows/runtime/manifest.py`](/src/workflows/runtime/manifest.py)) and
  `results_summary.json`
  ([`experiments/nocturnal/storage.py`](/experiments/nocturnal/storage.py)) under the
  experiment's own `results/`.
- This inner loop is exactly what one Optuna trial runs (next section).

## 3. Optuna sweep

A sweep is a shared Optuna study plus one or more cooperating workers. Each
family's `study.py` defines `MODEL_TYPE`, a `DEFAULT_CONFIG`, and a search space;
workers run `study.optimize`, and every trial executes the single-model loop
above with hyperparameters sampled from the search space. The reusable engine is
[`src/workflows/hpo/engine.py`](/src/workflows/hpo/engine.py); the per-experiment
sweep tree lives under `experiments/<name>/hpo/<family>/`.

```mermaid
flowchart TD
    classDef io fill:#CFF3EE,stroke:#2C7A7B,color:#1D4044,stroke-width:1.5px;
    classDef core fill:#D6E4FF,stroke:#2B6CB0,color:#1A365D,stroke-width:1.5px;
    classDef model fill:#D7F5DD,stroke:#2F855A,color:#1C4532,stroke-width:1.5px;
    classDef store fill:#FFF4D6,stroke:#D69E2E,color:#744210,stroke-width:1.5px;

    C[("per-family study config<br/>study.py: MODEL_TYPE · DEFAULT_CONFIG · search space")]:::io
    CR["study.py create<br/>optuna.create_study(load_if_exists=True)"]:::core
    S[("Shared Optuna study<br/>JournalStorage · TPE sampler<br/>experiments/&lt;name&gt;/results/optuna/*.journal")]:::store
    L["launcher: one worker per GPU / tmux pane<br/>(all workers cooperate on the same study)"]:::core

    W1["worker (GPU 0)<br/>study.py run"]:::core
    W2["worker (GPU 1)<br/>study.py run"]:::core
    OBJ["objective(trial)"]:::core
    SS["search_space.suggest(trial)<br/>sample hyperparameters + covariates"]:::core
    BLD["create_model_and_config(model_type, **point)"]:::model
    FIT["model.fit<br/>(skipped for zero-shot families)"]:::model
    EVAL["evaluate holdout → primary metric (e.g. WQL)"]:::core
    RET["return metric<br/>(TrialPruned if no probabilistic forecast)"]:::core

    EXP["summarize → best config + leaderboard"]:::core
    R[("Reproducible results<br/>experiments/&lt;name&gt;/results/")]:::io

    C --> CR --> S
    L --> W1 & W2
    W1 & W2 -- "study.optimize(objective, n_trials)" --> OBJ
    OBJ --> SS --> BLD --> FIT --> EVAL --> RET
    RET -- "write trial" --> S
    S --> EXP --> R
```

- Storage is an Optuna **`JournalStorage`** file under the experiment's own
  `results/optuna/` (not a central RDB), so independent workers cooperate on one
  study and experiments never collide. Sampling uses the Optuna default **TPE**
  sampler.
- The launcher starts **one worker per GPU / tmux pane**; each worker calls
  `study.optimize` on the shared study. (Launchers are experiment-owned: the
  `tune` stage of the nocturnal study, a tmux script for MetaboNet.)
- `search_space.suggest(trial)` samples the model kwargs (and covariate columns);
  `create_model_and_config` + `model.fit` + `evaluate` is the **same inner loop**
  as the single-model workflow above.
- A trial is **pruned** only as a guard — when a model cannot produce the
  probabilistic forecast the primary metric needs — not via intermediate-value
  reporting.
- The experiment's summarizer turns completed trials into the best config and a
  leaderboard under `results/`.

## 4. A whole study, stage by stage

A study is many sweeps, trainings and evaluations that build on each other.
[`src/workflows/study/`](/src/workflows/study) turns them into **stages**, each
started with its own command, and keeps track of what is done. It knows nothing
about a particular experiment, a model or a metric.

An experiment provides one function that reads its study config and returns a
`Study`: the stages in order, each with its **tasks**. A task says

- which `folder` is its own, for its record, its log and its outputs,
- which `settings` its work depends on, and which tasks it `needs`,
- what its `work` is, usually a program to run,
- by which `labels` the command line can select it, such as the model.

The nocturnal study is the example
([`experiments/nocturnal/study/`](/experiments/nocturnal/study)). The
experiment's command hands that function to `src.workflows.study.cli.main`,
which provides one subcommand per stage and `status`. A stage goes through its
tasks in order. It skips a finished task, and it does not start a task whose
needs are not finished; it says which ones. A failed task does not stop the ones
after it.

| State | Meaning |
|---|---|
| finished | It succeeded, its outputs exist, and its settings and inputs have not changed since |
| running | A process is working on it now (it holds the task's lock) |
| failed | Its last run ended with an error; the next run of the stage tries again |
| interrupted | It was stopped, or the machine went down; the next run of the stage starts it again |
| outdated | It succeeded, but with other settings or inputs. The next run of the stage does it again, except for work that cannot mix old and new, such as a sweep: that waits for a decision |
| not started | There is no record of it. Deleting a task's folder brings it back to this state |

A task that is started again gets the same folder. Work that can be continued,
such as a sweep with its trials on disk, continues from there.
