# Base Model Runtime and Extension Contract

This document defines how model construction works in the repository and what
contributors must implement when adding a new model family.

## The model registry

[`MODEL_REGISTRY`](/src/config/schemas/model_configs.py) is the one list of
model types. Each entry names, for one model type:

- its YAML schema, which holds every default;
- its model class, imported on use. The model class names its config class
  (`config_class`);
- `zero_shot`: whether it is a pretrained model, which predicts without
  fitting unless it is asked to fine-tune;
- `load_with_config`: whether its `load()` takes a config built from the
  caller's settings. Otherwise the config saved with the checkpoint is used.

## How a model is built

All workflows build models through
[`src/workflows/forecasting/modeling.py`](/src/workflows/forecasting/modeling.py):

- `create_model(model_type, settings)` builds a new model;
- `load_model(model_type, checkpoint, settings)` loads a saved one;
- `create_model_and_config(model_type, checkpoint=None, **settings)` returns a
  model ready to predict. It loads the checkpoint if there is one, builds a
  pretrained model for zero-shot prediction, and builds any other model to be
  trained.

The factory has no code for individual models and no defaults of its own. The
settings the caller gives are validated against the model's schema, the schema
fills in the rest, and the config class is built from the result. A setting
the schema does not declare is an error. A setting given as `None` counts as
not given.

One case differs: `create_model_and_config` with a checkpoint of a model whose
`load_with_config` is false. That model keeps the config saved with it. The
given settings are set on that config without being validated, a setting the
config does not have is dropped, and the saved batch size stays unless one is
given.

A caller that has settings from several places merges them itself, with later
ones winning: for example the YAML's settings, then the command-line
overrides. Model YAML files are read with `load_model_config_from_yaml`, which
validates them against the same schema.

The forecasting pipeline sets `use_cpu` and `fp16` from the machine it runs
on. A YAML can only restrict them: `use_cpu: true` and `fp16: false` are kept,
but a YAML never turns on the GPU or fp16 on a machine without a GPU.

## Required checklist for adding a model family

1. Add family code under [`src/models/`](/src/models): the config class in
   `config.py` and the model class in `model.py`.
2. Set `config_class = <FamilyConfig>` on the model class.
3. Add the schema and the registry entry in
   [`src/config/schemas/model_configs.py`](/src/config/schemas/model_configs.py).
   Every schema field must be kept by the config class.
4. Add family-specific tests in [`tests/models/`](/tests/models). These tests
   already run for every model in the registry:
   - [`test_factory_settings.py`](/tests/workflows/forecasting/test_factory_settings.py):
     every schema field given to the factory reaches the config, and every
     model YAML in the repo builds;
   - [`test_model_config_field_names.py`](/tests/workflows/forecasting/test_model_config_field_names.py):
     the schema and the config class have the same defaults, and no default
     is written in the config class alone;
   - [`test_model_registry_flags.py`](/tests/workflows/forecasting/test_model_registry_flags.py):
     `zero_shot` matches the model class's `supports_zero_shot`, and
     `load_with_config` is set for the listed models only;
   - [`test_model_family_contract_suite.py`](/tests/models/test_model_family_contract_suite.py)
     and [`test_model_registry.py`](/tests/models/test_model_registry.py).

## Validation commands

```bash
ruff check src/config/schemas src/workflows/forecasting src/workflows/evaluation src/models/<family>
pytest -q tests/workflows/forecasting tests/models/test_model_registry.py
pytest -q tests/models/test_model_family_contract_suite.py
```
