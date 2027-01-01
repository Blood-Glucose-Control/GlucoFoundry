# Contributing to GlucoFoundry

GlucoFoundry is **fork-first**. The core (data, models, sweeps and evaluation) is
shared, and each experiment lives in its own folder, usually in a fork. Changes
that make the core more useful to other studies are especially welcome.

## Find your page

| You want to | Go to |
|---|---|
| Add a dataset | Open a **New dataset** issue, then follow the [dataset checklist](docs/architecture/dataset-implementation-quality-checklist.md) |
| Add a model | [Adding a model family](docs/base_model_framework_README.md#required-checklist-for-adding-a-model-family), then the [model checklist](docs/architecture/model-implementation-quality-checklist.md) |
| Build an experiment | [Adding a new experiment](docs/architecture/toolkit-architecture.md#adding-a-new-experiment) |
| Set up a model's environment | [Model environments](docs/user-guide/modeling/model-environments.md) |
| Fix a failing check, or write tests | [Checks and tests](docs/contribute/checks.md) |
| Change a dependency | [Dependency policy](docs/architecture/repository-design-handbook.md#13-dependency-policy) |
| Report a bug or propose a feature | [Open an issue](https://github.com/Blood-Glucose-Control/GlucoFoundry/issues/new/choose) |
| Ask a question | [Discussions](https://github.com/Blood-Glucose-Control/GlucoFoundry/discussions) |

## Open a pull request

1. Fork the repository, clone your fork, and add the main repository as
   `upstream`:

    ```bash
    git remote add upstream https://github.com/Blood-Glucose-Control/GlucoFoundry.git
    ```

2. Set up the core environment, with Python 3.12:

    ```bash
    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -e .
    ```

3. Create a branch: `git checkout -b feat/your-change`.
4. Make the change and add tests. Use conventional commits (`feat:`, `fix:`,
   `docs:`, `refactor:`, `test:`, `chore:`).
5. Run the same checks as CI:

    ```bash
    git fetch upstream
    make ci BASE_REF=upstream/main
    ```

6. Open the pull request. Say what changed, which checks you ran, and what has to
   be rebuilt.

## Rules for every pull request

- **The core never imports from an experiment.** This should print nothing:
  `git grep -nE '^(from|import) experiments' -- src`
- **No data in the repository,** raw or processed. Tests use made-up data. A
  private dataset belongs in a fork.
- **If you change how something works, update the docs.** Search them for the old
  behaviour.
- **This file stays short.** New material goes on the page of the person who needs
  it, with a link here at most.

### No backward compatibility before 1.0

There are no old configs, checkpoints, caches or run outputs to keep working.

- **Change a name, format or interface everywhere** in the same pull request: code,
  configs, tests and docs.
- **Don't support the old one:** no aliases, fallbacks or code that translates it.
- **Old inputs fail with a clear message** that says what to change or rebuild.
- **Wrong results are fixed, not preserved.** Say in the pull request what has to
  be rebuilt.

This does not cover shims for third-party packages, or checks that reject bad
input.

## License

Your contributions are licensed under the project's
[Apache License 2.0](https://github.com/Blood-Glucose-Control/GlucoFoundry/blob/main/LICENSE).
