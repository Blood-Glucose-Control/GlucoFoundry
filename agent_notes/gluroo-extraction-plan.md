# Gluroo → private fork: extraction plan

**Status:** Proposed. History-handling decision is **open** (see below).

**Goal:** Remove the private Gluroo dataset loader (and its proprietary
TimescaleDB schema) from the public GlucoFoundry repo while preserving it in a
private downstream fork. This applies GlucoFoundry's fork-first model to a
*dataset* instead of an experiment.

**Guiding principle:** *preserve-first → make public pluggable → remove from
public.* Nothing leaves public until Gluroo is safely in the private fork.

## Footprint (what is actually Gluroo-private)

Truly private (move to the private fork):

- `src/data/diabetes_datasets/gluroo/gluroo.py` — the loader
- `src/data/diabetes_datasets/gluroo/db/*` — TimescaleDB schema / insert / setup
  (the sensitive part — reveals Gluroo's proprietary DB schema)
- `src/data/diabetes_datasets/gluroo/doc/ARCHITECTURE.md`, `__init__.py`
- Registry wiring: the `GLUROO` entry in `src/data/models.py`
  (`DatasetSourceType`), `GLUROO_CONFIG` + the `DATASET_CONFIGS` entry in
  `src/data/dataset_configs.py`, the `get_loader` branch in
  `src/data/diabetes_datasets/data_loader.py`, and the import in
  `src/data/diabetes_datasets/__init__.py`.

**Not** private (stays public):

- `src/data/diabetes_datasets/gluroo/data_cleaner.py` — generic meal/CGM cleaning
  (`coerce_time_fn`, `erase_meal_overlap_fn`, `keep_top_n_carb_meals`,
  `erase_consecutive_nan_values`, …), exercised independently by
  `tests/data/data_cleaning/*`. It only *lives* under the `gluroo/` namespace —
  relocate it, don't delete it.
- `cgmacros/` only contains a licensing-contact **comment** mentioning gluroo (no
  code dependency); `src/data/utils/patient_id.py` has a reserved `"gluroo"`
  prefix entry.

## Open decision: git history

The repo is **public** (since 2026-11-03, 1 fork); Gluroo + its DB schema are in
history.

| | Forward-only (normal commit) | History rewrite (`git filter-repo`) |
|---|---|---|
| Effort / risk | Low — normal PR, nothing breaks | High — rewrites every SHA after Gluroo's first commit; force-push `main`; the fork + clones break; open PRs/CI caches break |
| Result | Clean tree going forward; Gluroo remains in old commits | Purged from *our* history going forward |
| Past exposure | Not retracted | **Also not retracted** — fork networks, prior clones, and caches persist |

**Recommendation:** because the repo is already public, treat the DB schema as
already exposed. Choose **forward-only** unless `db/*.sql` is genuinely sensitive
IP, in which case do the rewrite **now** (cheapest while young + 1 fork) *and*
treat the schema as leaked + coordinate the fork owner. The plan below works for
either choice (the rewrite is an optional final phase).

## Phase A — Preserve (private fork). Do this first.

Create an **empty private** repo on GitHub (e.g. `Blood-Glucose-Control/gluroo-foundry`, no README), then:

```bash
# Mirror ALL history/branches/tags into the private repo
git clone --mirror https://github.com/Blood-Glucose-Control/GlucoFoundry.git gf-mirror.git
cd gf-mirror.git
git push --mirror https://github.com/Blood-Glucose-Control/gluroo-foundry.git
cd ..
# Working clone with both remotes
git clone https://github.com/Blood-Glucose-Control/gluroo-foundry.git
cd gluroo-foundry
git remote add upstream https://github.com/Blood-Glucose-Control/GlucoFoundry.git
git fetch upstream
# Sync from public later with:  git fetch upstream && git merge upstream/main
```

Gluroo is now safe regardless of what public does.

## Phase B — Public enabler PR (no removal yet)

1. **Pluggable dataset registry:** add a `register_dataset()` hook + auto-discovery
   mirroring `src/experiments/registry.py`, so loaders self-register and
   `get_loader` / `DATASET_CONFIGS` no longer need editing to add a dataset.
   Built-in public datasets register themselves (backward-compatible).
2. **Relocate the generic cleaning code:** move `gluroo/data_cleaner.py` →
   `src/data/preprocessing/meal_cleaning.py`; update the loader import and the
   `tests/data/data_cleaning/*` imports. This generic code **stays public**.

## Phase C — Private fork: re-express Gluroo as a plugin

In the private fork, add Gluroo via `register_dataset()` in a **non-conflicting
path** (e.g. `src/data/datasets_private/gluroo/`), move loader + `db/` + config
there, and delete the old `diabetes_datasets/gluroo/` path (matching what public
will do in D). Verify it registers + loads. → upstream merges stay conflict-free.

## Phase D — Remove Gluroo from public (PR)

Delete `diabetes_datasets/gluroo/`; drop `GLUROO` from `models.py` /
`dataset_configs.py`, the `get_loader` branch, the `__init__` import, the
`patient_id.py` prefix, and gluroo-only tests; genericize the `cgmacros`
licensing comment; switch the `cache-system.md` / `data-preparation.md` examples
from `gluroo` → `aleppo_2017`. The full test suite must stay green (the relocated
cleaning tests cover it).

## Phase E — Optional history rewrite

Only if the history decision lands on "rewrite":

```bash
pip install git-filter-repo
git clone --mirror https://github.com/Blood-Glucose-Control/GlucoFoundry.git gf.git && cd gf.git
git filter-repo --path src/data/diabetes_datasets/gluroo/ --invert-paths
git push --force --mirror
```

Then coordinate the fork owner + everyone re-clones.

## Ordering constraints

- Phase A before everything.
- Phase B before C/D.
- Phase C before the private fork merges Phase D.

## Ownership

- Public-side code (**Phases B and D**) can be done in this repo via normal PRs.
- The private-repo / force-push actions (**A, C, E**) are account/admin actions
  the maintainer executes with the commands above.
