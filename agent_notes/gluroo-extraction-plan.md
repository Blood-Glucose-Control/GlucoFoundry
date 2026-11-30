# Gluroo → private fork: extraction plan

**Status:** Complete. Public is Gluroo-free; Gluroo lives in the private fork.
History-handling decision **resolved: forward-only (Phase E skipped)**.

**Progress (2026-11-30):**

- ✅ **Phase A** — Gluroo preserved in the private repo `RobotPsychologist/gluroo-foundry`.
- ✅ **Phase B** — public enablers merged: relocated generic cleaning (PR #131),
  pluggable dataset registry (PR #132).
- ✅ **Phase D** — public removal merged (PR #133); docs/examples/tests scrubbed.
- ✅ **Phase C** — Gluroo re-added to the fork as the `gluroo_private/` plugin
  (gluroo-foundry#1), validated (discovery + `get_loader("gluroo")`).
- ⏭️ **Phase E** — **skipped** (see the resolved decision below).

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

**Additional public references to scrub in Phase D** (found in review, beyond the
registry wiring): the `test_list_available_datasets` assertion in
`tests/cache_manager/test_cache_system.py`,
`scripts/examples/example_data_holdout_system.py` (its `datasets` list also still
names the already-removed `kaggle_brisT1D`), `.gitignore`, and the dedicated
Gluroo sections in `docs/user-guide/datasets/data-preparation.md`.

## Decision: git history — resolved (forward-only; no rewrite)

**Decided (2026-11-30): keep forward-only removal; do not rewrite history.** The
repo is **public** (since 2026-11-03) with an **active fork**
(`liya-zhu/GlucoFoundry`) that copied the history, so Gluroo + its DB schema are
already exposed and a rewrite cannot retract them (fork networks + caches retain
objects). A force-push would also break that fork, open PR #123, every clone, and
the private fork's clean upstream-sync — for no real confidentiality gain on a
moderately-sensitive TimescaleDB schema. Treat the schema as already-public. The
(not-taken) rewrite mechanics are kept in Phase E for reference.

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

In the private fork, add Gluroo as a **new sibling directory under the existing
discovery root**: `src/data/diabetes_datasets/gluroo_private/`. `git mv` the
Gluroo package there, replace its `register.py` with one that owns the config
inline and registers `name="gluroo"` via `register_dataset()`, and keep the old
`diabetes_datasets/gluroo/` deleted (Phase D already removed it upstream).

Because `discover_datasets()` scans `diabetes_datasets/*/register.py`, the plugin
is found automatically; because public never has a `gluroo_private/` dir, upstream
merges never conflict. This needs **no edits to shared public files** → do it
*after* Phase D so it is a pure addition. Verify it registers + loads.

## Phase D — Remove Gluroo from public (PR)

**Code + registry:**

- Delete `src/data/diabetes_datasets/gluroo/` (loader, `db/`, `doc/`, `__init__`).
- Drop `GLUROO` from `src/data/models.py`, and `GLUROO_CONFIG` + the
  `DATASET_CONFIGS` entry in `src/data/dataset_configs.py`; remove the
  `get_loader` branch and the `src/data/diabetes_datasets/__init__.py` import.
- Remove the reserved `"gluroo"` prefix in `src/data/utils/patient_id.py`.

**Tests (must stay green):**

- `tests/cache_manager/test_cache_system.py` — `test_list_available_datasets`
  asserts `DatasetSourceType.GLUROO.value in datasets`; update it to a public
  dataset. Remove any gluroo-only tests.

**Other references (found in review):**

- `scripts/examples/example_data_holdout_system.py:240` —
  `datasets = ["kaggle_brisT1D", "gluroo", "aleppo_2017"]`; replace with public
  datasets only (this also drops the already-removed `kaggle_brisT1D`).
- `.gitignore` — remove `cache/data/gluroo/processed/parquet/*`.
- Genericize the `cgmacros` licensing-contact comment.

**Docs:**

- `docs/user-guide/datasets/data-preparation.md` — remove the dedicated Gluroo
  content, not just the examples: the `#### Gluroo Dataset` feature table, the
  `## Message Types (Gluroo Dataset)` section, the `clean_gluroo_data` reference,
  the `src/data/diabetes_datasets/gluroo/` example pointer, and the Gluroo mention
  in the dataset list.
- `docs/cache-system.md` — switch the `get_loader("gluroo")` example to a public
  dataset (e.g. `aleppo_2017`).

Run the full suite (`pytest --ignore=tests/models`) + `mkdocs build --strict`.

## Phase E — Optional history rewrite (NOT taken)

> **Decision: skipped** — see "Decision: git history" above. Kept for reference.

Only if the history decision lands on "rewrite". **Narrow the filter to the
truly-private paths** so the public `data_cleaner.py` history is preserved:

```bash
pip install git-filter-repo
git clone --mirror https://github.com/Blood-Glucose-Control/GlucoFoundry.git gf.git && cd gf.git
git filter-repo \
  --path src/data/diabetes_datasets/gluroo/db/ \
  --path src/data/diabetes_datasets/gluroo/gluroo.py \
  --path src/data/diabetes_datasets/gluroo/doc/ \
  --path src/data/diabetes_datasets/gluroo/__init__.py \
  --invert-paths
# git filter-repo removes the `origin` remote after rewriting; re-add the target
# explicitly before pushing.
git remote add origin https://github.com/Blood-Glucose-Control/GlucoFoundry.git
git push --force --mirror origin
```

Then coordinate the fork owner + everyone re-clones.

## Ordering constraints

- Phase A before everything.
- Phase B before C/D.
- **Phase D before Phase C** (revised): doing the public removal first keeps
  Phase C in the fork a pure *addition* (a net-new `gluroo_private/` dir) with no
  edits to shared files, so upstream merges never conflict. (The original plan
  had C before D, which would have forced the fork to edit `__init__.py`/tests
  that Phase D also changes.)

## Ownership

- Public-side code (**Phases B and D**) can be done in this repo via normal PRs.
- The private-repo / force-push actions (**A, C, E**) are account/admin actions
  the maintainer executes with the commands above.
