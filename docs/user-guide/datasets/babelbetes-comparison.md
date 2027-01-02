# Compare a loader with BabelBetes

[BabelBetes](https://github.com/nudgebg/babelbetes) (MIT) extracts CGM, bolus,
basal and carbohydrate events from the Jaeb type 1 diabetes studies. For a study
that has a GlucoFoundry loader too, it is an independent reading of the same raw
files, and `scripts/data_processing/compare_with_babelbetes.py` reports where
the two outputs differ. Use it when you add or change a loader for one of these
studies. It is optional.

GlucoFoundry never imports BabelBetes: BabelBetes runs in its own environment,
and the script reads the Parquet files it writes.

## 1. Build the BabelBetes environment

BabelBetes pins `numpy<2`, `pandas<3` and `pandera==0.28.1`, so it can't share
the core environment. Build it on its own, with Python 3.12:

```bash
python3.12 -m venv .venvs/babelbetes
.venvs/babelbetes/bin/pip install "babelbetes==0.3.2" "pyarrow<24"
```

`pyarrow<24` is needed because BabelBetes leaves `pyarrow` unpinned and
`pyarrow>=24` requires NumPy 2: without the cap, `import babelbetes.studies`
fails. If `python3.12 -m venv` reports that `ensurepip` is missing (a system
Python without the `python3.12-venv` package), use a Python 3.12 that has it,
such as one from conda.

## 2. Link the raw files

BabelBetes finds a study by its release folder name, so give it a folder of
links to the raw files, not the raw files renamed:

| Loader | BabelBetes study | Link name | Link target under `cache/data/` |
|---|---|---|---|
| `aleppo_2017` | `ReplaceBG` | `REPLACE-BG Dataset-79f6bdc8-3c51-4736-a39f-c4c0f71d45e5` | `aleppo_2017/raw` |
| `brown_2019` | `DCLP3` | `DCLP3 Public Dataset - Release 3 - 2022-08-04` | `brown_2019/raw/DCLP3 Public Dataset - Release 3 - 2022-08-04` |
| `lynch_2022` | `IOBP2` | `IOBP2 RCT Public Dataset` | `lynch_2022/raw/IOBP2 RCT Public Dataset` |

```bash
mkdir -p cache/babelbetes/raw
ln -s "$PWD/cache/data/aleppo_2017/raw" \
    "cache/babelbetes/raw/REPLACE-BG Dataset-79f6bdc8-3c51-4736-a39f-c4c0f71d45e5"
# ...one link per study, as in the table
```

## 3. Extract and compare

```bash
# Extract (about 3 minutes for the three studies above)
.venvs/babelbetes/bin/python -m babelbetes.run_functions \
    --input-dir cache/babelbetes/raw --output-dir cache/babelbetes/out

# Compare, in the core environment
python scripts/data_processing/compare_with_babelbetes.py \
    --dataset brown_2019 --study DCLP3 --reference-dir cache/babelbetes/out
```

Some studies need more options. The values for a dataset are in the "Notes" of
its loader README, `src/data/diabetes_datasets/<name>/README.md`.

| Option | When it is needed |
|---|---|
| `--ours-base-date`, `--reference-base-date` | The study publishes day offsets, not dates, and each project counts them from its own start date. |
| `--max-basal-hold-minutes` | The pump log has gaps. Without it, BabelBetes' last rate before a gap is counted for the whole gap. It needs every basal row, so don't extract with BabelBetes' `--remove-repetitive`. |

`--output-dir` saves the report and its tables. Two of the tables hold
per-participant values: keep them out of the repository.
