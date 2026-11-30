# BO-Prep

This anonymized artifact contains the core code and scripts for the paper "Cost-Effective Data Preparation to Enhance Table Question Answering".

## Scope

The main experiment entry points are:

- `scripts/run_wikitq.py`: WikiTQ data-preparation + downstream QA run.
- `scripts/run_tabfact.py`: TabFact-small data-preparation + downstream fact verification run.
- `scripts/run_bird.py`: BIRD data-preparation + downstream NL2SQL run.

The operator profiling scripts are:

- `scripts/run_operator_estimator.py`
- `scripts/run_operator_estimator_bird.py`

## What Is Excluded

This release intentionally excludes API keys, local logs, caches, generated outputs, downloaded datasets, SQLite databases, and binary intermediate artifacts. Public datasets should be downloaded separately and configured through the paths below.

## Setup

```bash
conda create -n boprep python=3.9.15
conda activate boprep
pip install -r requirements.txt
```

Configure paths either with environment variables or by editing `global_values.py`:

```bash
export BOPREP_DATA_PATH=/path/to/boprep_data
export BOPREP_TMP_DIR=/path/to/tmp
export BIRD_DATA_PATH=/path/to/BIRD
export TABFACT_DATA_DIR=/path/to/tabfact
export OPENAI_KEY_FILE=/path/to/openai_keys.txt
```

Each key file should contain one API key per line. The artifact also supports provider-specific key files through `QWEN_KEY_FILE`, `GEMINI_KEY_FILE`, and `CLAUDE_KEY_FILE`.

## Example Runs

WikiTQ:

```bash
python scripts/run_wikitq.py
```

TabFact:

```bash
python scripts/run_tabfact.py
```

BIRD:

```bash
python scripts/run_bird.py
```

Operator profiling:

```bash
python scripts/run_operator_estimator.py
python scripts/run_operator_estimator_bird.py
```

On Windows PowerShell, replace `export` with `$env:NAME="value"`.

## Notes

The scripts write outputs under `${BOPREP_TMP_DIR}/outputs` by default. Estimator files such as `operator_estimator.json` and `operator_estimator_bird.json` are expected in that output directory unless overridden by script arguments.
