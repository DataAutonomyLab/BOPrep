# BO-Prep

## Repository structure

```text
BO-Prep/
├── run.py              Experiment settings and entry point
├── requirements.txt    Python dependencies
├── code/               BO-Prep implementation, operator profiles and profiling scripts
├── data/               Dataset files and data_loader.py for loading and sampling
└── result/
    ├── tabfact/        TabFact results
    ├── wikitq/         WikiTQ results
    ├── bird/           BIRD results
    └── figure/         Plotting scripts for the paper
```

The results included in `result/` were compiled from the experiment outputs. They are organized by dataset and TQA system.

## Setup

From the repository root, install the dependencies.

```bash
conda create -n boprep python=3.9.15
conda activate boprep
pip install -r requirements.txt
```

Set the paths to your API key files, one key per line.

```bash
export OPENAI_KEY_FILE=/path/to/openai_keys.txt
export QWEN_KEY_FILE=/path/to/qwen_keys.txt
export GEMINI_KEY_FILE=/path/to/gemini_keys.txt
export CLAUDE_KEY_FILE=/path/to/claude_keys.txt
```

In PowerShell, use `$env:OPENAI_KEY_FILE="C:\path\to\openai_keys.txt"` and repeat for the other providers.

## Datasets

- **TabFact** is ready to use in `data/tabfact/`.
- **WikiTQ** is included as a ZIP file. Before running WikiTQ or profiling single-table operators, run `python -m zipfile -e data/wikitq/wikitq.zip data/wikitq/`.
- **BIRD** requires [dev.zip](https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip) for experiments and [train.zip](https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip) for optional join profiling. Save the required files from [BIRD](https://bird-bench.github.io/) in `data/bird/`.

## Run

Set `DATASET` to `tabfact`, `wikitq` or `bird` at the top of `run.py`. The default is `KAPPA = 0.0`, which disables the online quality penalty. You can also change the sample size, seed, budget and models there.

```bash
python run.py
```

Each run saves its configuration (`config.json`) and sampled question IDs (`ids.json`) in `result/<dataset>/<timestamp>/`. Predictions and evaluation results are saved in the `outputs/` subdirectory of that run.

## Cost and quality modeling (optional)

By default, BO-Prep reads the bundled profiles in `code/`. The first command profiles operators on WikiTQ training data for use with all three datasets. Run both commands for BIRD to include join operators.

```bash
python code/run_operator_estimator.py
python code/run_operator_estimator_bird.py
```

New profiles are saved in `result/estimators/`. To use them, set `ESTIMATOR_DIR = OUTPUT_DIR / "estimators"` in `run.py`. Both scripts resume from checkpoints. Pass `--resume 0` to start over.
