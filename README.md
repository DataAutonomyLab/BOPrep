# BO-Prep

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

## Run

Set `DATASET` to `tabfact`, `wikitq` or `bird` at the top of `run.py`. The default is `KAPPA = 0.0`, which disables the online quality penalty. You can also change the sample size, seed, budget and models there.

```bash
python run.py
```

## Cost and quality modeling (optional)

By default, BO-Prep reads the bundled profiles in `code/`. The first command profiles operators on WikiTQ training data for use with all three datasets. Run both commands for BIRD to include join operators.

```bash
python code/run_operator_estimator.py
python code/run_operator_estimator_bird.py
```

To use the new profiles, set `ESTIMATOR_DIR = OUTPUT_DIR / "estimators"` in `run.py`. Both scripts resume from checkpoints. Pass `--resume 0` to start over.

## Datasets

WikiTQ and TabFact are included in `data/`.

For BIRD, download the following files from the
[official website](https://bird-bench.github.io/)
and place them in `data/bird/`.
