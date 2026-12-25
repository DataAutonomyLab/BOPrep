"""Set the experiment options below and run python run.py."""
from datetime import datetime
import json
import os
from pathlib import Path
import random
import sys

DATASET = "tabfact"          # tabfact, wikitq, bird
SAMPLE_SIZE = 10             # -1 for all eligible questions
SEED = 42
BUDGET_USD = {"tabfact": 0.002, "wikitq": 0.002, "bird": 0.008}
KAPPA = 0.0
SKETCHES = 5
PLANNER_MODEL = "gpt-5.4-mini"
ANSWER_MODEL = "gpt-5.1-codex-mini"

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "result"
ESTIMATOR_DIR = ROOT / "code"    # or OUTPUT_DIR / "estimators" for new profiles


def main():
    tasks = {"tabfact": "tablefact", "wikitq": "tableqa", "bird": "birdqa"}
    if DATASET not in tasks:
        raise ValueError("Choose tabfact, wikitq or bird in run.py")
    budget = BUDGET_USD[DATASET]
    if SAMPLE_SIZE < -1 or SAMPLE_SIZE == 0 or budget <= 0 or SKETCHES < 1:
        raise ValueError("Check SAMPLE_SIZE, BUDGET_USD and SKETCHES in run.py")
    profiles = ["operator_estimator.json"]
    if DATASET == "bird":
        profiles.append("operator_estimator_bird.json")
    for filename in profiles:
        if not (ESTIMATOR_DIR / filename).is_file():
            raise SystemExit(f"Missing {ESTIMATOR_DIR / filename}. See README.md.")
    for provider in ("OPENAI", "QWEN", "GEMINI", "CLAUDE"):
        key = provider + "_KEY_FILE"
        file = Path(os.environ.get(key, "")).expanduser().resolve()
        if not file.is_file() or not file.read_text(encoding="utf-8-sig").strip():
            raise SystemExit(f"Set {key} to a nonempty key file. See README.md.")
        os.environ[key] = str(file)

    out = OUTPUT_DIR / DATASET / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    (out / "outputs").mkdir(parents=True, exist_ok=False)
    print("Experiment directory:", out)
    os.environ.update(BOPREP_TMP_DIR=str(out), TMP_DIR=str(out),
                      PLANNER_SKETCH_K=str(SKETCHES))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "code"))
    os.chdir(out)
    random.seed(SEED)

    import global_values as gv
    gv.TASK_TYPE = tasks[DATASET]
    gv.SPLIT = "dev" if DATASET == "bird" else "test"
    gv.LLM_NAME = PLANNER_MODEL
    gv.TABLELLM_VERSION = f"{gv.VERSION_NUM}Ours-{gv.TASK_TYPE}-{gv.LLM_NAME}"
    gv.MULTIA_TEMP_DATA_PATH = str(out / f"mul-dp_temp_data_v{gv.TABLELLM_VERSION}.pkl")

    sys.path.insert(1, str(DATA_DIR))
    from data_loader import load_examples
    examples = load_examples(DATASET, DATA_DIR / DATASET, OUTPUT_DIR / ".cache", SAMPLE_SIZE, SEED)
    config = dict(dataset=DATASET, sample_size=len(examples), seed=SEED, budget_usd=budget,
                  estimator_dir=str(ESTIMATOR_DIR), kappa=KAPPA, sketches=SKETCHES, planner=PLANNER_MODEL, answer_model=ANSWER_MODEL)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    (out / "ids.json").write_text(json.dumps([x.id for x in examples], indent=2), encoding="utf8")
    print("Selected questions:", len(examples))
    if DATASET == "bird":
        from multi_table import run
    else:
        from single_table import run
    run(examples, config)
    print("New results:", out / "outputs")


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Edit the settings in run.py and run python run.py without arguments.")
    main()
