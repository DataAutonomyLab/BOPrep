import os
import sys
import copy
import json
import pickle as pkl
import time
import re
import sqlite3
import random
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import global_values as gv


def _normalize_path(path: str):
    if path is None:
        return ""
    s = str(path).strip()
    if len(s) == 0:
        return ""
    return os.path.expanduser(s)


def _first_nonempty(candidates):
    for p in candidates:
        q = _normalize_path(p)
        if len(q) > 0:
            return q
    return ""


def _first_existing(candidates, kind="any"):
    for p in candidates:
        q = _normalize_path(p)
        if len(q) == 0:
            continue
        if kind == "dir" and os.path.isdir(q):
            return q
        if kind == "file" and os.path.isfile(q):
            return q
        if kind == "any" and os.path.exists(q):
            return q
    return ""


def _resolve_runtime_paths():
    tabfact_candidates = [
        os.getenv("TABFACT_DATA_DIR"),
        os.path.join(ROOT_DIR, "data", "tabfact"),
    ]
    tabfact_dir = _first_existing(tabfact_candidates, kind="dir")
    if len(tabfact_dir) == 0:
        tabfact_dir = _first_nonempty(tabfact_candidates)

    tabfact_parent = os.path.dirname(tabfact_dir.rstrip("/\\")) if len(tabfact_dir) > 0 else ""
    tmp_candidates = [
        os.getenv("TMP_DIR"),
        os.getenv("BOPREP_TMP_DIR"),
        getattr(gv, "TMP_DIR", ""),
        os.path.join(tabfact_parent, "boprep_data", "tmp") if len(tabfact_parent) > 0 else "",
        os.path.join(ROOT_DIR, "tmp"),
    ]
    tmp_dir = _first_existing(tmp_candidates, kind="dir")
    if len(tmp_dir) == 0:
        tmp_dir = _first_nonempty(tmp_candidates)

    if len(tmp_dir) > 0:
        os.makedirs(tmp_dir, exist_ok=True)
        os.makedirs(os.path.join(tmp_dir, "outputs"), exist_ok=True)

    def _resolve_key_file(env_name: str, default_filename: str, legacy_path: str):
        candidates = [
            os.getenv(env_name),
            legacy_path,
            os.path.join(ROOT_DIR, default_filename),
        ]
        resolved = _first_existing(candidates, kind="file")
        if len(resolved) == 0:
            resolved = _first_nonempty(candidates)
        return resolved

    paths = {
        "tabfact_data_dir": tabfact_dir,
        "tmp_dir": tmp_dir,
        "openai_key_file": _resolve_key_file(
            "OPENAI_KEY_FILE", "openai_keys.txt", getattr(gv, "OPENAI_KEY_FILE", "")
        ),
        "qwen_key_file": _resolve_key_file(
            "QWEN_KEY_FILE", "qwen_keys.txt", getattr(gv, "QWEN_KEY_FILE", "")
        ),
        "gemini_key_file": _resolve_key_file(
            "GEMINI_KEY_FILE", "gemini_keys.txt", getattr(gv, "GEMINI_KEY_FILE", "")
        ),
        "claude_key_file": _resolve_key_file(
            "CLAUDE_KEY_FILE", "claude_keys.txt", getattr(gv, "CLAUDE_KEY_FILE", "")
        ),
    }
    return paths


RUNTIME_PATHS = _resolve_runtime_paths()
if len(RUNTIME_PATHS["tmp_dir"]) > 0:
    gv.TMP_DIR = RUNTIME_PATHS["tmp_dir"]
    gv.DATA_PATH = os.path.dirname(gv.TMP_DIR.rstrip("/\\"))
gv.OPENAI_KEY_FILE = RUNTIME_PATHS["openai_key_file"]
gv.QWEN_KEY_FILE = RUNTIME_PATHS["qwen_key_file"]
gv.GEMINI_KEY_FILE = RUNTIME_PATHS["gemini_key_file"]
gv.CLAUDE_KEY_FILE = RUNTIME_PATHS["claude_key_file"]
gv.KEY_FILE = gv.OPENAI_KEY_FILE

# Force TabFact routing before importing model modules.
gv.TASK_TYPE = "tablefact"
gv.SPLIT = "test"
gv.TABLELLM_VERSION = f"{gv.VERSION_NUM}Ours-{gv.TASK_TYPE}-{gv.LLM_NAME}"
if len(str(getattr(gv, "TMP_DIR", "")).strip()) > 0:
    gv.MULTIA_TEMP_DATA_PATH = os.path.join(
        gv.TMP_DIR,
        f"mul-dp_temp_data_v{gv.TABLELLM_VERSION}.pkl",
    )

import experiment as experiment_module
from experiment import Experiment
from global_values import MULPROCESS_CNT, LLM_NAME, TABLELLM_VERSION, TASK_TYPE, TMP_DIR, JOIN_IMPL
from boprep import MultiAgentDataPrep
from src.model.agent.nl2sqler import NL2SQLer
from src.model.agent import PhysicalImplementationSelector
from src.data import TFVData
from src.tools.binder_utils.evaluator import Evaluator
from src.tools.logger import Logger
from src.tools.utils import base_clean_dataframe, extract_answers, save_json

experiment_module.NL2SQLer = NL2SQLer
experiment_module.Logger = Logger


# TabFact-small source files.
TABFACT_DATA_DIR = RUNTIME_PATHS["tabfact_data_dir"]
SMALL_TABLE_IDS_PATH = os.path.join(TABFACT_DATA_DIR, "small.json")
_DEFAULT_CLAIMS_JSON_NAME = "physical_selection_v4.1Ours-tablefact-gpt-5.4-mini_600.json"
_ENV_CLAIMS_JSON_PATH = _normalize_path(os.getenv("TABFACT_CLAIMS_JSON_PATH") or os.getenv("CLAIMS_JSON_PATH"))
if len(_ENV_CLAIMS_JSON_PATH) > 0:
    DEFAULT_CLAIMS_JSON_PATH = _ENV_CLAIMS_JSON_PATH
else:
    _claims_candidates = [
        os.path.join(TMP_DIR, "outputs", _DEFAULT_CLAIMS_JSON_NAME),
    ]
    DEFAULT_CLAIMS_JSON_PATH = _first_existing(_claims_candidates, kind="file")

print(f"[path] TABFACT_DATA_DIR={TABFACT_DATA_DIR}")
print(f"[path] TMP_DIR={TMP_DIR}")
if len(DEFAULT_CLAIMS_JSON_PATH) > 0:
    print(f"[path] CLAIMS_JSON_PATH={DEFAULT_CLAIMS_JSON_PATH}")
else:
    print("[path] CLAIMS_JSON_PATH=(disabled by default)")

# Override legacy nu-* fixed IDs. TabFact flow should rely on small-table filtering
# and optional physical_selection_v*.json resume files.
TARGET_IDS = set()


def _load_small_table_ids(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"E: small table-id json not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, list):
        raise ValueError(f"E: expected list in {path}, got {type(obj).__name__}")
    ids = {str(x).strip() for x in obj if len(str(x).strip()) > 0}
    if len(ids) == 0:
        raise ValueError(f"E: no valid table ids loaded from {path}")
    return ids


def _load_tabfact_split(split: str, include_table_ids):
    split_path = os.path.join(TABFACT_DATA_DIR, f"{split}.jsonl")
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"E: split file not found: {split_path}")

    instances = []
    with open(split_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = str(line).strip()
            if len(line) == 0:
                continue
            row = json.loads(line)

            table_id = str(row.get("table_id", "")).strip()
            if table_id not in include_table_ids:
                continue

            table_text = row.get("table_text", [])
            if not isinstance(table_text, list) or len(table_text) == 0:
                continue
            cols = table_text[0]
            rows = table_text[1:]
            tbl = pd.DataFrame(columns=cols, data=rows)

            ins = TFVData(
                dataset_name="tabfact",
                tbl=tbl,
                question=str(row.get("statement", "")),
                label=str(row.get("label", "")),
                id=f"{split}_{i}",
                caption=str(row.get("table_caption", "")),
            )
            setattr(ins, "table_id", table_id)
            instances.append(ins)
    return instances


def _normalize_claim_id(raw_id):
    sid = str(raw_id).strip()
    if len(sid) == 0:
        return ""
    sid = sid.replace("-", "_")
    m = re.fullmatch(r"(train|valid|test)_(\d+)", sid)
    if m is not None:
        return f"{m.group(1)}_{m.group(2)}"
    return sid


def _load_target_ids_from_claims_json(path: str):
    if path is None or len(str(path).strip()) == 0:
        return set()
    if not os.path.exists(path):
        raise FileNotFoundError(f"E: claims json not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    raw_ids = []
    if isinstance(obj, dict):
        raw_ids = list(obj.keys())
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                for k in ("id", "data_id", "claim_id", "qid"):
                    v = str(item.get(k, "")).strip()
                    if len(v) > 0:
                        raw_ids.append(v)
                        break
            else:
                raw_ids.append(item)
    else:
        raise ValueError(f"E: unsupported claims json format in {path}: {type(obj).__name__}")

    ids = set()
    for x in raw_ids:
        norm_id = _normalize_claim_id(x)
        if len(norm_id) > 0:
            ids.add(norm_id)
    if len(ids) == 0:
        raise ValueError(f"E: no valid claim ids loaded from {path}")
    print(f"[target_ids] loaded from claims json {path}: {len(ids)}")
    return ids


def _patched_load_datas(self, sample_num=-1, split=gv.SPLIT):
    split_norm = str(split).strip().lower()
    if split_norm in {"dev", "validation"}:
        split_norm = "valid"
    if split_norm not in {"train", "valid", "test"}:
        split_norm = "test"

    table_ids = _load_small_table_ids(SMALL_TABLE_IDS_PATH)
    cache_path = os.path.join(TMP_DIR, f"tablefact_{split_norm}_{sample_num}_small.pkl")

    if os.path.exists(cache_path):
        print("load data from pkl")
        datas = pkl.load(open(cache_path, "rb"))
    else:
        datas = _load_tabfact_split(split=split_norm, include_table_ids=table_ids)
        if sample_num != -1 and sample_num < len(datas):
            datas = random.sample(datas, sample_num)
        pkl.dump(datas, open(cache_path, "wb"))

    print(f"[tabfact-small] small table ids: {len(table_ids)}")
    print(f"Total data: {len(datas)}")
    return datas


ESTIMATOR_RESULT_PATH = os.path.join(TMP_DIR, "outputs", f"operator_estimator.json")
SELECTION_BUDGET_USD = 0.002
SELECTION_COST_MODE = "expected"
NL2SQL_LLM_NAME = "gpt-5.1-codex-mini"
MAX_EXEC_RETRY = 1
ONLINE_QUALITY_KAPPA = 0.0
# Default sampled statement count for local runs.
# Set -1 to use all statements in TabFact-small.
DEFAULT_SAMPLE_NUM = 10
RUN_SAMPLE_NUM = DEFAULT_SAMPLE_NUM
RUN_CLAIMS_JSON_PATH = DEFAULT_CLAIMS_JSON_PATH

# Pricing in USD per 1M tokens.
MODEL_PRICING_PER_1M = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
    "gpt-5.1-codex-mini": {"input": 0.25, "output": 2.00},
    "gpt-5.1-codex": {"input": 1.25, "output": 10.00},
    "gpt-5.3-codex": {"input": 1.75, "output": 14.00},
    "gpt-5.4-mini": {"input": 0.75, "output": 4.50},
    "gpt-5.4-nano": {"input": 0.20, "output": 1.25},
    "gpt-5.4": {"input": 2.50, "output": 15.00},
    "qwen3.6-plus": {"input": 0.50, "output": 3.00},
    "qwen3-max": {"input": 1.20, "output": 6.00},
    "qwen3-coder-flash": {"input": 0.30, "output": 1.50},
    "qwen3-coder-plus": {"input": 1.00, "output": 5.00},
    "gemini-3-flash-preview": {"input": 0.50, "output": 3.00},
    "gemini-3.1-pro-preview": {"input": 2.00, "output": 12.00},
    # Anthropic current model IDs
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
    # Backward-compatible aliases used by older outputs/configs
    "claude-haiku-4.5": {"input": 1.00, "output": 5.00},
    "claude-sonnet-4.6": {"input": 3.00, "output": 15.00},
}

# Physical implementations to exclude from selector/execution.
DISABLED_IMPL_IDS = set()


def _disable_impls_in_selector(selector: PhysicalImplementationSelector, disabled_impl_ids):
    disabled = {str(x).strip().lower() for x in (disabled_impl_ids or set()) if str(x).strip()}
    if not disabled:
        return 0
    removed = 0

    # Filter per-op candidate list.
    for op_type, cands in list(selector.by_op.items()):
        keep = [c for c in cands if str(c.get("impl_id", "")).strip().lower() not in disabled]
        removed += max(0, len(cands) - len(keep))
        selector.by_op[op_type] = keep

    # Keep by-op-impl-model index consistent.
    selector.by_op_impl_model = {
        k: v
        for k, v in selector.by_op_impl_model.items()
        if str(v.get("impl_id", "")).strip().lower() not in disabled
    }
    return removed


def _load_target_ids_from_selection_json(base_version: str):
    manual = {str(x).strip() for x in (TARGET_IDS or set()) if str(x).strip()}
    selection_path = os.path.join(TMP_DIR, "outputs", f"physical_selection_v{base_version}.json")
    if not os.path.exists(selection_path):
        if len(manual) > 0:
            print(f"[target_ids] selection json not found, fallback to manual TARGET_IDS: {len(manual)}")
        return manual
    try:
        obj = json.load(open(selection_path, "r", encoding="utf-8"))
        if isinstance(obj, dict):
            loaded = {str(k).strip() for k in obj.keys() if str(k).strip()}
            if len(loaded) > 0:
                print(f"[target_ids] loaded from {selection_path}: {len(loaded)}")
                return loaded
    except Exception as e:
        print(f"[target_ids] failed to load {selection_path}: {e}")
    if len(manual) > 0:
        print(f"[target_ids] fallback to manual TARGET_IDS: {len(manual)}")
    return manual


def _qa_success(data, llm_name: str) -> tuple[int, str]:
    nl2sqler = NL2SQLer(llm_name=llm_name, logger_file=f"online_quality_{TABLELLM_VERSION}.log", mode="prep")
    evaluator = Evaluator()
    pred = ""
    try:
        _, pro_tbl = nl2sqler.process(data=data)
        pred = extract_answers(pro_tbl)
    except Exception:
        pred = nl2sqler.ans

    if isinstance(pred, list):
        pred = "|".join([str(x) for x in pred])
    label = data.label
    if TASK_TYPE == "birdqa":
        db_path = str(getattr(data, "db_path", "") or "")
        gold_sql = str(getattr(data, "gold_sql", "") or "")
        if len(db_path) > 0 and len(gold_sql) > 0:
            try:
                conn = sqlite3.connect(db_path)
                try:
                    gold_df = pd.read_sql_query(gold_sql, conn)
                finally:
                    conn.close()
                gold = extract_answers(gold_df)
                if isinstance(gold, list):
                    label = "|".join([str(x) for x in gold])
                else:
                    label = str(gold)
            except Exception:
                label = str(getattr(data, "label", ""))
    ok = evaluator.evaluate(
        pred.split("|") if isinstance(pred, str) else pred,
        label.split("|") if isinstance(label, str) else label,
        "wikitq" if TASK_TYPE in {"tableqa", "birdqa"} else "tab_fact",
        allow_semantic=True,
        question=data.question,
    )
    return (1 if ok else 0), str(pred)


def _execute_plan_with_assignment(data, chains, assignment, mdp: MultiAgentDataPrep):
    cur = copy.deepcopy(data)
    traces = []
    exec_ok = True
    err_msg = ""

    for idx, op in enumerate(chains):
        trace = {"op_index": idx, "op_type": op.type}
        try:
            if op.type == "Augment":
                conf = assignment.get(idx)
                if conf is None:
                    raise ValueError("E: missing assignment for Augment operator.")
                cur, _, op_trace = mdp.augment_impl_catalog.run(
                    cur, op, impl_id=conf["impl_id"], model_name=conf["model"]
                )
                trace.update(op_trace)
            elif op.type == "Normalize":
                conf = assignment.get(idx)
                if conf is None:
                    raise ValueError("E: missing assignment for Normalize operator.")
                cur, _, op_trace = mdp.normalize_impl_catalog.run(
                    cur, op, impl_id=conf["impl_id"], model_name=conf["model"]
                )
                trace.update(op_trace)
            elif op.type == "Filter":
                cur, _ = mdp.filter.implement_filter(cur, op)
                trace.update(
                    {
                        "impl_id": "deterministic_filter",
                        "model": "none",
                        "llm_calls": 0,
                        "token_cost": {
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                            "num_calls": 0,
                        },
                    }
                )
            elif op.type == "Join":
                conf = assignment.get(idx, {"impl_id": JOIN_IMPL, "model": LLM_NAME})
                cur, _, op_trace = mdp.join_impl_catalog.run(
                    cur, op, impl_id=conf.get("impl_id", JOIN_IMPL), model_name=conf.get("model", LLM_NAME)
                )
                trace.update(op_trace)
            else:
                raise ValueError(f"Unsupported logical op: {op.type}")
        except Exception as e:
            exec_ok = False
            err_msg = str(e)
            trace.update({"error": err_msg})
            traces.append(trace)
            break
        traces.append(trace)

    return cur, traces, exec_ok, err_msg


def _usage_snapshot(agent):
    usage = {}
    try:
        usage = getattr(agent.gpt, "usage", {}) or {}
    except Exception:
        usage = {}
    return {
        "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
        "total_tokens": int(usage.get("total_tokens", 0) or 0),
        "num_calls": int(usage.get("num_calls", 0) or 0),
    }


def _usage_delta(before, after):
    return {
        "prompt_tokens": max(0, int(after["prompt_tokens"]) - int(before["prompt_tokens"])),
        "completion_tokens": max(0, int(after["completion_tokens"]) - int(before["completion_tokens"])),
        "total_tokens": max(0, int(after["total_tokens"]) - int(before["total_tokens"])),
        "num_calls": max(0, int(after["num_calls"]) - int(before["num_calls"])),
    }


def _token_cost_usd(model_name, prompt_tokens, completion_tokens):
    price = MODEL_PRICING_PER_1M.get(str(model_name), {"input": 0.0, "output": 0.0})
    return float(prompt_tokens) * float(price["input"]) / 1_000_000.0 + float(completion_tokens) * float(
        price["output"]) / 1_000_000.0


def _aggregate_trace_tokens(traces):
    p = 0
    c = 0
    t = 0
    n = 0
    for tr in traces:
        tok = tr.get("token_cost", {}) if isinstance(tr, dict) else {}
        p += int(tok.get("prompt_tokens", 0) or 0)
        c += int(tok.get("completion_tokens", 0) or 0)
        t += int(tok.get("total_tokens", 0) or 0)
        n += int(tok.get("num_calls", 0) or 0)
    return {
        "prompt_tokens": p,
        "completion_tokens": c,
        "total_tokens": t,
        "num_calls": n,
    }


def _execution_cost_from_traces(traces):
    total = 0.0
    for tr in traces:
        if not isinstance(tr, dict):
            continue
        model = tr.get("model", "none")
        tok = tr.get("token_cost", {})
        total += _token_cost_usd(
            model_name=model,
            prompt_tokens=int(tok.get("prompt_tokens", 0) or 0),
            completion_tokens=int(tok.get("completion_tokens", 0) or 0),
        )
    return float(total)


def _find_failed_op_index(traces):
    for tr in traces:
        if isinstance(tr, dict) and "error" in tr:
            try:
                return int(tr.get("op_index"))
            except Exception:
                return None
    return None


def _sanitize_dirty_value_to_na(v):
    if v is None:
        return v
    s = str(v).strip()
    sl = s.lower()
    if len(sl) == 0:
        return v
    if sl in {"[n.a.]", "n/a", "na", "none", "null", "nan"}:
        return "[n.a.]"
    if "[n.a.]" in sl:
        return "[n.a.]"
    if re.search(r"\d+\s*/\s*\d+\s*\[[^\]]+\]", sl):
        return "[n.a.]"
    return v


def _sanitize_failed_normalize_fallback(base_data, chains, traces):
    failed_idx = _find_failed_op_index(traces)
    if failed_idx is None or failed_idx < 0 or failed_idx >= len(chains):
        return None
    op = chains[failed_idx]
    if str(getattr(op, "type", "")) != "Normalize":
        return None

    cols = [c for c in (getattr(op, "cols", []) or []) if c in base_data.tbl.columns]
    if len(cols) == 0:
        return None

    out_data = copy.deepcopy(base_data)
    changed_cells = 0
    changed_cols = []
    for col in cols:
        vals = out_data.tbl[col].tolist()
        new_vals = []
        col_changed = 0
        for v in vals:
            nv = _sanitize_dirty_value_to_na(v)
            if nv != v:
                col_changed += 1
            new_vals.append(nv)
        if col_changed > 0:
            out_data.tbl[col] = new_vals
            changed_cells += col_changed
            changed_cols.append(col)

    if changed_cells <= 0:
        return None
    return {
        "data": out_data,
        "failed_op_index": int(failed_idx),
        "changed_cells": int(changed_cells),
        "changed_cols": changed_cols,
    }


def _retry_once_failed_op(
        base_data,
        chains,
        assignment,
        selector: PhysicalImplementationSelector,
        mdp: MultiAgentDataPrep,
        budget: float,
        failed_traces,
):
    failed_idx = _find_failed_op_index(failed_traces)
    if failed_idx is None or failed_idx < 0 or failed_idx >= len(chains):
        return None

    op = chains[failed_idx]
    op_type = str(getattr(op, "type", ""))
    if op_type not in {"Augment", "Normalize"}:
        return None
    if failed_idx not in assignment:
        return None

    cur_conf = assignment[failed_idx]
    cur_impl = str(cur_conf.get("impl_id", ""))
    cur_model = str(cur_conf.get("model", ""))
    cands = list(selector.by_op.get(op_type, []))
    if len(cands) == 0:
        return None

    best_trial = None
    best_score = None
    for cand in cands:
        cand_impl = str(cand.get("impl_id", ""))
        cand_model = str(cand.get("model", ""))
        if cand_impl == cur_impl and cand_model == cur_model:
            continue

        trial_assignment = copy.deepcopy(assignment)
        trial_cost = float(selector._candidate_cost(cand, base_data, op, mdp=mdp))
        q_off = float(cand.get("Q_off", cand.get("Q", 0.0)))
        q_eff = float(selector._effective_q(op_type, cand_impl, cand_model, q_off))
        trial_assignment[failed_idx] = {
            "impl_id": cand_impl,
            "model": cand_model,
            "Q_off": q_off,
            "Q_eff": q_eff,
            "cost": trial_cost,
        }
        total_cost, sum_log_q = selector._score_assignment(chains, trial_assignment)
        if total_cost > float(budget):
            continue

        # Higher quality first; lower total cost as tiebreaker.
        key = (float(sum_log_q), -float(total_cost))
        if best_score is None or key > best_score:
            best_score = key
            best_trial = trial_assignment

    if best_trial is None:
        return None

    run_data, traces, exec_ok, err_msg = _execute_plan_with_assignment(base_data, chains, best_trial, mdp)
    return {
        "assignment": best_trial,
        "run_data": run_data,
        "traces": traces,
        "exec_ok": bool(exec_ok),
        "exec_error": str(err_msg),
    }


def main(sample_num=DEFAULT_SAMPLE_NUM, claims_json_path=DEFAULT_CLAIMS_JSON_PATH):
    Experiment.load_datas = _patched_load_datas
    exp = Experiment(mulprocess_cnt=MULPROCESS_CNT, llm_name=LLM_NAME)
    base_version = TABLELLM_VERSION + "_600_B_0.002"
    target_ids = _load_target_ids_from_selection_json(base_version)
    claims_ids = _load_target_ids_from_claims_json(claims_json_path)
    if len(claims_ids) > 0:
        target_ids = claims_ids
        sample_num = -1
        print("[target_ids] claims-json mode enabled; force sample_num=-1.")

    # Load split with optional sampling, then apply target-id filter if available.
    datas = exp.load_datas(sample_num=sample_num)
    if len(target_ids) > 0:
        filtered = [d for d in datas if d.id in target_ids]
        if len(filtered) > 0:
            datas = filtered
    print("selected:", len(datas))
    print("selected_ids:", sorted([d.id for d in datas]))

    if not os.path.exists(ESTIMATOR_RESULT_PATH):
        raise FileNotFoundError(f"E: estimator result file not found: {ESTIMATOR_RESULT_PATH}")

    selector = PhysicalImplementationSelector(
        estimator_result_path=ESTIMATOR_RESULT_PATH,
        cost_mode=SELECTION_COST_MODE,
        kappa=ONLINE_QUALITY_KAPPA,
    )
    removed_impl_cnt = _disable_impls_in_selector(selector, DISABLED_IMPL_IDS)
    if removed_impl_cnt > 0:
        print(
            f"[selector] disabled impl_ids={sorted(DISABLED_IMPL_IDS)}; "
            f"removed_candidates={removed_impl_cnt}"
        )
    mdp = MultiAgentDataPrep(
        llm_name=LLM_NAME,
        logger_root="tmp/table_llm_log",
        logger_file=f"mula_tabpro_v{base_version}.log",
    )

    # 1) Data preparation with physical implementation selection
    selection_path = os.path.join(TMP_DIR, "outputs", f"physical_selection_v{base_version}.json")
    processed_data_path = os.path.join(TMP_DIR, "outputs", f"physical_selection_v{base_version}_processed_data.pkl")
    online_quality_state_path = os.path.join(
        TMP_DIR, "outputs", f"physical_selection_v{base_version}_online_quality_state.json"
    )

    processed_datas = []
    selection_logs = {}
    if os.path.exists(selection_path):
        try:
            selection_logs = json.load(open(selection_path, "r", encoding="utf-8"))
            if not isinstance(selection_logs, dict):
                selection_logs = {}
            print(f"[resume] loaded selection logs: {len(selection_logs)}")
        except Exception as e:
            print(f"[resume] failed to load selection logs: {e}")
            selection_logs = {}
    if os.path.exists(processed_data_path):
        try:
            with open(processed_data_path, "rb") as f:
                processed_datas = pkl.load(f)
            print(f"[resume] loaded processed datas: {len(processed_datas)}")
        except Exception as e:
            print(f"[resume] failed to load processed datas: {e}")
            processed_datas = []
    if os.path.exists(online_quality_state_path):
        try:
            online_state = json.load(open(online_quality_state_path, "r", encoding="utf-8"))
            selector.load_online_quality_state(online_state)
            print("[resume] loaded online quality state.")
        except Exception as e:
            print(f"[resume] failed to load online quality state: {e}")

    processed_data_ids = set([d.id for d in processed_datas if hasattr(d, "id")])

    def _save_checkpoint():
        save_json(selection_logs, selection_path)
        with open(processed_data_path, "wb") as f:
            pkl.dump(processed_datas, f)
        save_json(selector.get_online_quality_state(), online_quality_state_path)

    for data in datas:
        # Resume support: skip fully processed IDs.
        if data.id in selection_logs and data.id in processed_data_ids:
            continue

        prep_t0 = time.perf_counter()
        base_data = copy.deepcopy(data)
        base_data.tbl, _ = base_clean_dataframe(
            base_data.tbl,
            colname_cleaning=not (TASK_TYPE == "birdqa"),
            value_cleaning=True,
            column_differ_keyword=True,
            value_standardization=True,
            numeralize=True,
            dataformat=False,
        )

        planner_model = getattr(getattr(mdp.planner, "gpt", None), "model", LLM_NAME)
        planner_before = _usage_snapshot(mdp.planner)
        planner_t0 = time.perf_counter()
        try:
            candidate_plans = mdp.planner.process(base_data)
        except Exception as e:
            planner_runtime_sec = time.perf_counter() - planner_t0
            planner_after = _usage_snapshot(mdp.planner)
            planner_token_usage = _usage_delta(planner_before, planner_after)
            planner_cost_usd = _token_cost_usd(
                model_name=planner_model,
                prompt_tokens=planner_token_usage["prompt_tokens"],
                completion_tokens=planner_token_usage["completion_tokens"],
            )

            processed_datas.append(base_data)
            processed_data_ids.add(data.id)
            selection_logs[data.id] = {
                "status": "planner_failed",
                "budget_usd": SELECTION_BUDGET_USD,
                "candidate_plan_count": 0,
                "planner_error": str(e),
                "planner_model": planner_model,
                "planner_runtime_sec": planner_runtime_sec,
                "planner_token_usage": planner_token_usage,
                "planner_cost_usd": planner_cost_usd,
                "execution_runtime_sec": 0.0,
                "execution_token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                                          "num_calls": 0},
                "execution_cost_usd": 0.0,
                "data_prep_total_cost_usd": planner_cost_usd,
                "data_prep_time_sec": time.perf_counter() - prep_t0,
            }
            _save_checkpoint()
            continue
        planner_runtime_sec = time.perf_counter() - planner_t0
        planner_after = _usage_snapshot(mdp.planner)
        planner_token_usage = _usage_delta(planner_before, planner_after)
        planner_cost_usd = _token_cost_usd(
            model_name=planner_model,
            prompt_tokens=planner_token_usage["prompt_tokens"],
            completion_tokens=planner_token_usage["completion_tokens"],
        )

        # Online stage should follow full planner -> selector pipeline.
        # Only drop empty plans, which are not executable.
        candidate_plans = [p for p in candidate_plans if len(p.get("logical_ops", [])) > 0]
        if len(candidate_plans) == 0:
            processed_datas.append(base_data)
            processed_data_ids.add(data.id)
            selection_logs[data.id] = {
                "status": "no_plan",
                "budget_usd": SELECTION_BUDGET_USD,
                "candidate_plan_count": 0,
                "planner_model": planner_model,
                "planner_runtime_sec": planner_runtime_sec,
                "planner_token_usage": planner_token_usage,
                "planner_cost_usd": planner_cost_usd,
                "execution_runtime_sec": 0.0,
                "execution_token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                                          "num_calls": 0},
                "execution_cost_usd": 0.0,
                "data_prep_total_cost_usd": planner_cost_usd,
                "data_prep_time_sec": time.perf_counter() - prep_t0,
            }
            _save_checkpoint()
            continue

        chosen = selector.select_from_candidate_plans(
            candidate_plans,
            budget=SELECTION_BUDGET_USD,
            data=base_data,
            mdp=mdp,
        )
        if chosen is None:
            processed_datas.append(base_data)
            processed_data_ids.add(data.id)
            selection_logs[data.id] = {
                "status": "selection_failed",
                "budget_usd": SELECTION_BUDGET_USD,
                "candidate_plan_count": len(candidate_plans),
                "planner_model": planner_model,
                "planner_runtime_sec": planner_runtime_sec,
                "planner_token_usage": planner_token_usage,
                "planner_cost_usd": planner_cost_usd,
                "execution_runtime_sec": 0.0,
                "execution_token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
                                          "num_calls": 0},
                "execution_cost_usd": 0.0,
                "data_prep_total_cost_usd": planner_cost_usd,
                "data_prep_time_sec": time.perf_counter() - prep_t0,
            }
            _save_checkpoint()
            continue

        plan = chosen["plan"]
        sel = chosen["selection"]
        chains = plan.get("logical_ops", [])
        assignment = sel.get("assignment", {})
        final_assignment = copy.deepcopy(assignment)

        exec_t0 = time.perf_counter()
        run_data, traces, exec_ok, err_msg = _execute_plan_with_assignment(
            base_data, chains, assignment, mdp
        )
        execution_attempts = [
            {
                "assignment": copy.deepcopy(assignment),
                "traces": copy.deepcopy(traces),
                "exec_ok": bool(exec_ok),
                "exec_error": str(err_msg),
            }
        ]

        if (not exec_ok) and int(MAX_EXEC_RETRY) >= 1:
            retry_ret = _retry_once_failed_op(
                base_data=base_data,
                chains=chains,
                assignment=assignment,
                selector=selector,
                mdp=mdp,
                budget=SELECTION_BUDGET_USD,
                failed_traces=traces,
            )
            if isinstance(retry_ret, dict):
                execution_attempts.append(
                    {
                        "assignment": copy.deepcopy(retry_ret.get("assignment", {})),
                        "traces": copy.deepcopy(retry_ret.get("traces", [])),
                        "exec_ok": bool(retry_ret.get("exec_ok", False)),
                        "exec_error": str(retry_ret.get("exec_error", "")),
                    }
                )
                if bool(retry_ret.get("exec_ok", False)):
                    exec_ok = True
                    err_msg = ""
                    run_data = retry_ret.get("run_data")
                    traces = retry_ret.get("traces", [])
                    final_assignment = copy.deepcopy(retry_ret.get("assignment", assignment))

        all_traces = []
        for i, att in enumerate(execution_attempts, start=1):
            for tr in att.get("traces", []):
                tr2 = copy.deepcopy(tr)
                tr2["attempt"] = i
                all_traces.append(tr2)

        execution_runtime_sec = time.perf_counter() - exec_t0
        execution_token_usage = _aggregate_trace_tokens(all_traces)
        execution_cost_usd = _execution_cost_from_traces(all_traces)
        data_prep_total_cost_usd = planner_cost_usd + execution_cost_usd
        data_prep_time_sec = time.perf_counter() - prep_t0

        sanitize_ret = None
        prepared_for_qa = None
        if exec_ok:
            processed_datas.append(run_data)
            processed_data_ids.add(data.id)
            status = "ok"
            prepared_for_qa = run_data
        else:
            sanitize_ret = _sanitize_failed_normalize_fallback(base_data, chains, traces)
            if isinstance(sanitize_ret, dict):
                processed_datas.append(sanitize_ret["data"])
                status = "exec_failed_fallback_to_sanitized_normalize"
                prepared_for_qa = sanitize_ret["data"]
            else:
                processed_datas.append(base_data)
                status = "exec_failed_fallback_to_cleaned"
                prepared_for_qa = base_data
            processed_data_ids.add(data.id)

        qa_success = 0
        qa_pred = ""
        qa_error = ""
        if prepared_for_qa is not None:
            try:
                qa_success, qa_pred = _qa_success(prepared_for_qa, llm_name=NL2SQL_LLM_NAME)
            except Exception as e:
                qa_success = 0
                qa_error = str(e)
        try:
            selector.update_online_quality_feedback(chains, final_assignment, qa_success=qa_success)
        except Exception as e:
            if len(qa_error) == 0:
                qa_error = f"online_quality_update_failed: {e}"

        selection_logs[data.id] = {
            "status": status,
            "budget_usd": SELECTION_BUDGET_USD,
            "candidate_plan_count": len(candidate_plans),
            "planner_model": planner_model,
            "planner_runtime_sec": planner_runtime_sec,
            "planner_token_usage": planner_token_usage,
            "planner_cost_usd": planner_cost_usd,
            "selected_plan_summary": plan.get("plan_summary", "LOGIC_PLAN[]"),
            "selected_plan_ops": [str(op) for op in chains],
            "selected_assignment": final_assignment,
            "estimated_total_cost": sel.get("total_cost", 0.0),
            "estimated_sum_log_quality": sel.get("sum_log_quality", float("-inf")),
            "estimated_quality_product": sel.get("plan_quality_product", 0.0),
            "selection_feasible": sel.get("feasible", False),
            "selection_search_stats": sel.get("search_stats", {}),
            "online_quality_kappa": ONLINE_QUALITY_KAPPA,
            "online_quality_state": selector.get_online_quality_state(),
            "exec_ok": exec_ok,
            "exec_error": err_msg,
            "qa_success_for_online_quality": int(qa_success),
            "qa_pred_for_online_quality": qa_pred,
            "qa_error_for_online_quality": qa_error,
            "execution_attempts": [
                {
                    "assignment": att.get("assignment", {}),
                    "exec_ok": bool(att.get("exec_ok", False)),
                    "exec_error": att.get("exec_error", ""),
                }
                for att in execution_attempts
            ],
            "execution_runtime_sec": execution_runtime_sec,
            "execution_token_usage": execution_token_usage,
            "execution_cost_usd": execution_cost_usd,
            "data_prep_total_cost_usd": data_prep_total_cost_usd,
            "data_prep_time_sec": data_prep_time_sec,
            "exec_traces": all_traces,
            "sanitize_fallback": (
                {
                    "used": True,
                    "failed_op_index": sanitize_ret.get("failed_op_index"),
                    "changed_cells": sanitize_ret.get("changed_cells"),
                    "changed_cols": sanitize_ret.get("changed_cols", []),
                }
                if (not exec_ok and isinstance(sanitize_ret, dict))
                else {"used": False}
            ),
        }
        _save_checkpoint()

    _save_checkpoint()

    # 2) Run downstream NL2SQL on processed tables
    run_version = base_version + "_run_nl2sql"
    exp.nl2sql_baseline(
        processed_datas,
        save=True,
        BASE_VERSION=run_version,
        mode="prep",
        llm_name=NL2SQL_LLM_NAME,
    )
    exp.evaluate_result(run_version, analyze=True)


if __name__ == "__main__":
    main(sample_num=int(RUN_SAMPLE_NUM), claims_json_path=str(RUN_CLAIMS_JSON_PATH))
