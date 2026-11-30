import argparse
import copy
import json
import os
import pickle as pkl
import random
import re
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
    sys.stderr.reconfigure(line_buffering=True, write_through=True)
except Exception:
    pass

import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import global_values as gv

gv.BIRD_DATA_PATH = os.getenv("BIRD_DATA_PATH", getattr(gv, "BIRD_DATA_PATH", os.path.join(ROOT_DIR, "data", "BIRD")))
gv.TMP_DIR = os.getenv("BOPREP_TMP_DIR", os.getenv("TMP_DIR", getattr(gv, "TMP_DIR", os.path.join(ROOT_DIR, "tmp"))))
LOG_ROOT = os.getenv("BOPREP_LOG_ROOT", os.path.join(gv.TMP_DIR, "table_llm_log"))
gv.OPENAI_KEY_FILE = os.getenv("OPENAI_KEY_FILE", getattr(gv, "OPENAI_KEY_FILE", os.path.join(ROOT_DIR, "keys", "openai_keys.txt")))
gv.QWEN_KEY_FILE = os.getenv("QWEN_KEY_FILE", getattr(gv, "QWEN_KEY_FILE", os.path.join(ROOT_DIR, "keys", "qwen_keys.txt")))
gv.GEMINI_KEY_FILE = os.getenv("GEMINI_KEY_FILE", getattr(gv, "GEMINI_KEY_FILE", os.path.join(ROOT_DIR, "keys", "gemini_keys.txt")))
gv.CLAUDE_KEY_FILE = os.getenv("CLAUDE_KEY_FILE", getattr(gv, "CLAUDE_KEY_FILE", os.path.join(ROOT_DIR, "keys", "claude_keys.txt")))
gv.KEY_FILE = gv.OPENAI_KEY_FILE
TOKEN_CACHE_DIR = os.path.join(gv.TMP_DIR, "tiktoken_cache")
os.makedirs(TOKEN_CACHE_DIR, exist_ok=True)
os.environ["TIKTOKEN_CACHE_DIR"] = TOKEN_CACHE_DIR
os.environ["DATA_GYM_CACHE_DIR"] = TOKEN_CACHE_DIR

# Force bird prompt/data routing before importing model modules.
gv.TASK_TYPE = "birdqa"
gv.TABLELLM_VERSION = f"{gv.VERSION_NUM}Ours-{gv.TASK_TYPE}-{gv.LLM_NAME}"

from experiment import Experiment
from boprep import MultiAgentDataPrep
from src.dataset import TQADataset
from src.model.agent import PhysicalImplementationSelector
from src.model.qamodel import NL2SQLer, run_din_sql_for_data, run_mcs_sql_for_data
from src.tools.binder_utils.evaluator import Evaluator
from src.tools.logger import Logger
from src.tools.utils import base_clean_dataframe, extract_answers, save_json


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
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00},
    "claude-haiku-4.5": {"input": 1.00, "output": 5.00},
    "claude-sonnet-4.6": {"input": 3.00, "output": 15.00},
}

TARGET_IDS = [
    "906-formula_1-moderate",
    "857-formula_1-simple",
    "328-toxicology-challenging",
    "825-superhero-moderate",
    "771-superhero-simple",
    "1305-thrombosis_prediction-moderate",
    "1279-thrombosis_prediction-moderate",
    "956-formula_1-simple",
    "83-california_schools-challenging",
    "208-toxicology-moderate",
    "519-card_games-simple",
    "1131-european_football_2-simple",
    "90-financial-simple",
    "785-superhero-simple",
    "13-california_schools-simple",
    "1175-thrombosis_prediction-moderate",
    "429-card_games-simple",
    "280-toxicology-moderate",
    "902-formula_1-simple",
    "319-toxicology-challenging",
    "1366-student_club-simple",
    "1503-debit_card_specializing-simple",
    "93-financial-moderate",
    "1521-debit_card_specializing-moderate",
    "242-toxicology-moderate",
    "896-formula_1-challenging",
    "320-toxicology-moderate",
    "30-california_schools-simple",
    "1532-debit_card_specializing-simple",
    "755-superhero-simple",
    "875-formula_1-simple",
    "788-superhero-challenging",
    "1457-student_club-challenging",
    "843-superhero-simple",
    "130-financial-moderate",
    "760-superhero-challenging",
    "276-toxicology-simple",
    "812-superhero-simple",
    "736-superhero-moderate",
    "723-superhero-moderate",
    "262-toxicology-simple",
    "1337-student_club-simple",
    "932-formula_1-simple",
    "1321-student_club-moderate",
    "1046-european_football_2-moderate",
    "1092-european_football_2-simple",
    "193-financial-moderate",
    "1395-student_club-moderate",
    "214-toxicology-simple",
    "71-california_schools-simple",
]

DATA_PATH = os.getenv("BIRD_DATA_PATH", getattr(gv, "BIRD_DATA_PATH", os.path.join(ROOT_DIR, "data", "BIRD")))
SPLIT = "dev"
SAMPLE_NUM = -1
SEED = 42
MAX_CASES = -1
REQUIRE_SQL_JOIN = 0
FROM_EVAL_JSON = ""
INCLUDE_IDS_FILE = ""
BASE_VERSION = ""
ESTIMATOR_RESULT_PATH = os.path.join(gv.TMP_DIR, "outputs", "operator_estimator.json")
AUGMENT_FALLBACK_ESTIMATOR_PATH = ""
SELECTION_BUDGET_USD = 0.008
SELECTION_COST_MODE = "expected"
ONLINE_QUALITY_KAPPA = 0.0
MAX_EXEC_RETRY = 1
DISABLED_IMPLS = ""
JOIN_IMPL = str(gv.JOIN_IMPL)
JOIN_MODEL = str(gv.LLM_NAME)
PLANNER_LLM = str(gv.LLM_NAME)
ONLINE_QUALITY_LLM = "gpt-5.1-codex-mini"
NL2SQL_LLM = "gpt-5.1-codex-mini"
NL2SQL_BACKEND = "din_sql"
NL2SQL_DIN_SQL_MAX_TOKENS = 1024
NL2SQL_DIN_SQL_MAX_RETRY = 1
CLEAN_COLNAME = 0
CLEAN_VALUE = 0
OUT_NAME = "physical_selection"


def _usage_snapshot(agent) -> Dict[str, int]:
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


def _usage_delta(before: Dict[str, int], after: Dict[str, int]) -> Dict[str, int]:
    return {
        "prompt_tokens": max(0, int(after.get("prompt_tokens", 0)) - int(before.get("prompt_tokens", 0))),
        "completion_tokens": max(0, int(after.get("completion_tokens", 0)) - int(before.get("completion_tokens", 0))),
        "total_tokens": max(0, int(after.get("total_tokens", 0)) - int(before.get("total_tokens", 0))),
        "num_calls": max(0, int(after.get("num_calls", 0)) - int(before.get("num_calls", 0))),
    }


def _token_cost_usd(model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    price = MODEL_PRICING_PER_1M.get(str(model_name), {"input": 0.0, "output": 0.0})
    return (
        float(prompt_tokens) * float(price["input"]) / 1_000_000.0
        + float(completion_tokens) * float(price["output"]) / 1_000_000.0
    )


def _aggregate_trace_tokens(traces: List[Dict[str, Any]]) -> Dict[str, int]:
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
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t, "num_calls": n}


def _execution_cost_from_traces(traces: List[Dict[str, Any]]) -> float:
    total = 0.0
    for tr in traces:
        if not isinstance(tr, dict):
            continue
        model = tr.get("model", "none")
        tok = tr.get("token_cost", {})
        total += _token_cost_usd(
            model_name=str(model),
            prompt_tokens=int(tok.get("prompt_tokens", 0) or 0),
            completion_tokens=int(tok.get("completion_tokens", 0) or 0),
        )
    return float(total)


def _find_failed_op_index(traces: List[Dict[str, Any]]) -> Optional[int]:
    for tr in traces:
        if isinstance(tr, dict) and "error" in tr:
            try:
                return int(tr.get("op_index"))
            except Exception:
                return None
    return None


def _sanitize_dirty_value_to_na(v: Any) -> Any:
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


def _disable_impls_in_selector(selector: PhysicalImplementationSelector, disabled_impl_ids: Set[str]) -> int:
    disabled = {str(x).strip().lower() for x in (disabled_impl_ids or set()) if str(x).strip()}
    if not disabled:
        return 0
    removed = 0
    for op_type, cands in list(selector.by_op.items()):
        keep = [c for c in cands if str(c.get("impl_id", "")).strip().lower() not in disabled]
        removed += max(0, len(cands) - len(keep))
        selector.by_op[op_type] = keep
    selector.by_op_impl_model = {
        k: v
        for k, v in selector.by_op_impl_model.items()
        if str(v.get("impl_id", "")).strip().lower() not in disabled
    }
    return removed


def _execute_plan_with_assignment(
    data,
    chains,
    assignment: Dict[int, Dict[str, Any]],
    mdp: MultiAgentDataPrep,
    join_impl: str,
    join_model: str,
):
    cur = copy.deepcopy(data)
    traces: List[Dict[str, Any]] = []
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
                    cur, op, impl_id=str(conf["impl_id"]), model_name=str(conf["model"])
                )
                trace.update(op_trace)
            elif op.type == "Normalize":
                conf = assignment.get(idx)
                if conf is None:
                    raise ValueError("E: missing assignment for Normalize operator.")
                cur, _, op_trace = mdp.normalize_impl_catalog.run(
                    cur, op, impl_id=str(conf["impl_id"]), model_name=str(conf["model"])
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
                conf = assignment.get(idx, {"impl_id": join_impl, "model": join_model})
                cur, _, op_trace = mdp.join_impl_catalog.run(
                    cur,
                    op,
                    impl_id=str(conf.get("impl_id", join_impl)),
                    model_name=str(conf.get("model", join_model)),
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


def _retry_once_failed_op(
    base_data,
    chains,
    assignment: Dict[int, Dict[str, Any]],
    selector: PhysicalImplementationSelector,
    mdp: MultiAgentDataPrep,
    budget: float,
    failed_traces: List[Dict[str, Any]],
    join_impl: str,
    join_model: str,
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

    cost_data = copy.deepcopy(base_data)
    try:
        if hasattr(mdp, "_align_tbl_for_first_operator"):
            cost_data = mdp._align_tbl_for_first_operator(cost_data, chains)
        if hasattr(selector, "_advance_estimation_data"):
            for prev_idx, prev_op in enumerate(chains[:failed_idx]):
                future_cols = set()
                if hasattr(selector, "_future_referenced_columns"):
                    future_cols = selector._future_referenced_columns(chains, prev_idx + 1)
                cost_data = selector._advance_estimation_data(
                    cost_data,
                    prev_op,
                    mdp=mdp,
                    future_cols=future_cols,
                )
    except Exception as e:
        raise ValueError(f"E: retry online cost estimation failed before op {failed_idx}: {e}")

    best_trial = None
    best_score = None
    for cand in cands:
        cand_impl = str(cand.get("impl_id", ""))
        cand_model = str(cand.get("model", ""))
        if cand_impl == cur_impl and cand_model == cur_model:
            continue

        trial_assignment = copy.deepcopy(assignment)
        trial_cost = float(selector._candidate_cost(cand, cost_data, op, mdp=mdp))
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

        key = (float(sum_log_q), -float(total_cost))
        if best_score is None or key > best_score:
            best_score = key
            best_trial = trial_assignment

    if best_trial is None:
        return None

    run_data, traces, exec_ok, err_msg = _execute_plan_with_assignment(
        data=base_data,
        chains=chains,
        assignment=best_trial,
        mdp=mdp,
        join_impl=join_impl,
        join_model=join_model,
    )
    return {
        "assignment": best_trial,
        "run_data": run_data,
        "traces": traces,
        "exec_ok": bool(exec_ok),
        "exec_error": str(err_msg),
    }


def _to_pipe_text(x: Any) -> str:
    if isinstance(x, list):
        return "|".join([str(v) for v in x])
    return str(x)


def _connect_readonly_sqlite(db_path: str):
    try:
        uri = Path(str(db_path)).resolve().as_uri() + "?mode=ro&immutable=1"
        return sqlite3.connect(uri, uri=True, timeout=30)
    except Exception:
        return sqlite3.connect(str(db_path), timeout=30)


def _gold_answer_from_sql(data) -> Tuple[str, str]:
    db_path = str(getattr(data, "db_path", "") or "")
    gold_sql = str(getattr(data, "gold_sql", "") or "")
    if len(db_path) == 0 or len(gold_sql) == 0:
        return "", ""

    conn = _connect_readonly_sqlite(db_path)
    try:
        gold_df = pd.read_sql_query(gold_sql, conn)
    finally:
        conn.close()
    return gold_sql, _to_pipe_text(extract_answers(gold_df))


def _append_din_sql_log(logger_file: str, data: Any, ret: Dict[str, Any], backend_name: str = "DIN-SQL") -> None:
    if not isinstance(logger_file, str) or len(logger_file.strip()) == 0:
        return
    try:
        logger = Logger(name="NL2SQLer", root=LOG_ROOT, log_file=logger_file.strip())
        raw = ret.get("raw_result", {}) if isinstance(ret, dict) else {}
        question = str(getattr(data, "question", ""))
        hint = str(getattr(data, "caption", getattr(data, "evidence", "")))
        db_id = str(getattr(data, "db_id", ""))
        data_id = str(getattr(data, "id", ""))

        backend_tag = str(backend_name).strip() if isinstance(backend_name, str) else "DIN-SQL"
        logger.log_message(level="debug", msg=f"/*************** {backend_tag} trace ***************/")
        logger.log_message(
            line_limit=True,
            level="debug",
            msg=f"Prompt: [{backend_tag}][Meta]\ndb_id`{db_id}\ndata_id`{data_id}\nQuestion`{question}\nHint`{hint}",
        )

        stage_pairs = [
            ("SchemaLinking", raw.get("schema_linking", "")),
            ("Classification", raw.get("classification", "")),
            ("SQLGeneration", raw.get("sql_generation", "")),
            ("SelfCorrection", raw.get("self_correction", "")),
            ("Selection", raw.get("selection_outputs", "")),
        ]
        for stage_name, stage_out in stage_pairs:
            if isinstance(stage_out, (list, dict)):
                stage_out = json.dumps(stage_out, ensure_ascii=False)
            if not isinstance(stage_out, str) or len(stage_out.strip()) == 0:
                continue
            logger.log_message(
                line_limit=True,
                level="debug",
                msg=f"Prompt: [{backend_tag}][{stage_name}] Question: {question}",
            )
            logger.log_message(line_limit=True, level="debug", msg=f"Output: {stage_out}")

        final_info = {
            "schema_links": raw.get("schema_links", []),
            "db_uri": raw.get("db_uri", ""),
            "final_sql": ret.get("sql", ""),
            "pred_answer": ret.get("pred_answer", ""),
            "error": ret.get("error", ""),
            "token_cost": ret.get("token_cost", {}),
            "runtime": ret.get("runtime", 0.0),
        }
        logger.log_message(
            line_limit=True,
            level="debug",
            msg=f"Output: [{backend_tag}][Final] {json.dumps(final_info, ensure_ascii=False)}",
        )
    except Exception:
        return


def _is_sql_likely_incomplete(sql_text: Any) -> bool:
    s = str(sql_text or "").strip()
    if len(s) == 0:
        return True
    if s.lower() == "select 1":
        return True
    if s.count("(") != s.count(")"):
        return True
    low = s.lower().rstrip(";").strip()
    tail_tokens = (
        " where",
        " and",
        " or",
        " in",
        " like",
        " between",
        " join",
        " on",
        " group by",
        " order by",
        " having",
        " cast(",
        " max(",
        " min(",
        " avg(",
        " sum(",
        " count(",
        " select",
        " from",
    )
    return any(low.endswith(tok) for tok in tail_tokens)


def _should_retry_din_sql(ret: Dict[str, Any]) -> bool:
    if not isinstance(ret, dict):
        return True
    err = str(ret.get("error", "") or "").strip()
    sql = str(ret.get("sql", "") or "").strip()
    if len(err) > 0:
        return True
    if _is_sql_likely_incomplete(sql):
        return True
    return False


def _nl2sql_predict(
    prepared_data,
    llm_name: str,
    backend: str,
    logger_file: str,
    din_sql_max_tokens: int,
    din_sql_max_retry: int,
) -> Tuple[str, str, str, Dict[str, int], float, Dict[str, Any]]:
    chosen_backend = str(backend).strip().lower()
    if chosen_backend == "din_sql":
        t0 = time.time()
        try:
            attempts = max(0, int(din_sql_max_retry)) + 1
            max_toks = max(256, int(din_sql_max_tokens))
            merged_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_calls": 0}
            last_ret: Dict[str, Any] = {}
            din_trace: Dict[str, Any] = {}
            for attempt in range(attempts):
                cur_max_toks = int(max_toks * (1.5 ** attempt))
                ret = run_din_sql_for_data(
                    data=copy.deepcopy(prepared_data),
                    llm_name=llm_name,
                    mode="prepared",
                    prepared_sqlite_dir=os.path.join(gv.TMP_DIR, "din_sql_prepared"),
                    max_tokens=cur_max_toks,
                )
                _append_din_sql_log(logger_file=logger_file, data=prepared_data, ret=ret, backend_name=f"DIN-SQL@{cur_max_toks}")
                tok = ret.get(
                    "token_cost",
                    {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_calls": 0},
                )
                for k in merged_usage.keys():
                    merged_usage[k] = int(merged_usage.get(k, 0) or 0) + int(tok.get(k, 0) or 0)
                last_ret = ret if isinstance(ret, dict) else {}
                din_trace = last_ret.get("raw_result", {}) if isinstance(last_ret.get("raw_result", {}), dict) else {}
                if not _should_retry_din_sql(last_ret):
                    break
            token_cost = merged_usage
            return (
                str(last_ret.get("sql", "")),
                str(last_ret.get("pred_answer", "")),
                str(last_ret.get("error", "")),
                token_cost,
                float(time.time() - t0),
                din_trace if isinstance(din_trace, dict) else {},
            )
        except Exception as e:
            return (
                "",
                "",
                str(e),
                {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_calls": 0},
                float(time.time() - t0),
                {"backend": "din_sql", "error": str(e)},
            )

    if chosen_backend == "mcs_sql":
        t0 = time.time()
        try:
            ret = run_mcs_sql_for_data(
                data=copy.deepcopy(prepared_data),
                llm_name=llm_name,
                mode="prepared",
                prepared_sqlite_dir=os.path.join(gv.TMP_DIR, "mcs_sql_prepared"),
            )
            token_cost = ret.get(
                "token_cost",
                {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_calls": 0},
            )
            _append_din_sql_log(logger_file=logger_file, data=prepared_data, ret=ret, backend_name="MCS-SQL")
            mcs_trace = ret.get("raw_result", {}) if isinstance(ret, dict) else {}
            return (
                str(ret.get("sql", "")),
                str(ret.get("pred_answer", "")),
                str(ret.get("error", "")),
                token_cost,
                float(ret.get("runtime", time.time() - t0)),
                mcs_trace if isinstance(mcs_trace, dict) else {},
            )
        except Exception as e:
            return (
                "",
                "",
                str(e),
                {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_calls": 0},
                float(time.time() - t0),
                {"backend": "mcs_sql", "error": str(e)},
            )

    nl2sqler = NL2SQLer(
        llm_name=llm_name,
        logger_file=logger_file,
        mode="prep",
    )
    usage_before = _usage_snapshot(nl2sqler)
    t0 = time.time()
    try:
        sql, pro_tbl = nl2sqler.process(data=prepared_data)
        pred = _to_pipe_text(extract_answers(pro_tbl))
        usage_after = _usage_snapshot(nl2sqler)
        token_cost = _usage_delta(usage_before, usage_after)
        return str(sql), str(pred), "", token_cost, float(time.time() - t0), {"backend": "nl2sqler"}
    except Exception as e:
        sql = str(getattr(nl2sqler, "sql", ""))
        pred = _to_pipe_text(getattr(nl2sqler, "ans", ""))
        usage_after = _usage_snapshot(nl2sqler)
        token_cost = _usage_delta(usage_before, usage_after)
        return sql, pred, str(e), token_cost, float(time.time() - t0), {"backend": "nl2sqler", "error": str(e)}


def _qa_success_for_online_quality(
    data,
    llm_name: str,
    backend: str,
    din_sql_max_tokens: int,
    din_sql_max_retry: int,
) -> Tuple[int, str]:
    evaluator = Evaluator()

    _, pred_text, _, _, _, _ = _nl2sql_predict(
        prepared_data=copy.deepcopy(data),
        llm_name=llm_name,
        backend=backend,
        logger_file=f"online_quality_{gv.TABLELLM_VERSION}.log",
        din_sql_max_tokens=int(din_sql_max_tokens),
        din_sql_max_retry=int(din_sql_max_retry),
    )
    pred_text = _to_pipe_text(pred_text)

    _, gold_ans = _gold_answer_from_sql(data)
    if len(gold_ans) == 0:
        gold_ans = _to_pipe_text(getattr(data, "label", ""))

    ok = evaluator.evaluate(
        pred_text.split("|") if isinstance(pred_text, str) else pred_text,
        gold_ans.split("|") if isinstance(gold_ans, str) else gold_ans,
        "wikitq",
        allow_semantic=True,
        question=getattr(data, "question", ""),
    )
    return (1 if ok else 0), str(pred_text)


def _load_eval_case_ids(eval_json_path: str) -> List[str]:
    if not isinstance(eval_json_path, str) or len(eval_json_path.strip()) == 0:
        return []
    if not os.path.exists(eval_json_path):
        raise FileNotFoundError(f"E: eval json not found: {eval_json_path}")
    with open(eval_json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    results = payload.get("results", []) if isinstance(payload, dict) else []
    out: List[str] = []
    for rec in results:
        if not isinstance(rec, dict):
            continue
        data_id = str(rec.get("data_id", "")).strip()
        if len(data_id) == 0:
            continue
        out.append(data_id)
    return out


def _load_ids_from_file(path: str) -> List[str]:
    if not isinstance(path, str) or len(path.strip()) == 0:
        return []
    if not os.path.exists(path):
        raise FileNotFoundError(f"E: include_ids_file not found: {path}")
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            txt = str(line).strip()
            if len(txt) == 0 or txt.startswith("#"):
                continue
            out.append(txt)
    return out


def _parse_disabled_impls(disabled_impls: str) -> Set[str]:
    if not isinstance(disabled_impls, str):
        return set()
    return {x.strip().lower() for x in disabled_impls.split(",") if len(x.strip()) > 0}


def _sanitize_tag(x: str) -> str:
    s = str(x).strip()
    if len(s) == 0:
        return "none"
    out = []
    for ch in s:
        if ch.isalnum() or ch in {"-", "_"}:
            out.append(ch)
        else:
            out.append("-")
    return "".join(out)


def _normalize_bird_data_id(raw_id: str, split: str) -> str:
    s = str(raw_id).strip()
    if len(s) == 0:
        return ""
    if s.startswith("bird-"):
        return s
    m = re.match(r"^(\d+)-(.+)-(simple|moderate|challenging)$", s, flags=re.IGNORECASE)
    if m is None:
        return s
    qid = str(int(m.group(1)))
    db_id = str(m.group(2)).strip()
    split_norm = str(split).strip().lower()
    if split_norm in {"test", "dev", "valid"}:
        split_norm = "dev"
    elif split_norm == "train":
        split_norm = "train"
    else:
        split_norm = "dev"
    return f"bird-{split_norm}-{db_id}-{qid}"


def main():
    args = argparse.Namespace(
        data_path=DATA_PATH,
        split=SPLIT,
        sample_num=SAMPLE_NUM,
        seed=SEED,
        max_cases=MAX_CASES,
        require_sql_join=REQUIRE_SQL_JOIN,
        from_eval_json=FROM_EVAL_JSON,
        include_ids_file=INCLUDE_IDS_FILE,
        target_ids=",".join(TARGET_IDS),
        base_version=BASE_VERSION,
        estimator_result_path=ESTIMATOR_RESULT_PATH,
        augment_fallback_estimator_path=AUGMENT_FALLBACK_ESTIMATOR_PATH,
        selection_budget_usd=SELECTION_BUDGET_USD,
        selection_cost_mode=SELECTION_COST_MODE,
        online_quality_kappa=ONLINE_QUALITY_KAPPA,
        max_exec_retry=MAX_EXEC_RETRY,
        disabled_impls=DISABLED_IMPLS,
        join_impl=JOIN_IMPL,
        join_model=JOIN_MODEL,
        planner_llm=PLANNER_LLM,
        online_quality_llm=ONLINE_QUALITY_LLM,
        nl2sql_llm=NL2SQL_LLM,
        nl2sql_backend=NL2SQL_BACKEND,
        nl2sql_din_sql_max_tokens=NL2SQL_DIN_SQL_MAX_TOKENS,
        nl2sql_din_sql_max_retry=NL2SQL_DIN_SQL_MAX_RETRY,
        clean_colname=CLEAN_COLNAME,
        clean_value=CLEAN_VALUE,
        out_name=OUT_NAME,
    )

    print(f"[path] runtime_env: {RUNTIME_ENV}")
    print(f"[path] BIRD data root: {args.data_path}")
    print(f"[path] tmp/output root: {gv.TMP_DIR}")
    print(f"[path] log root: {LOG_ROOT}")
    print(f"[path] OpenAI key file: {gv.OPENAI_KEY_FILE}")

    random.seed(int(args.seed))

    include_ids: List[str] = []
    if isinstance(args.from_eval_json, str) and len(args.from_eval_json.strip()) > 0:
        include_ids.extend(_load_eval_case_ids(args.from_eval_json.strip()))
    if isinstance(args.include_ids_file, str) and len(args.include_ids_file.strip()) > 0:
        include_ids.extend(_load_ids_from_file(args.include_ids_file.strip()))
    if isinstance(args.target_ids, str) and len(args.target_ids.strip()) > 0:
        include_ids.extend([x.strip() for x in args.target_ids.split(",") if len(x.strip()) > 0])

    include_ids_norm: List[str] = []
    for _id in include_ids:
        nid = _normalize_bird_data_id(_id, split=args.split)
        if len(nid) > 0:
            include_ids_norm.append(nid)
    include_ids.extend(include_ids_norm)

    include_ids_unique = []
    include_ids_seen = set()
    for x in include_ids:
        if x not in include_ids_seen:
            include_ids_seen.add(x)
            include_ids_unique.append(x)
    include_ids = include_ids_unique

    if len(include_ids) > 0:
        ds = TQADataset(dataset_name="bird_qa")
        ds.load_data(
            data_path=args.data_path,
            split=args.split,
            sample_num=-1,
            seed=int(args.seed),
            require_sql_join=bool(int(args.require_sql_join)),
            include_data_ids=set(include_ids),
        )
        datas = ds.train_data if args.split == "train" else ds.test_unseen_data
    else:
        exp = Experiment(mulprocess_cnt=gv.MULPROCESS_CNT, llm_name=str(gv.LLM_NAME))
        datas = exp.load_datas(sample_num=-1, split=args.split)

    loaded_after_filter = len(datas)
    missing_from_include = 0
    if len(include_ids) > 0:
        id2data = {str(getattr(d, "id", "")).strip(): d for d in datas}
        selected_datas = []
        for did in include_ids:
            d = id2data.get(did, None)
            if d is None:
                missing_from_include += 1
                continue
            selected_datas.append(d)
        datas = selected_datas
    if int(args.max_cases) > 0:
        datas = datas[: int(args.max_cases)]

    print("selected:", len(datas))
    print("missing_from_include:", int(missing_from_include))
    print("selected_ids:", [str(getattr(d, "id", "")) for d in datas])

    planner_llm = str(args.planner_llm).strip() if len(str(args.planner_llm).strip()) > 0 else str(gv.LLM_NAME)
    join_model = str(args.join_model).strip() if len(str(args.join_model).strip()) > 0 else planner_llm
    if len(str(args.base_version).strip()) > 0:
        base_version = str(args.base_version).strip()
    else:
        case_count = int(len(include_ids)) if len(include_ids) > 0 else int(len(datas))
        base_version = gv.TABLELLM_VERSION + f"_150_B_{float(args.selection_budget_usd)}"

    estimator_result_path = str(args.estimator_result_path).strip()
    if not os.path.exists(estimator_result_path):
        raise FileNotFoundError(f"E: estimator result file not found: {estimator_result_path}")
    augment_fallback_estimator_path = str(args.augment_fallback_estimator_path).strip()
    if len(augment_fallback_estimator_path) == 0:
        est_dir = os.path.dirname(estimator_result_path)
        est_abs = os.path.abspath(estimator_result_path)
        auto_candidates = [
            os.path.join(est_dir, "operator_estimator_bird.json"),
            os.path.join(est_dir, "operator_estimator.json"),
        ]
        for cand in auto_candidates:
            if os.path.abspath(cand) == est_abs:
                continue
            if os.path.exists(cand):
                augment_fallback_estimator_path = cand
                print(f"[selector] auto fallback estimator: {augment_fallback_estimator_path}")
                break
    if len(augment_fallback_estimator_path) > 0 and not os.path.exists(augment_fallback_estimator_path):
        print(f"[selector] augment fallback estimator not found: {augment_fallback_estimator_path}")
        augment_fallback_estimator_path = ""

    selector = PhysicalImplementationSelector(
        estimator_result_path=estimator_result_path,
        augment_fallback_estimator_path=augment_fallback_estimator_path,
        cost_mode=str(args.selection_cost_mode).strip(),
        kappa=float(args.online_quality_kappa),
    )
    merge_info = getattr(selector, "estimator_merge_info", {})
    if bool(merge_info.get("fallback_used", merge_info.get("augment_fallback_used", False))):
        print(
            "[selector] fallback merged: "
            f"quality+={int(merge_info.get('fallback_added_quality', merge_info.get('augment_fallback_added_quality', 0)))}, "
            f"cost+={int(merge_info.get('fallback_added_cost', merge_info.get('augment_fallback_added_cost', 0)))}, "
            f"quality_by_op={merge_info.get('fallback_added_quality_by_op', {})}, "
            f"cost_by_op={merge_info.get('fallback_added_cost_by_op', {})}, "
            f"fallback={merge_info.get('fallback_path', merge_info.get('augment_fallback_path', ''))}"
        )
    disabled_impl_ids = _parse_disabled_impls(args.disabled_impls)
    removed_impl_cnt = _disable_impls_in_selector(selector, disabled_impl_ids)
    if removed_impl_cnt > 0:
        print(f"[selector] disabled impl_ids={sorted(disabled_impl_ids)}; removed_candidates={removed_impl_cnt}")

    mdp = MultiAgentDataPrep(
        llm_name=planner_llm,
        logger_root=LOG_ROOT,
        logger_file=f"mula_tabpro_v{base_version}.log",
    )

    out_dir = os.path.join(gv.TMP_DIR, "outputs")
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    out_prefix = str(args.out_name).strip() if len(str(args.out_name).strip()) > 0 else "physical_selection"
    selection_path = os.path.join(out_dir, f"{out_prefix}_v{base_version}.json")
    processed_data_path = os.path.join(out_dir, f"{out_prefix}_v{base_version}_processed_data.pkl")
    online_quality_state_path = os.path.join(out_dir, f"{out_prefix}_v{base_version}_online_quality_state.json")

    processed_datas = []
    selection_logs: Dict[str, Any] = {}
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

    processed_data_ids = set([str(getattr(d, "id", "")) for d in processed_datas if hasattr(d, "id")])

    def _save_checkpoint():
        save_json(selection_logs, selection_path)
        with open(processed_data_path, "wb") as f:
            pkl.dump(processed_datas, f)
        save_json(selector.get_online_quality_state(), online_quality_state_path)

    for data in datas:
        data_id = str(getattr(data, "id", ""))
        if data_id in selection_logs and data_id in processed_data_ids:
            continue

        prep_t0 = time.perf_counter()
        base_data = copy.deepcopy(data)
        base_data.tbl, _ = base_clean_dataframe(
            base_data.tbl,
            colname_cleaning=bool(int(args.clean_colname)),
            value_cleaning=bool(int(args.clean_value)),
            column_differ_keyword=True,
            value_standardization=True,
            numeralize=True,
            dataformat=False,
        )

        planner_model = getattr(getattr(mdp.planner, "gpt", None), "model", planner_llm)
        planner_before = _usage_snapshot(mdp.planner)
        planner_t0 = time.perf_counter()
        try:
            candidate_plans = mdp.planner.process(base_data)
        except Exception as e:
            planner_runtime_sec = time.perf_counter() - planner_t0
            planner_after = _usage_snapshot(mdp.planner)
            planner_token_usage = _usage_delta(planner_before, planner_after)
            planner_cost_usd = _token_cost_usd(
                model_name=str(planner_model),
                prompt_tokens=planner_token_usage["prompt_tokens"],
                completion_tokens=planner_token_usage["completion_tokens"],
            )

            processed_datas.append(base_data)
            processed_data_ids.add(data_id)
            selection_logs[data_id] = {
                "status": "planner_failed",
                "budget_usd": float(args.selection_budget_usd),
                "candidate_plan_count": 0,
                "planner_error": str(e),
                "planner_model": str(planner_model),
                "planner_runtime_sec": planner_runtime_sec,
                "planner_token_usage": planner_token_usage,
                "planner_cost_usd": planner_cost_usd,
                "execution_runtime_sec": 0.0,
                "execution_token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_calls": 0},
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
            model_name=str(planner_model),
            prompt_tokens=planner_token_usage["prompt_tokens"],
            completion_tokens=planner_token_usage["completion_tokens"],
        )

        candidate_plans = [p for p in candidate_plans if len(p.get("logical_ops", [])) > 0]
        if len(candidate_plans) == 0:
            processed_datas.append(base_data)
            processed_data_ids.add(data_id)
            selection_logs[data_id] = {
                "status": "no_plan",
                "budget_usd": float(args.selection_budget_usd),
                "candidate_plan_count": 0,
                "planner_model": str(planner_model),
                "planner_runtime_sec": planner_runtime_sec,
                "planner_token_usage": planner_token_usage,
                "planner_cost_usd": planner_cost_usd,
                "execution_runtime_sec": 0.0,
                "execution_token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_calls": 0},
                "execution_cost_usd": 0.0,
                "data_prep_total_cost_usd": planner_cost_usd,
                "data_prep_time_sec": time.perf_counter() - prep_t0,
            }
            _save_checkpoint()
            continue

        chosen = selector.select_from_candidate_plans(
            candidate_plans,
            budget=float(args.selection_budget_usd),
            data=base_data,
            mdp=mdp,
        )
        if chosen is None:
            processed_datas.append(base_data)
            processed_data_ids.add(data_id)
            selection_logs[data_id] = {
                "status": "selection_failed",
                "budget_usd": float(args.selection_budget_usd),
                "candidate_plan_count": len(candidate_plans),
                "planner_model": str(planner_model),
                "planner_runtime_sec": planner_runtime_sec,
                "planner_token_usage": planner_token_usage,
                "planner_cost_usd": planner_cost_usd,
                "execution_runtime_sec": 0.0,
                "execution_token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_calls": 0},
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

        try:
            base_data = mdp._align_tbl_for_first_operator(base_data, chains)
        except Exception:
            pass

        exec_t0 = time.perf_counter()
        run_data, traces, exec_ok, err_msg = _execute_plan_with_assignment(
            data=base_data,
            chains=chains,
            assignment=assignment,
            mdp=mdp,
            join_impl=str(args.join_impl).strip(),
            join_model=join_model,
        )
        execution_attempts = [
            {
                "assignment": copy.deepcopy(assignment),
                "traces": copy.deepcopy(traces),
                "exec_ok": bool(exec_ok),
                "exec_error": str(err_msg),
            }
        ]

        if (not exec_ok) and int(args.max_exec_retry) >= 1:
            retry_ret = _retry_once_failed_op(
                base_data=base_data,
                chains=chains,
                assignment=assignment,
                selector=selector,
                mdp=mdp,
                budget=float(args.selection_budget_usd),
                failed_traces=traces,
                join_impl=str(args.join_impl).strip(),
                join_model=join_model,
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
            processed_data_ids.add(data_id)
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
            processed_data_ids.add(data_id)

        qa_success = 0
        qa_pred = ""
        qa_error = ""
        if prepared_for_qa is not None:
            try:
                qa_success, qa_pred = _qa_success_for_online_quality(
                    prepared_for_qa,
                    llm_name=str(args.nl2sql_llm).strip(),
                    backend=str(args.nl2sql_backend).strip(),
                    din_sql_max_tokens=int(args.nl2sql_din_sql_max_tokens),
                    din_sql_max_retry=int(args.nl2sql_din_sql_max_retry),
                )
            except Exception as e:
                qa_success = 0
                qa_error = str(e)
        try:
            selector.update_online_quality_feedback(chains, final_assignment, qa_success=qa_success)
        except Exception as e:
            if len(qa_error) == 0:
                qa_error = f"online_quality_update_failed: {e}"

        selection_logs[data_id] = {
            "status": status,
            "budget_usd": float(args.selection_budget_usd),
            "candidate_plan_count": len(candidate_plans),
            "planner_model": str(planner_model),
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
            "online_quality_kappa": float(args.online_quality_kappa),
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

    processed_map = {str(getattr(d, "id", "")): d for d in processed_datas if hasattr(d, "id")}
    evaluator = Evaluator()

    run_version = f"{base_version}_run_nl2sql"
    nl2sql_logger_file = f"mula_tabpro_v{run_version}.log"
    qa_results_path = os.path.join(out_dir, f"result_v{run_version}.json")
    eval_results_path = os.path.join(out_dir, f"eval_results_v{run_version}.json")

    results: List[Dict[str, Any]] = []
    stats = {
        "total": 0,
        "prep_ok": 0,
        "prep_failed": 0,
        "nl2sql_failed": 0,
        "answered_correctly": 0,
        "matched_with_gold": 0,
    }

    t0 = time.time()
    for data in datas:
        data_id = str(getattr(data, "id", ""))
        prepared = processed_map.get(data_id, copy.deepcopy(data))
        prep_log = selection_logs.get(data_id, {})
        prep_status = str(prep_log.get("status", "missing"))

        rec: Dict[str, Any] = {
            "data_id": data_id,
            "db_id": str(getattr(data, "db_id", "")),
            "question": str(getattr(data, "question", "")),
            "prep_status": prep_status,
        }
        stats["total"] += 1
        if prep_status == "ok":
            stats["prep_ok"] += 1
        else:
            stats["prep_failed"] += 1

        pred_sql, pred_ans, nl2sql_err, nl2sql_token_cost, nl2sql_runtime, nl2sql_trace = _nl2sql_predict(
            prepared_data=prepared,
            llm_name=str(args.nl2sql_llm).strip(),
            backend=str(args.nl2sql_backend).strip(),
            logger_file=nl2sql_logger_file,
            din_sql_max_tokens=int(args.nl2sql_din_sql_max_tokens),
            din_sql_max_retry=int(args.nl2sql_din_sql_max_retry),
        )
        rec["pred_sql"] = pred_sql
        rec["pred_answer"] = pred_ans
        rec["nl2sql_error"] = nl2sql_err
        rec["nl2sql_token_cost"] = nl2sql_token_cost
        rec["nl2sql_runtime"] = float(nl2sql_runtime)
        rec["nl2sql_trace"] = nl2sql_trace if isinstance(nl2sql_trace, dict) else {}
        if len(nl2sql_err) > 0:
            stats["nl2sql_failed"] += 1

        gold_sql, gold_ans = _gold_answer_from_sql(data)
        rec["gold_sql"] = gold_sql
        rec["gold_answer"] = gold_ans

        match = False
        if len(gold_ans) > 0 and len(pred_ans) > 0:
            try:
                match = evaluator.evaluate(
                    pred_ans.split("|"),
                    gold_ans.split("|"),
                    "wikitq",
                    allow_semantic=True,
                    question=rec["question"],
                )
            except Exception:
                match = False
        rec["answer_correct"] = bool(match)
        rec["answer_match_gold"] = bool(match)
        rec["answer_eval_mode"] = "generated_sql_answer_vs_gold_sql_answer_semantic_wikitq_style"
        if match:
            stats["answered_correctly"] += 1
            stats["matched_with_gold"] += 1

        rec["status"] = "ok" if len(nl2sql_err) == 0 else "nl2sql_failed"
        results.append(rec)

    duration = time.time() - t0
    payload = {
        "meta": {
            "task_type": gv.TASK_TYPE,
            "data_path": args.data_path,
            "split": args.split,
            "sample_num": int(args.sample_num),
            "seed": int(args.seed),
            "max_cases": int(args.max_cases),
            "require_sql_join": bool(int(args.require_sql_join)),
            "loaded_after_filter": int(loaded_after_filter),
            "source_eval_json": str(args.from_eval_json).strip(),
            "include_ids_file": str(args.include_ids_file).strip(),
            "include_ids_count": int(len(include_ids)),
            "missing_from_include": int(missing_from_include),
            "base_version": base_version,
            "run_version": run_version,
            "estimator_result_path": estimator_result_path,
            "augment_fallback_estimator_path": augment_fallback_estimator_path,
            "estimator_merge_info": merge_info,
            "selection_budget_usd": float(args.selection_budget_usd),
            "selection_cost_mode": str(args.selection_cost_mode).strip(),
            "online_quality_kappa": float(args.online_quality_kappa),
            "max_exec_retry": int(args.max_exec_retry),
            "disabled_impls": sorted(list(disabled_impl_ids)),
            "planner_llm": planner_llm,
            "join_impl": str(args.join_impl).strip(),
            "join_model": join_model,
            "online_quality_llm": str(args.nl2sql_llm).strip(),
            "online_quality_backend": str(args.nl2sql_backend).strip(),
            "nl2sql_llm": str(args.nl2sql_llm).strip(),
            "nl2sql_backend": str(args.nl2sql_backend).strip(),
            "nl2sql_din_sql_max_tokens": int(args.nl2sql_din_sql_max_tokens),
            "nl2sql_din_sql_max_retry": int(args.nl2sql_din_sql_max_retry),
            "selection_log_file": os.path.basename(selection_path),
            "processed_data_file": os.path.basename(processed_data_path),
            "online_quality_state_file": os.path.basename(online_quality_state_path),
            "nl2sql_log_file": nl2sql_logger_file,
            "time_sec_eval_only": float(duration),
        },
        "stats": stats,
        "results": results,
    }
    save_json(payload, qa_results_path)

    eval_results = {
        "correct": int(stats.get("matched_with_gold", 0)),
        "total": int(stats.get("total", 0)),
        "accuracy": 0.0,
    }
    if eval_results["total"] > 0:
        eval_results["accuracy"] = float(eval_results["correct"]) / float(eval_results["total"])
    save_json(eval_results, eval_results_path)

    print(f"[bird-fixed-ids] selection logs: {selection_path}")
    print(f"[bird-fixed-ids] processed data: {processed_data_path}")
    print(f"[bird-fixed-ids] eval saved: {qa_results_path}")
    print(f"[bird-fixed-ids] eval_result saved: {eval_results_path}")
    print(f"[bird-fixed-ids] stats: {json.dumps(stats, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
