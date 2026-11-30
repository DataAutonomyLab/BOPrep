import os
import sys
import copy
import json
import pickle as pkl
import time
import re
import sqlite3
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import experiment as experiment_module
from experiment import Experiment
from global_values import MULPROCESS_CNT, LLM_NAME, TABLELLM_VERSION, TASK_TYPE, TMP_DIR, JOIN_IMPL
from boprep import MultiAgentDataPrep
from src.model.agent.nl2sqler import NL2SQLer
from src.model.agent import PhysicalImplementationSelector
from src.tools.binder_utils.evaluator import Evaluator
from src.tools.logger import Logger
from src.tools.utils import base_clean_dataframe, extract_answers, save_json

experiment_module.NL2SQLer = NL2SQLer
experiment_module.Logger = Logger


# Optional manual override. If empty, IDs are loaded from physical_selection_v{base_version}.json.
#TARGET_IDS = set()

TARGET_IDS = {
    'nu-10', 'nu-38', 'nu-125', 'nu-153', 'nu-160', 'nu-202', 'nu-204', 'nu-224', 'nu-290', 'nu-317',
    'nu-320', 'nu-359', 'nu-372', 'nu-376', 'nu-416', 'nu-427', 'nu-428', 'nu-440', 'nu-447', 'nu-470',
    'nu-481', 'nu-574', 'nu-576', 'nu-577', 'nu-603', 'nu-609', 'nu-631', 'nu-647', 'nu-687', 'nu-691',
    'nu-696', 'nu-714', 'nu-719', 'nu-758', 'nu-816', 'nu-845', 'nu-903', 'nu-941', 'nu-945', 'nu-963',
    'nu-966', 'nu-992', 'nu-1009', 'nu-1013', 'nu-1016', 'nu-1059', 'nu-1066', 'nu-1125', 'nu-1138', 'nu-1150',
    'nu-1170', 'nu-1189', 'nu-1194', 'nu-1209', 'nu-1268', 'nu-1272', 'nu-1295', 'nu-1304', 'nu-1338', 'nu-1373',
    'nu-1374', 'nu-1391', 'nu-1409', 'nu-1436', 'nu-1471', 'nu-1483', 'nu-1498', 'nu-1511', 'nu-1550', 'nu-1558',
    'nu-1616', 'nu-1623', 'nu-1634', 'nu-1652', 'nu-1673', 'nu-1676', 'nu-1691', 'nu-1699', 'nu-1703', 'nu-1707',
    'nu-1709', 'nu-1753', 'nu-1762', 'nu-1775', 'nu-1792', 'nu-1798', 'nu-1801', 'nu-1817', 'nu-1847', 'nu-1858',
    'nu-1897', 'nu-1914', 'nu-1954', 'nu-1965', 'nu-1966', 'nu-2008', 'nu-2012', 'nu-2028', 'nu-2041', 'nu-2049',
    'nu-2138', 'nu-2202', 'nu-2209', 'nu-2266', 'nu-2276', 'nu-2279', 'nu-2292', 'nu-2337', 'nu-2360', 'nu-2366',
    'nu-2374', 'nu-2392', 'nu-2437', 'nu-2530', 'nu-2555', 'nu-2558', 'nu-2571', 'nu-2592', 'nu-2619', 'nu-2646',
    'nu-2651', 'nu-2663', 'nu-2679', 'nu-2691', 'nu-2700', 'nu-2832', 'nu-2848', 'nu-2858', 'nu-2871', 'nu-2879',
    'nu-2887', 'nu-2898', 'nu-2901', 'nu-2923', 'nu-2945', 'nu-2946', 'nu-2972', 'nu-2989', 'nu-2994', 'nu-3014',
    'nu-3054', 'nu-3059', 'nu-3080', 'nu-3096', 'nu-3107', 'nu-3146', 'nu-3152', 'nu-3157', 'nu-3163', 'nu-3167',
    'nu-3181', 'nu-3260', 'nu-3278', 'nu-3301', 'nu-3360', 'nu-3406', 'nu-3452', 'nu-3467', 'nu-3491', 'nu-3524',
    'nu-3549', 'nu-3562', 'nu-3590', 'nu-3608', 'nu-3622', 'nu-3637', 'nu-3677', 'nu-3690', 'nu-3827', 'nu-3834',
    'nu-3835', 'nu-3838', 'nu-3862', 'nu-3876', 'nu-3916', 'nu-3924', 'nu-3936', 'nu-3956', 'nu-3974', 'nu-3981',
    'nu-4008', 'nu-4042', 'nu-4050', 'nu-4062', 'nu-4068', 'nu-4088', 'nu-4093', 'nu-4100', 'nu-4111', 'nu-4112',
    'nu-4136', 'nu-4137', 'nu-4163', 'nu-4166', 'nu-4168', 'nu-4195', 'nu-4203', 'nu-4297', 'nu-4302', 'nu-4342',
}



ESTIMATOR_RESULT_PATH = os.path.join(TMP_DIR, "outputs", f"operator_estimator.json")
SELECTION_BUDGET_USD = 0.002
SELECTION_COST_MODE = "expected"
NL2SQL_LLM_NAME = "gpt-5.1-codex-mini"
MAX_EXEC_RETRY = 1
ONLINE_QUALITY_KAPPA = 0.0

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


def main():
    exp = Experiment(mulprocess_cnt=MULPROCESS_CNT, llm_name=LLM_NAME)
    base_version = TABLELLM_VERSION + "_600_B_0.016"
    target_ids = _load_target_ids_from_selection_json(base_version)

    # Load full split to avoid random sampling, then filter by target IDs.
    datas = exp.load_datas(sample_num=-1)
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
    main()
