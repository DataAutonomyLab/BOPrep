import argparse
import copy
import json
import math
import os
import random
import sqlite3
import sys
from typing import Any, Dict, List, Tuple
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CURRENT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from global_values import (
    AUGMENT_IMPL,
    CODEGEN_SELF_CORRECTION_MAX_ATTEMPTS,
    CODEGEN_MODEL_CANDIDATES,
    DEFAULT_ROW_CUT,
    DIRECT_CRITIC_REFINE_MAX_CALLS,
    LLM_DIRECT_MODEL_CANDIDATES,
    LLM_NAME,
    MAX_ERR_RAISE_CNT,
    MAX_INPUT_LIMIT,
    MAX_OUTPUT_LIMIT,
    NORMALIZE_IMPL,
    JOIN_IMPL,
    TABLELLM_VERSION,
    TASK_TYPE,
    TMP_DIR,
)
from boprep import MultiAgentDataPrep
from scripts.experiment import Experiment
from src.model.qamodel import NL2SQLer
from src.tools.binder_utils.evaluator import Evaluator
from src.tools.utils import (
    base_clean_dataframe,
    cal_tokens,
    df_to_str_columns_add_quo,
    extract_answers,
    save_json,
)


PLAN_TYPES = {
    ("Augment",),
    ("Normalize",),
    ("Augment", "Filter"),
    ("Normalize", "Filter"),
}

IMPL_IDS = [
    "direct_reasoning",
    "direct_critic_refine",
    "direct_codegen",
    "codegen_self_correction",
    "param_generation",
    "param_generation_self_correction",
]

DIRECT_IMPL_IDS = {
    "direct_reasoning",
    "direct_critic_refine",
}

# Pricing in USD per 1M tokens.
# Keep this file-local so profiling can be reproduced without touching runtime defaults.
MODEL_PRICING_PER_1M = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
    "gpt-5.1-codex-mini": {"input": 0.25, "output": 2.00},
    "gpt-5.1-codex": {"input": 1.25, "output": 10.00},
    "gpt-5.3-codex": {"input": 1.75, "output": 14.00},
    # Keep this alias priced to mini tier so estimator does not default to zero cost.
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
    "claude-sonnet-4-6": {"input": 3.00, "output": 15.00}
}


def _safe_cal_tokens(text: str) -> float:
    try:
        return float(cal_tokens(text))
    except Exception:
        return max(1.0, float(len(str(text))) / 4.0)


def _effective_table_tokens_for_op2coder(op2coder, data, cols, require: str) -> float:
    row_len = min(int(len(data.tbl)), int(DEFAULT_ROW_CUT))
    if row_len <= 0:
        return 0.0

    glb = op2coder._ans_gen_prompt.__globals__
    demo = copy.deepcopy(glb.get("DEMO_OP2CODE", ""))
    query_t = glb.get("QUERY_OP2CODE", "")
    col_str = ", ".join([f"`{col}`" for col in cols])
    best_table = ""

    for row_lim in range(row_len, 0, -2):
        table_ret = df_to_str_columns_add_quo(
            df=data.tbl,
            exclude_cols=[c for c in data.tbl.columns if c not in cols],
            cut_line=row_lim,
        )
        query = query_t.format(table=table_ret, col=col_str, question=require)
        prompt = demo + "\n\n" + query
        best_table = table_ret
        if _safe_cal_tokens(prompt) <= float(MAX_INPUT_LIMIT - MAX_OUTPUT_LIMIT):
            break

    return _safe_cal_tokens(best_table)


def _effective_table_tokens_for_programmer(agent, data, cols, require: str) -> float:
    row_len = min(int(len(data.tbl)), int(DEFAULT_ROW_CUT))
    if row_len <= 0:
        return 0.0

    catalog = agent.PROMPT["_catalog"]
    head = agent.PROMPT["_head"]
    query_temp = agent.PROMPT["_query"]
    col_str = ", ".join([f"`{col}`" for col in cols])
    fewshot_demos = "\n\n".join([agent._get_physical_op_prompt(op_type) for op_type in catalog])
    best_table = ""

    for row_lim in range(row_len, 0, -2):
        table = df_to_str_columns_add_quo(
            df=data.tbl,
            exclude_cols=[c for c in data.tbl.columns if c not in cols],
            cut_line=row_lim,
        )
        query = query_temp.format(table=table, col=col_str, question=require)
        prompt = head + "\n\n" + fewshot_demos + "\n\n" + query
        best_table = table
        if _safe_cal_tokens(prompt) <= float(MAX_INPUT_LIMIT - MAX_OUTPUT_LIMIT):
            break

    return _safe_cal_tokens(best_table)


def _estimate_prompt_breakdown_for_impl(
    data,
    logical_op,
    impl_id: str,
    mdp: MultiAgentDataPrep,
) -> Dict[str, float]:
    impl = str(impl_id).strip().lower()
    op_type = str(getattr(logical_op, "type", ""))
    cols = [c for c in (getattr(logical_op, "cols", []) or []) if c in data.tbl.columns]
    req = str(getattr(logical_op, "req", ""))

    try:
        if impl in DIRECT_IMPL_IDS:
            prompt = mdp.direct_llm_executor._generate_prompt(data, op_type, cols, req)
            row_ids = data.tbl["row_id"].tolist() if "row_id" in data.tbl.columns else list(range(len(data.tbl)))
            rel_cols = {c: data.tbl[c].tolist() for c in cols}
            data_payload = json.dumps(
                {"row_ids": row_ids, "columns": rel_cols},
                ensure_ascii=False,
            )
            t_in = _safe_cal_tokens(prompt)
            t_data = _safe_cal_tokens(data_payload)
            return {
                "t_in_tokens": max(0.0, float(t_in)),
                "t_data_tokens": max(0.0, float(t_data)),
                "t_template_tokens": max(0.0, float(t_in - t_data)),
            }

        if impl in {"direct_codegen", "codegen_self_correction"}:
            prompt = mdp.op2coder._ans_gen_prompt(data, cols, req)
            t_in = _safe_cal_tokens(prompt)
            t_data = _effective_table_tokens_for_op2coder(mdp.op2coder, data, cols, req)
            return {
                "t_in_tokens": max(0.0, float(t_in)),
                "t_data_tokens": max(0.0, float(t_data)),
                "t_template_tokens": max(0.0, float(t_in - t_data)),
            }

        if impl in {"param_generation", "param_generation_self_correction"}:
            if op_type == "Augment":
                agent = mdp.augmenter
            elif op_type == "Normalize":
                agent = mdp.normalizer
            else:
                return {"t_in_tokens": 0.0, "t_data_tokens": 0.0, "t_template_tokens": 0.0}

            prompt = agent._generate_prompt(data, cols, req)
            t_in = _safe_cal_tokens(prompt)
            t_data = _effective_table_tokens_for_programmer(agent, data, cols, req)
            return {
                "t_in_tokens": max(0.0, float(t_in)),
                "t_data_tokens": max(0.0, float(t_data)),
                "t_template_tokens": max(0.0, float(t_in - t_data)),
            }

    except Exception:
        pass

    return {"t_in_tokens": 0.0, "t_data_tokens": 0.0, "t_template_tokens": 0.0}


def _llm_call_budget_for_impl(impl_id: str) -> int:
    impl = str(impl_id).strip().lower()
    if impl in {"direct_reasoning", "direct_codegen", "param_generation"}:
        return 1
    if impl == "direct_critic_refine":
        return int(DIRECT_CRITIC_REFINE_MAX_CALLS)
    if impl == "codegen_self_correction":
        return int(CODEGEN_SELF_CORRECTION_MAX_ATTEMPTS)
    if impl == "param_generation_self_correction":
        return int(MAX_ERR_RAISE_CNT)
    return 1


def _plan_type(chains) -> Tuple[str, ...]:
    return tuple([str(op.type) for op in chains])


def _pick_candidate_plans(candidate_plans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    picked = []
    for p in candidate_plans:
        chains = p.get("logical_ops", [])
        if len(chains) == 0:
            continue
        op_types = [str(op.type) for op in chains]
        if any(t in {"Augment", "Normalize"} for t in op_types) and all(
            t in {"Augment", "Normalize", "Filter", "Join"} for t in op_types
        ):
            picked.append(p)
    return picked


def _pick_candidate_plan(candidate_plans: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Backward-compatible helper kept for callers that still expect a single plan.
    """
    picked = _pick_candidate_plans(candidate_plans)
    if len(picked) > 0:
        return picked[0]
    return {}


def _build_candidates_for_operator(op_type: str) -> List[Dict[str, str]]:
    models_for_impl = {
        "direct_reasoning": LLM_DIRECT_MODEL_CANDIDATES,
        "direct_critic_refine": LLM_DIRECT_MODEL_CANDIDATES,
        "direct_codegen": CODEGEN_MODEL_CANDIDATES,
        "codegen_self_correction": CODEGEN_MODEL_CANDIDATES,
        "param_generation": CODEGEN_MODEL_CANDIDATES,
        "param_generation_self_correction": CODEGEN_MODEL_CANDIDATES,
    }
    cands = []
    for impl_id in IMPL_IDS:
        for m in models_for_impl[impl_id]:
            cands.append({"impl_id": impl_id, "model": m, "op_type": op_type})
    return cands


def _baseline_assignment(chains) -> Dict[int, Dict[str, str]]:
    assign = {}
    for idx, op in enumerate(chains):
        if op.type == "Augment":
            assign[idx] = {"impl_id": AUGMENT_IMPL, "model": LLM_NAME}
        elif op.type == "Normalize":
            assign[idx] = {"impl_id": NORMALIZE_IMPL, "model": LLM_NAME}
    return assign


def _execute_plan_with_assignment(data, chains, assignment, mdp: MultiAgentDataPrep):
    cur = copy.deepcopy(data)
    traces = []
    exec_ok = True
    err_msg = ""

    for idx, op in enumerate(chains):
        trace = {"op_index": idx, "op_type": op.type}
        try:
            trace["input_rows"] = int(len(cur.tbl))
            trace["input_cols"] = int(len(cur.tbl.columns))
        except Exception:
            trace["input_rows"] = 0
            trace["input_cols"] = 0
        try:
            if op.type == "Augment":
                conf = assignment.get(idx, {"impl_id": AUGMENT_IMPL, "model": LLM_NAME})
                cur, _, op_trace = mdp.augment_impl_catalog.run(
                    cur, op, impl_id=conf["impl_id"], model_name=conf["model"]
                )
                trace.update(op_trace)
            elif op.type == "Normalize":
                conf = assignment.get(idx, {"impl_id": NORMALIZE_IMPL, "model": LLM_NAME})
                cur, _, op_trace = mdp.normalize_impl_catalog.run(
                    cur, op, impl_id=conf["impl_id"], model_name=conf["model"]
                )
                trace.update(op_trace)
            elif op.type == "Filter":
                cur, _ = mdp.filter.implement_filter(cur, op)
                trace.update({"impl_id": "deterministic_filter", "model": "none", "llm_calls": 0, "token_cost": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_calls": 0}})
            elif op.type == "Join":
                conf = assignment.get(idx, {"impl_id": JOIN_IMPL, "model": LLM_NAME})
                cur, _, op_trace = mdp.join_impl_catalog.run(
                    cur,
                    op,
                    impl_id=conf.get("impl_id", JOIN_IMPL),
                    model_name=conf.get("model", LLM_NAME),
                )
                trace.update(op_trace)
            else:
                raise ValueError(f"Unsupported logical op: {op.type}")
            try:
                trace["output_rows"] = int(len(cur.tbl))
                trace["output_cols"] = int(len(cur.tbl.columns))
            except Exception:
                trace["output_rows"] = 0
                trace["output_cols"] = 0
            if op.type in {"Augment", "Normalize"}:
                # Row-wise operators: workload unit is input row count.
                trace["n_items"] = int(max(0, trace.get("input_rows", 0)))
        except Exception as e:
            exec_ok = False
            err_msg = str(e)
            trace.update({"error": err_msg})
            traces.append(trace)
            break
        traces.append(trace)

    return cur, traces, exec_ok, err_msg


def _qa_success(data) -> Tuple[int, str]:
    nl2sqler = NL2SQLer(
        llm_name="gpt-5.1-codex-mini",
        logger_file=f"estimator_{TABLELLM_VERSION}.log",
        mode="prep",
    )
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
        "wikitq" if TASK_TYPE in {"tableqa", "finqa", "birdqa"} else "tab_fact",
        allow_semantic=True,
        question=data.question,
    )
    return (1 if ok else 0), str(pred)


def _utility(exec_success: int, qa_success: int, beta: float) -> float:
    if exec_success == 0:
        return 0.0
    if qa_success == 0:
        return float(beta)
    return 1.0


def _percentile_95(vals: List[int]) -> int:
    if len(vals) == 0:
        return 0
    arr = sorted(vals)
    k = int(math.ceil(0.95 * len(arr))) - 1
    k = max(0, min(k, len(arr) - 1))
    return int(arr[k])


def aggregate(records: List[Dict[str, Any]], alpha: float):
    # context-wise relative score s_gamma
    by_context = {}
    for r in records:
        cid = r["context_id"]
        if cid not in by_context:
            by_context[cid] = []
        by_context[cid].append(r)

    for cid, recs in by_context.items():
        for r in recs:
            others = [x for x in recs if x["candidate_id"] != r["candidate_id"]]
            if len(others) == 0:
                s = 1.0
            else:
                win = 0
                for o in others:
                    if r["utility"] > o["utility"]:
                        win += 1
                    elif r["utility"] == o["utility"]:
                        win += float(r["utility"])
                s = float(win) / float(len(others))
            r["s_gamma"] = s

    # Smoothed quality per operator, implementation, and model
    pair_bucket = {}
    for r in records:
        key = (r["op_type"], r["impl_id"], r["model"])
        pair_bucket.setdefault(key, []).append(r["s_gamma"])


    quality = {}
    for key, arr in pair_bucket.items():
        op_type, impl_id, model = key
        q = (sum(arr) + alpha) / (len(arr) + 2.0 * alpha)
        quality[f"{op_type}|{impl_id}|{model}"] = {
            "op_type": op_type,
            "impl_id": impl_id,
            "model": model,
            "n_contexts": len(arr),
            "Q": q,
        }

    # Cost stats
    cost_bucket = {}
    for r in records:
        key = (r["op_type"], r["impl_id"], r["model"])
        cost_bucket.setdefault(key, []).append(r)

    costs = {}
    for key, recs in cost_bucket.items():
        op_type, impl_id, model = key
        succ_recs = [r for r in recs if int(r.get("exec_success", 0)) == 1 and int(max(0, r.get("llm_calls", 0))) > 0]
        prompt_tokens_total = 0
        completion_tokens_total = 0
        call_samples = []
        tout_samples = []
        tin_samples = []
        t_data_samples = []
        t_template_samples = []
        rho_out_per_data_samples = []
        for r in succ_recs:
            tok = r.get("token_cost", {})
            p = int(tok.get("prompt_tokens", 0))
            c = int(tok.get("completion_tokens", 0))
            n = int(max(0, r.get("llm_calls", 0)))
            t_data = max(0.0, float(r.get("t_data_tokens", 0.0)))

            prompt_tokens_total += p
            completion_tokens_total += c
            call_samples.append(n)
            if n > 0:
                tin_per_call = float(p) / float(n)
                tout_per_call = float(c) / float(n)
                tin_samples.append(tin_per_call)
                tout_samples.append(tout_per_call)
                t_data_samples.append(t_data)
                t_template_samples.append(max(0.0, tin_per_call - t_data))
                if str(impl_id) in DIRECT_IMPL_IDS and t_data > 0:
                    rho_out_per_data_samples.append(tout_per_call / t_data)

        total_calls = sum(call_samples)
        if total_calls > 0:
            tin_bar = float(sum(tin_samples)) / float(len(tin_samples)) if len(tin_samples) > 0 else 0.0
            tout_hat = (sum(tout_samples) / float(len(tout_samples))) if len(tout_samples) > 0 else 0.0
            e_calls = float(sum(call_samples)) / float(len(call_samples))
            k_i_p95 = max(1, _percentile_95(call_samples))
        else:
            tin_bar = 0.0
            tout_hat = 0.0
            e_calls = 0.0
            k_i_p95 = 0

        price = MODEL_PRICING_PER_1M.get(model, {"input": 0.0, "output": 0.0})
        lam_in = float(price["input"]) / 1_000_000.0
        lam_out = float(price["output"]) / 1_000_000.0
        t_data_bar = (sum(t_data_samples) / float(len(t_data_samples))) if len(t_data_samples) > 0 else 0.0
        t_template_bar = (
            sum(t_template_samples) / float(len(t_template_samples))
            if len(t_template_samples) > 0
            else 0.0
        )
        direct_output_from_data = str(impl_id) in DIRECT_IMPL_IDS
        rho_out_per_data_token_mean = (
            sum(rho_out_per_data_samples) / float(len(rho_out_per_data_samples))
            if len(rho_out_per_data_samples) > 0
            else 0.0
        )
        t_out_off = tout_hat
        t_out_for_cost = rho_out_per_data_token_mean * t_data_bar if direct_output_from_data else t_out_off
        k_i_budget = int(_llm_call_budget_for_impl(impl_id))
        expected_cost = e_calls * (lam_in * (t_template_bar + t_data_bar) + lam_out * t_out_for_cost)
        upper_bound_cost = float(k_i_budget) * (lam_in * (t_template_bar + t_data_bar) + lam_out * t_out_for_cost)

        costs[f"{op_type}|{impl_id}|{model}"] = {
            "op_type": op_type,
            "impl_id": impl_id,
            "model": model,
            "n_records_all": len(recs),
            "n_records_success_for_cost": len(succ_recs),
            "avg_calls": e_calls,
            "K_i_p95": k_i_p95,
            "K_i_budget": k_i_budget,
            "direct_output_from_data": bool(direct_output_from_data),
            "t_in_bar": tin_bar,
            "t_template_bar": t_template_bar,
            "t_data_bar": t_data_bar,
            "t_out_hat": tout_hat,
            "t_out_off": t_out_off,
            "rho_out_per_data_token_mean": rho_out_per_data_token_mean,
            "prompt_tokens_total": int(prompt_tokens_total),
            "completion_tokens_total": int(completion_tokens_total),
            "total_calls_observed": int(total_calls),
            "expected_cost_usd": expected_cost,
            "upper_bound_cost_usd": upper_bound_cost,
        }

    return quality, costs, records


def _build_payload(
    args,
    records: List[Dict[str, Any]],
    augment_contexts: set,
    normalize_contexts: set,
    processed_data_num: int,
    scanned_data_num: int,
):
    quality, costs, with_s = aggregate(records, alpha=args.alpha)
    return {
        "meta": {
            "sample_num": args.sample_num,
            "max_scan_samples": args.max_scan_samples,
            "min_augment_contexts": args.min_augment_contexts,
            "min_normalize_contexts": args.min_normalize_contexts,
            "split": args.split,
            "seed": args.seed,
            "beta": args.beta,
            "alpha": args.alpha,
            "cost_formula": "n_off * (lam_in*(t_template+t_data) + lam_out*t_out)",
            "direct_t_out_formula": "rho_out_per_data_token * t_data",
            "program_t_out_formula": "t_out_off",
            "task_type": TASK_TYPE,
            "llm_name": LLM_NAME,
            "tablellm_version": TABLELLM_VERSION,
            "num_records": len(with_s),
            "processed_data_num": processed_data_num,
            "scanned_data_num": scanned_data_num,
            "augment_contexts_collected": len(augment_contexts),
            "normalize_contexts_collected": len(normalize_contexts),
            "target_reached": (
                (int(args.min_augment_contexts) <= 0 or len(augment_contexts) >= int(args.min_augment_contexts))
                and (int(args.min_normalize_contexts) <= 0 or len(normalize_contexts) >= int(args.min_normalize_contexts))
            ),
        },
        "quality_estimates": quality,
        "cost_estimates": costs,
        "raw_records": with_s,
    }


def _save_checkpoint(
    out_path: str,
    args,
    records: List[Dict[str, Any]],
    augment_contexts: set,
    normalize_contexts: set,
    processed_data_num: int,
    scanned_data_num: int,
):
    payload = _build_payload(
        args=args,
        records=records,
        augment_contexts=augment_contexts,
        normalize_contexts=normalize_contexts,
        processed_data_num=processed_data_num,
        scanned_data_num=scanned_data_num,
    )
    save_json(payload, out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_num", type=int, default=30)
    parser.add_argument("--max_scan_samples", type=int, default=200)
    parser.add_argument("--min_augment_contexts", type=int, default=30)
    parser.add_argument("--min_normalize_contexts", type=int, default=30)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beta", type=float, default=0.6)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--out_name", type=str, default="operator_estimator")
    parser.add_argument("--resume", type=int, default=1)
    parser.add_argument("--save_every_contexts", type=int, default=1)
    args = parser.parse_args()

    random.seed(args.seed)
    exp = Experiment(mulprocess_cnt=1, llm_name=LLM_NAME)
    scan_sample_num = max(int(args.sample_num), int(args.max_scan_samples))
    datas = exp.load_datas(sample_num=scan_sample_num, split=args.split)

    out_dir = os.path.join(TMP_DIR, "outputs")
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    out_path = os.path.join(out_dir, f"{args.out_name}.json")

    mdp = MultiAgentDataPrep(llm_name=LLM_NAME, logger_root="tmp/table_llm_log", logger_file=f"{args.out_name}_{TABLELLM_VERSION}.log")
    records: List[Dict[str, Any]] = []
    augment_contexts = set()
    normalize_contexts = set()
    processed_data_num = 0
    done_candidate_keys = set()
    done_contexts = set()

    if int(args.resume) == 1 and os.path.exists(out_path):
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                old_payload = json.load(f)
            old_records = old_payload.get("raw_records", [])
            if isinstance(old_records, list):
                records = old_records
                for r in old_records:
                    cid = str(r.get("context_id", ""))
                    ci = int(r.get("candidate_id", -1))
                    op_type = str(r.get("op_type", ""))
                    impl_id = str(r.get("impl_id", ""))
                    model = str(r.get("model", ""))
                    if cid != "" and ci >= 0:
                        done_candidate_keys.add((cid, ci, op_type, impl_id, model))
                    if cid != "":
                        done_contexts.add(cid)
                        if op_type == "Augment":
                            augment_contexts.add(cid)
                        elif op_type == "Normalize":
                            normalize_contexts.add(cid)
                processed_data_num = int(old_payload.get("meta", {}).get("processed_data_num", 0))
            print(f"[Estimator] resume from existing file: {out_path}, loaded records={len(records)}")
        except Exception as e:
            print(f"[Estimator] resume skipped (load failed): {e}")

    def _targets_met() -> bool:
        aug_ok = True if int(args.min_augment_contexts) <= 0 else len(augment_contexts) >= int(args.min_augment_contexts)
        norm_ok = True if int(args.min_normalize_contexts) <= 0 else len(normalize_contexts) >= int(args.min_normalize_contexts)
        return aug_ok and norm_ok

    contexts_since_save = 0
    for data in datas:
        if _targets_met():
            break
        processed_data_num += 1
        try:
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

            candidate_plans = mdp.planner.process(base_data)
            chosen_plans = _pick_candidate_plans(candidate_plans)
            if len(chosen_plans) == 0:
                continue

            for plan_i, chosen in enumerate(chosen_plans):
                if _targets_met():
                    break

                chains = chosen.get("logical_ops", [])
                types = _plan_type(chains)
                target_indices = [i for i, op in enumerate(chains) if op.type in {"Augment", "Normalize"}]
                if len(target_indices) == 0:
                    continue

                baseline = _baseline_assignment(chains)
                sketch_idx = int(chosen.get("sketch_idx", plan_i))
                plan_summary = str(chosen.get("plan_summary", "LOGIC_PLAN[]"))
                plan_scope = f"{sketch_idx}|{plan_summary}|{types}"

                for target_idx in target_indices:
                    if _targets_met():
                        break
                    target_op = chains[target_idx]
                    if target_op.type == "Augment" and int(args.min_augment_contexts) > 0 and len(augment_contexts) >= int(args.min_augment_contexts):
                        continue
                    if target_op.type == "Normalize" and int(args.min_normalize_contexts) > 0 and len(normalize_contexts) >= int(args.min_normalize_contexts):
                        continue
                    candidates = _build_candidates_for_operator(target_op.type)
                    context_id = f"{data.id}|{plan_scope}|{target_idx}"
                    if context_id in done_contexts:
                        continue

                    for ci, cand in enumerate(candidates):
                        key = (context_id, ci, target_op.type, cand["impl_id"], cand["model"])
                        if key in done_candidate_keys:
                            continue

                        prompt_breakdown = _estimate_prompt_breakdown_for_impl(
                            data=base_data,
                            logical_op=target_op,
                            impl_id=cand["impl_id"],
                            mdp=mdp,
                        )
                        assign = copy.deepcopy(baseline)
                        assign[target_idx] = {"impl_id": cand["impl_id"], "model": cand["model"]}
                        run_data, traces, exec_ok, err_msg = _execute_plan_with_assignment(
                            base_data, chains, assign, mdp
                        )
                        qa_ok = 0
                        pred = ""
                        if exec_ok:
                            qa_ok, pred = _qa_success(run_data)

                        target_trace = {}
                        if target_idx < len(traces):
                            target_trace = traces[target_idx]
                        llm_calls = int(target_trace.get("llm_calls", 0))
                        token_cost = target_trace.get("token_cost", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_calls": 0})

                        rec = {
                            "data_id": data.id,
                            "context_id": context_id,
                            "candidate_id": ci,
                            "plan_type": list(types),
                            "target_op_index": target_idx,
                            "op_type": target_op.type,
                            "impl_id": cand["impl_id"],
                            "model": cand["model"],
                            "exec_success": 1 if exec_ok else 0,
                            "qa_success": qa_ok,
                            "utility": _utility(1 if exec_ok else 0, qa_ok, args.beta),
                            "llm_calls": llm_calls,
                            "token_cost": token_cost,
                            "t_in_tokens": float(prompt_breakdown.get("t_in_tokens", 0.0)),
                            "t_data_tokens": float(prompt_breakdown.get("t_data_tokens", 0.0)),
                            "t_template_tokens": float(prompt_breakdown.get("t_template_tokens", 0.0)),
                            "K_i_budget": int(_llm_call_budget_for_impl(cand["impl_id"])),
                            "input_rows": int(target_trace.get("input_rows", 0)),
                            "input_cols": int(target_trace.get("input_cols", 0)),
                            "output_rows": int(target_trace.get("output_rows", 0)),
                            "output_cols": int(target_trace.get("output_cols", 0)),
                            "n_items": int(target_trace.get("n_items", target_trace.get("input_rows", 0))),
                            "pred": pred,
                            "error": err_msg,
                        }
                        records.append(rec)
                        done_candidate_keys.add(key)

                    done_contexts.add(context_id)
                    if target_op.type == "Augment":
                        augment_contexts.add(context_id)
                    elif target_op.type == "Normalize":
                        normalize_contexts.add(context_id)

                    contexts_since_save += 1
                    if int(args.save_every_contexts) > 0 and contexts_since_save >= int(args.save_every_contexts):
                        _save_checkpoint(
                            out_path=out_path,
                            args=args,
                            records=records,
                            augment_contexts=augment_contexts,
                            normalize_contexts=normalize_contexts,
                            processed_data_num=processed_data_num,
                            scanned_data_num=len(datas),
                        )
                        contexts_since_save = 0
        except Exception as e:
            print(f"[Estimator] skip data_id={data.id} due to error: {e}")
            _save_checkpoint(
                out_path=out_path,
                args=args,
                records=records,
                augment_contexts=augment_contexts,
                normalize_contexts=normalize_contexts,
                processed_data_num=processed_data_num,
                scanned_data_num=len(datas),
            )
            continue

    _save_checkpoint(
        out_path=out_path,
        args=args,
        records=records,
        augment_contexts=augment_contexts,
        normalize_contexts=normalize_contexts,
        processed_data_num=processed_data_num,
        scanned_data_num=len(datas),
    )
    print(f"[Estimator] saved to: {out_path}")


if __name__ == "__main__":
    main()
