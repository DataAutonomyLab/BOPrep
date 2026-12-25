import argparse
import copy
import json
import os
import random
import sqlite3
import sys
from typing import Any, Dict, List, Tuple
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
os.environ.setdefault("BOPREP_TMP_DIR", str(ROOT / "result" / "estimators" / "profiling"))


from global_values import (
    AUGMENT_IMPL,
    CODEGEN_MODEL_CANDIDATES,
    DEFAULT_ROW_CUT,
    LLM_DIRECT_MODEL_CANDIDATES,
    LLM_NAME,
    MAX_INPUT_LIMIT,
    MAX_OUTPUT_LIMIT,
    NORMALIZE_IMPL,
    JOIN_IMPL,
    TABLELLM_VERSION,
    TASK_TYPE,
    TMP_DIR,
)
from boprep import MultiAgentDataPrep
from data_loader import load_wikitq
from estimator import (
    DIRECT_IMPL_IDS, _llm_call_budget_for_impl, _utility, aggregate,
)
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

    for provider in ("OPENAI", "QWEN", "GEMINI", "CLAUDE"):
        name = provider + "_KEY_FILE"
        key_path = Path(os.environ.get(name, ""))
        if not key_path.is_file() or not key_path.read_text(encoding="utf-8-sig").strip():
            raise SystemExit(f"Set {name} to a nonempty key file. See README.md.")
    random.seed(args.seed)
    scan_sample_num = max(int(args.sample_num), int(args.max_scan_samples))
    datas = load_wikitq(ROOT / "data" / "wikitq", args.split, scan_sample_num, args.seed)

    out_dir = str(ROOT / "result" / "estimators")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.out_name}.json")

    mdp = MultiAgentDataPrep(llm_name=LLM_NAME, logger_root=os.path.join(TMP_DIR, "table_llm_log"), logger_file=f"{args.out_name}_{TABLELLM_VERSION}.log")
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
    if not records:
        raise RuntimeError("No profiling records collected. Check the model and data settings.")
    print(f"[Estimator] saved to: {out_path}")


if __name__ == "__main__":
    main()
