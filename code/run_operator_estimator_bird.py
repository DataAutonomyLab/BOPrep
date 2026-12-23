import argparse
import copy
import importlib
import json
import os
import random
import re
import sqlite3
import sys
from typing import Any, Dict, List, Tuple

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
os.environ.setdefault("BOPREP_TMP_DIR", str(ROOT / "result" / "estimators" / "profiling"))


import global_values as gv

# Force BIRD routing before importing model modules that read global task configs.
gv.TASK_TYPE = "birdqa"
BIRD_DATA_PATH = os.environ.get("BIRD_DATA_PATH", str(ROOT / "data" / "bird"))
gv.TABLELLM_VERSION = f"{gv.VERSION_NUM}Ours-{gv.TASK_TYPE}-{gv.LLM_NAME}"

from global_values import (
    AUGMENT_IMPL,
    CODEGEN_MODEL_CANDIDATES,
    JOIN_IMPL,
    LLM_DIRECT_MODEL_CANDIDATES,
    LLM_NAME,
    NORMALIZE_IMPL,
    TABLELLM_VERSION,
    TASK_TYPE,
    TMP_DIR,
)
from boprep import MultiAgentDataPrep
import run_operator_estimator as base_est
from data_loader import unpack_bird
from src.dataset import TQADataset
from src.model.qamodel import run_din_sql_for_data
from src.tools.binder_utils.evaluator import Evaluator
from src.tools.utils import extract_answers, save_json


TARGET_OP_TYPES = {"Augment", "Normalize", "Join"}
ALLOWED_PLAN_OPS = {"Augment", "Normalize", "Join", "Filter"}

AUG_NORM_IMPL_IDS = [
    "direct_reasoning",
    "direct_critic_refine",
    "direct_codegen",
    "codegen_self_correction",
    "param_generation",
    "param_generation_self_correction",
]

JOIN_IMPL_IDS = [
    "direct_codegen",
    "codegen_self_correction",
    "param_generation",
    "param_generation_self_correction",
]


def _normalize_bird_split(split: str) -> str:
    s = str(split).strip().lower()
    if s in {"train"}:
        return "train"
    if s in {"test", "dev", "valid"}:
        return "dev"
    return "dev"


def _quote_sql_ident(ident: str) -> str:
    return '"' + str(ident).replace('"', '""') + '"'


def _safe_table_row_count(db_path: str, table_name: str) -> int:
    try:
        conn = sqlite3.connect(db_path)
        try:
            q = f"SELECT COUNT(1) AS n FROM {_quote_sql_ident(table_name)}"
            cur = conn.execute(q)
            row = cur.fetchone()
            if row is None:
                return -1
            return int(row[0])
        finally:
            conn.close()
    except Exception:
        return -1


def _prepare_bird_stream_context(
    sample_num: int,
    split: str,
    seed: int,
    require_sql_join: bool = False,
    max_base_table_rows: int = 300000,
) -> Dict[str, Any]:
    split_norm = _normalize_bird_split(split)
    data_path = str(unpack_bird(Path(BIRD_DATA_PATH), ROOT / "result" / ".cache", split_norm))
    q_path = os.path.join(data_path, split_norm, f"{split_norm}.json")
    t_path = os.path.join(data_path, split_norm, f"{split_norm}_tables.json")
    if not os.path.exists(q_path):
        raise FileNotFoundError(f"E: BIRD split file not found: {q_path}")
    if not os.path.exists(t_path):
        raise FileNotFoundError(f"E: BIRD tables file not found: {t_path}")

    with open(q_path, "r", encoding="utf-8") as f:
        all_questions = json.load(f)
    with open(t_path, "r", encoding="utf-8") as f:
        tables_meta = json.load(f)

    helper = TQADataset(dataset_name="bird_qa")
    schema_map = helper._build_bird_schema_map(tables_meta)

    if bool(require_sql_join):
        all_questions = [
            q
            for q in all_questions
            if re.search(r"\bjoin\b", str(q.get("SQL", "")).lower()) is not None
        ]

    sampled_pool = all_questions
    if sample_num != -1 and sample_num < len(all_questions):
        random.seed(int(seed))
        pool_size = min(len(all_questions), max(int(sample_num) * 3, int(sample_num) + 50))
        sampled_pool = random.sample(all_questions, int(pool_size))

    if int(max_base_table_rows) > 0:
        filtered_questions = []
        row_count_cache: Dict[Tuple[str, str], int] = {}
        skipped_large = 0
        for q_idx, q in enumerate(sampled_pool):
            db_id = str(q.get("db_id", "")).strip()
            if len(db_id) == 0:
                continue
            db_path = os.path.join(data_path, split_norm, f"{split_norm}_databases", db_id, f"{db_id}.sqlite")
            if not os.path.exists(db_path):
                continue

            schema = schema_map.get(db_id, {})
            table_columns = schema.get("table_columns", {})
            question = str(q.get("question", ""))
            evidence = str(q.get("evidence", ""))
            gold_sql = str(q.get("SQL", ""))
            base_table = helper._pick_base_table(question, evidence, table_columns, gold_sql)
            if not isinstance(base_table, str) or len(base_table.strip()) == 0:
                continue
            if base_table not in table_columns:
                continue

            cache_key = (db_path, base_table)
            n_rows = row_count_cache.get(cache_key, None)
            if n_rows is None:
                n_rows = _safe_table_row_count(db_path=db_path, table_name=base_table)
                row_count_cache[cache_key] = n_rows
            if n_rows >= 0 and n_rows > int(max_base_table_rows):
                skipped_large += 1
                continue
            filtered_questions.append(q)

        print(
            f"[Bird Estimator] base-table row prefilter: "
            f"pool={len(sampled_pool)}, kept={len(filtered_questions)}, skipped_large={skipped_large}, "
            f"threshold={int(max_base_table_rows)}"
        )
        sampled_pool = filtered_questions

    all_questions = sampled_pool
    if sample_num != -1 and sample_num < len(sampled_pool):
        random.seed(int(seed))
        all_questions = random.sample(sampled_pool, int(sample_num))

    schema_cache_path = helper._bird_schema_cache_path(data_path)
    disk_schema_cache = helper._load_bird_schema_cache(schema_cache_path)

    print(data_path)
    print(f"Total data: {len(all_questions)}")
    return {
        "helper": helper,
        "split": split_norm,
        "data_path": data_path,
        "questions": all_questions,
        "schema_map": schema_map,
        "schema_cache": disk_schema_cache if isinstance(disk_schema_cache, dict) else {},
    }


def _iter_bird_datas(stream_ctx: Dict[str, Any]):
    tqa_data_cls = importlib.import_module("src.dataset.TQADataset").TQAData
    helper = stream_ctx["helper"]
    split = str(stream_ctx["split"])
    data_path = str(stream_ctx["data_path"])
    questions = stream_ctx["questions"]
    schema_map = stream_ctx["schema_map"]
    schema_cache = stream_ctx.get("schema_cache", {})

    for q_idx, d in enumerate(questions):
        db_id = str(d.get("db_id", "")).strip()
        if len(db_id) == 0:
            continue
        db_path = os.path.join(data_path, split, f"{split}_databases", db_id, f"{db_id}.sqlite")
        if not os.path.exists(db_path):
            continue

        question = str(d.get("question", ""))
        evidence = str(d.get("evidence", ""))
        gold_sql = str(d.get("SQL", ""))
        question_id_raw = d.get("question_id", None)
        question_id = str(question_id_raw).strip() if question_id_raw is not None else str(q_idx)
        if len(question_id) == 0:
            question_id = str(q_idx)

        schema = schema_map.get(db_id, {})
        table_columns = schema.get("table_columns", {})
        foreign_keys = schema.get("foreign_keys", [])
        base_table = helper._pick_base_table(question, evidence, table_columns, gold_sql)
        if not isinstance(base_table, str) or len(base_table.strip()) == 0:
            continue
        if base_table not in table_columns:
            continue

        # Prefer cached per-DB preview; do not build on-the-fly to keep loading cheap.
        preview = schema_cache.get(db_id, {}) if isinstance(schema_cache, dict) else {}
        if not isinstance(preview, dict):
            preview = {}

        try:
            base_df = helper._load_bird_table(db_path, base_table)
        except Exception:
            continue
        base_df = helper._prefix_columns(base_df, base_table)

        data_id = f"bird-{split}-{db_id}-{question_id}"
        yield tqa_data_cls(
            dataset_name="bird_qa",
            tbl=base_df,
            question=question,
            label=gold_sql,
            id=data_id,
            title=db_id,
            db_id=db_id,
            db_path=db_path,
            gold_sql=gold_sql,
            table_columns=table_columns,
            table_preview=preview,
            foreign_keys=foreign_keys,
            base_table=base_table,
            caption=evidence,
        )


def _plan_type(chains) -> Tuple[str, ...]:
    return tuple([str(op.type) for op in chains])


def _pick_candidate_plans(candidate_plans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    picked = []
    for p in candidate_plans:
        chains = p.get("logical_ops", [])
        if len(chains) == 0:
            continue
        op_types = [str(op.type) for op in chains]
        if any(t in TARGET_OP_TYPES for t in op_types) and all(t in ALLOWED_PLAN_OPS for t in op_types):
            picked.append(p)
    return picked


def _build_candidates_for_operator(op_type: str) -> List[Dict[str, str]]:
    op = str(op_type)
    cands = []
    if op in {"Augment", "Normalize"}:
        models_for_impl = {
            "direct_reasoning": LLM_DIRECT_MODEL_CANDIDATES,
            "direct_critic_refine": LLM_DIRECT_MODEL_CANDIDATES,
            "direct_codegen": CODEGEN_MODEL_CANDIDATES,
            "codegen_self_correction": CODEGEN_MODEL_CANDIDATES,
            "param_generation": CODEGEN_MODEL_CANDIDATES,
            "param_generation_self_correction": CODEGEN_MODEL_CANDIDATES,
        }
        for impl_id in AUG_NORM_IMPL_IDS:
            for m in models_for_impl[impl_id]:
                cands.append({"impl_id": impl_id, "model": m, "op_type": op})
        return cands

    if op == "Join":
        for impl_id in JOIN_IMPL_IDS:
            for m in CODEGEN_MODEL_CANDIDATES:
                cands.append({"impl_id": impl_id, "model": m, "op_type": op})
        return cands

    return cands


def _baseline_assignment(chains) -> Dict[int, Dict[str, str]]:
    assign = {}
    for idx, op in enumerate(chains):
        if op.type == "Augment":
            assign[idx] = {"impl_id": AUGMENT_IMPL, "model": LLM_NAME}
        elif op.type == "Normalize":
            assign[idx] = {"impl_id": NORMALIZE_IMPL, "model": LLM_NAME}
        elif op.type == "Join":
            assign[idx] = {"impl_id": JOIN_IMPL, "model": LLM_NAME}
    return assign


def _estimate_prompt_breakdown_for_impl(
    data,
    logical_op,
    impl_id: str,
    mdp: MultiAgentDataPrep,
) -> Dict[str, float]:
    op_type = str(getattr(logical_op, "type", ""))
    if op_type in {"Augment", "Normalize"}:
        return base_est._estimate_prompt_breakdown_for_impl(
            data=data,
            logical_op=logical_op,
            impl_id=impl_id,
            mdp=mdp,
        )

    if op_type != "Join":
        return {"t_in_tokens": 0.0, "t_data_tokens": 0.0, "t_template_tokens": 0.0}

    try:
        impl = str(impl_id).strip().lower()
        if impl in {"param_generation", "param_generation_self_correction"}:
            prompt, _ = mdp.join_impl_catalog._build_param_prompt(data, logical_op)
            t_in = base_est._safe_cal_tokens(prompt)
            return {
                "t_in_tokens": max(0.0, float(t_in)),
                "t_data_tokens": 0.0,
                "t_template_tokens": max(0.0, float(t_in)),
            }

        if impl in {"direct_codegen", "codegen_self_correction"}:
            source_cols = mdp.join_impl_catalog._codegen_source_cols(data, logical_op)
            other_df, right_table_hint = mdp.join_impl_catalog._prepare_codegen_other_df(data, logical_op)
            prompt, _ = mdp.join_impl_catalog._build_join_codegen_prompt(
                data=data,
                logical_op=logical_op,
                source_cols=source_cols,
                other_df=other_df,
                other_table=right_table_hint,
                last_error="",
            )
            t_in = base_est._safe_cal_tokens(prompt)
            return {
                "t_in_tokens": max(0.0, float(t_in)),
                "t_data_tokens": 0.0,
                "t_template_tokens": max(0.0, float(t_in)),
            }
    except Exception:
        pass

    return {"t_in_tokens": 0.0, "t_data_tokens": 0.0, "t_template_tokens": 0.0}


def _qa_success(data) -> Tuple[int, str]:
    evaluator = Evaluator()
    pred = ""
    try:
        ret = run_din_sql_for_data(
            data=copy.deepcopy(data),
            llm_name="gpt-5.1-codex-mini",
            mode="prepared",
            prepared_sqlite_dir=os.path.join(gv.TMP_DIR, "din_sql_prepared"),
        )
        pred = ret.get("pred_answer", "")
    except Exception:
        pred = ""

    if isinstance(pred, list):
        pred = "|".join([str(x) for x in pred])

    label = str(getattr(data, "label", ""))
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
        "wikitq",
        allow_semantic=True,
        question=data.question,
    )
    return (1 if ok else 0), str(pred)


def _build_payload(
    args,
    records: List[Dict[str, Any]],
    augment_contexts: set,
    normalize_contexts: set,
    join_contexts: set,
    processed_data_num: int,
    scanned_data_num: int,
):
    quality, costs, with_s = base_est.aggregate(records, alpha=args.alpha)
    return {
        "meta": {
            "sample_num": args.sample_num,
            "max_scan_samples": args.max_scan_samples,
            "min_augment_contexts": args.min_augment_contexts,
            "min_normalize_contexts": args.min_normalize_contexts,
            "min_join_contexts": args.min_join_contexts,
            "split": args.split,
            "seed": args.seed,
            "max_base_table_rows": args.max_base_table_rows,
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
            "join_contexts_collected": len(join_contexts),
            "target_reached": (
                (int(args.min_augment_contexts) <= 0 or len(augment_contexts) >= int(args.min_augment_contexts))
                and (int(args.min_normalize_contexts) <= 0 or len(normalize_contexts) >= int(args.min_normalize_contexts))
                and (int(args.min_join_contexts) <= 0 or len(join_contexts) >= int(args.min_join_contexts))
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
    join_contexts: set,
    processed_data_num: int,
    scanned_data_num: int,
):
    payload = _build_payload(
        args=args,
        records=records,
        augment_contexts=augment_contexts,
        normalize_contexts=normalize_contexts,
        join_contexts=join_contexts,
        processed_data_num=processed_data_num,
        scanned_data_num=scanned_data_num,
    )
    save_json(payload, out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample_num", type=int, default=15)
    parser.add_argument("--max_scan_samples", type=int, default=200)
    parser.add_argument("--min_augment_contexts", type=int, default=15)
    parser.add_argument("--min_normalize_contexts", type=int, default=15)
    parser.add_argument("--min_join_contexts", type=int, default=15)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--beta", type=float, default=0.6)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--out_name", type=str, default="operator_estimator_bird")
    parser.add_argument("--resume", type=int, default=1)
    parser.add_argument("--save_every_contexts", type=int, default=1)
    parser.add_argument("--require_sql_join", type=int, default=1)
    parser.add_argument("--max_base_table_rows", type=int, default=3000)
    args = parser.parse_args()

    for provider in ("OPENAI", "QWEN", "GEMINI", "CLAUDE"):
        name = provider + "_KEY_FILE"
        key_path = Path(os.environ.get(name, ""))
        if not key_path.is_file() or not key_path.read_text(encoding="utf-8-sig").strip():
            raise SystemExit(f"Set {name} to a nonempty key file. See README.md.")
    random.seed(args.seed)
    scan_sample_num = max(int(args.sample_num), int(args.max_scan_samples))
    stream_ctx = _prepare_bird_stream_context(
        sample_num=scan_sample_num,
        split=args.split,
        seed=args.seed,
        require_sql_join=(int(args.require_sql_join) == 1),
        max_base_table_rows=int(args.max_base_table_rows),
    )
    scanned_data_num = int(len(stream_ctx.get("questions", [])))

    out_dir = str(ROOT / "result" / "estimators")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{args.out_name}.json")

    mdp = MultiAgentDataPrep(
        llm_name=LLM_NAME,
        logger_root=os.path.join(TMP_DIR, "table_llm_log"),
        logger_file=f"{args.out_name}_{TABLELLM_VERSION}.log",
    )
    records: List[Dict[str, Any]] = []
    augment_contexts = set()
    normalize_contexts = set()
    join_contexts = set()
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
                        elif op_type == "Join":
                            join_contexts.add(cid)
                processed_data_num = int(old_payload.get("meta", {}).get("processed_data_num", 0))
            print(f"[Bird Estimator] resume from existing file: {out_path}, loaded records={len(records)}")
        except Exception as e:
            print(f"[Bird Estimator] resume skipped (load failed): {e}")

    def _targets_met() -> bool:
        aug_ok = True if int(args.min_augment_contexts) <= 0 else len(augment_contexts) >= int(args.min_augment_contexts)
        norm_ok = True if int(args.min_normalize_contexts) <= 0 else len(normalize_contexts) >= int(args.min_normalize_contexts)
        join_ok = True if int(args.min_join_contexts) <= 0 else len(join_contexts) >= int(args.min_join_contexts)
        return aug_ok and norm_ok and join_ok

    contexts_since_save = 0
    for data in _iter_bird_datas(stream_ctx):
        if _targets_met():
            break
        processed_data_num += 1
        try:
            # Streaming mode: skip heavy base cleaning for very large BIRD tables.
            base_data = data

            candidate_plans = mdp.planner.process(base_data)
            chosen_plans = _pick_candidate_plans(candidate_plans)
            if len(chosen_plans) == 0:
                continue

            for plan_i, chosen in enumerate(chosen_plans):
                if _targets_met():
                    break

                chains = chosen.get("logical_ops", [])
                types = _plan_type(chains)
                target_indices = [i for i, op in enumerate(chains) if str(op.type) in TARGET_OP_TYPES]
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
                    target_type = str(target_op.type)
                    if target_type == "Augment" and int(args.min_augment_contexts) > 0 and len(augment_contexts) >= int(args.min_augment_contexts):
                        continue
                    if target_type == "Normalize" and int(args.min_normalize_contexts) > 0 and len(normalize_contexts) >= int(args.min_normalize_contexts):
                        continue
                    if target_type == "Join" and int(args.min_join_contexts) > 0 and len(join_contexts) >= int(args.min_join_contexts):
                        continue

                    candidates = _build_candidates_for_operator(target_type)
                    if len(candidates) == 0:
                        continue
                    context_id = f"{data.id}|{plan_scope}|{target_idx}"
                    if context_id in done_contexts:
                        continue

                    for ci, cand in enumerate(candidates):
                        key = (context_id, ci, target_type, cand["impl_id"], cand["model"])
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
                        run_data, traces, exec_ok, err_msg = base_est._execute_plan_with_assignment(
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
                        token_cost = target_trace.get(
                            "token_cost",
                            {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_calls": 0},
                        )

                        rec = {
                            "data_id": data.id,
                            "context_id": context_id,
                            "candidate_id": ci,
                            "plan_type": list(types),
                            "target_op_index": target_idx,
                            "op_type": target_type,
                            "impl_id": cand["impl_id"],
                            "model": cand["model"],
                            "exec_success": 1 if exec_ok else 0,
                            "qa_success": qa_ok,
                            "utility": base_est._utility(1 if exec_ok else 0, qa_ok, args.beta),
                            "llm_calls": llm_calls,
                            "token_cost": token_cost,
                            "t_in_tokens": float(prompt_breakdown.get("t_in_tokens", 0.0)),
                            "t_data_tokens": float(prompt_breakdown.get("t_data_tokens", 0.0)),
                            "t_template_tokens": float(prompt_breakdown.get("t_template_tokens", 0.0)),
                            "K_i_budget": int(base_est._llm_call_budget_for_impl(cand["impl_id"])),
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
                    if target_type == "Augment":
                        augment_contexts.add(context_id)
                    elif target_type == "Normalize":
                        normalize_contexts.add(context_id)
                    elif target_type == "Join":
                        join_contexts.add(context_id)

                    contexts_since_save += 1
                    if int(args.save_every_contexts) > 0 and contexts_since_save >= int(args.save_every_contexts):
                        _save_checkpoint(
                            out_path=out_path,
                            args=args,
                            records=records,
                            augment_contexts=augment_contexts,
                            normalize_contexts=normalize_contexts,
                            join_contexts=join_contexts,
                            processed_data_num=processed_data_num,
                            scanned_data_num=scanned_data_num,
                        )
                        contexts_since_save = 0
        except Exception as e:
            print(f"[Bird Estimator] skip data_id={data.id} due to error: {e}")
            _save_checkpoint(
                out_path=out_path,
                args=args,
                records=records,
                augment_contexts=augment_contexts,
                normalize_contexts=normalize_contexts,
                join_contexts=join_contexts,
                processed_data_num=processed_data_num,
                scanned_data_num=scanned_data_num,
            )
            continue

    _save_checkpoint(
        out_path=out_path,
        args=args,
        records=records,
        augment_contexts=augment_contexts,
        normalize_contexts=normalize_contexts,
        join_contexts=join_contexts,
        processed_data_num=processed_data_num,
        scanned_data_num=scanned_data_num,
    )
    if not records:
        raise RuntimeError("No profiling records collected. Check the model and data settings.")
    print(f"[Bird Estimator] saved to: {out_path}")


if __name__ == "__main__":
    main()
