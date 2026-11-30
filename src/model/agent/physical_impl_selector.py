import copy
import json
import math
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd

from global_values import DEFAULT_ROW_CUT, MAX_INPUT_LIMIT, MAX_OUTPUT_LIMIT
from src.tools.utils import cal_tokens
from src.tools.utils import df_to_str_columns_add_quo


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
    "qwen3.5-max": {"input": 1.20, "output": 6.00},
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

SUPPORTED_IMPL_IDS = {
    "direct_reasoning",
    "direct_critic_refine",
    "direct_codegen",
    "codegen_self_correction",
    "param_generation",
    "param_generation_self_correction",
}

DIRECT_IMPL_IDS = {
    "direct_reasoning",
    "direct_critic_refine",
}

QUALITY_OP_TYPES = {"Augment", "Normalize", "Join"}


def _connect_readonly_sqlite(db_path: str):
    try:
        uri = Path(str(db_path)).resolve().as_uri() + "?mode=ro&immutable=1"
        return sqlite3.connect(uri, uri=True, timeout=30)
    except Exception:
        return sqlite3.connect(str(db_path), timeout=30)


def _format_numeric_join_key(v):
    if pd.isna(v):
        return pd.NA
    fv = float(v)
    if fv.is_integer():
        return str(int(fv))
    return format(fv, ".15g")


def _canonical_join_key_pair(left_s: pd.Series, right_s: pd.Series) -> Tuple[pd.Series, pd.Series]:
    left_non_null = left_s.notna()
    right_non_null = right_s.notna()
    left_num = pd.to_numeric(left_s, errors="coerce")
    right_num = pd.to_numeric(right_s, errors="coerce")
    left_all_numeric = bool(left_non_null.any()) and bool(left_num[left_non_null].notna().all())
    right_all_numeric = bool(right_non_null.any()) and bool(right_num[right_non_null].notna().all())
    if left_all_numeric and right_all_numeric:
        return (
            left_num.map(_format_numeric_join_key).astype("string"),
            right_num.map(_format_numeric_join_key).astype("string"),
        )
    return left_s.astype("string"), right_s.astype("string")


def _merge_with_canonical_join_keys(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_on: List[str],
    right_on: List[str],
    how: str = "inner",
    suffixes: Tuple[str, str] = ("_x", "_y"),
) -> pd.DataFrame:
    normalize_keys = any(left_df[l].dtype != right_df[r].dtype for l, r in zip(left_on, right_on))
    if not normalize_keys:
        return pd.merge(
            left_df,
            right_df,
            how=how,
            left_on=left_on,
            right_on=right_on,
            suffixes=suffixes,
        )

    left_work = left_df.copy()
    right_work = right_df.copy()
    merge_left: List[str] = []
    merge_right: List[str] = []
    for i, (lcol, rcol) in enumerate(zip(left_on, right_on)):
        lk = f"__canonical_join_key_left_{i}"
        rk = f"__canonical_join_key_right_{i}"
        left_work[lk], right_work[rk] = _canonical_join_key_pair(left_work[lcol], right_work[rcol])
        merge_left.append(lk)
        merge_right.append(rk)

    merged = pd.merge(
        left_work,
        right_work,
        how=how,
        left_on=merge_left,
        right_on=merge_right,
        suffixes=suffixes,
    )
    return merged.drop(columns=[c for c in merge_left + merge_right if c in merged.columns])


class PhysicalImplementationSelector:
    """
    Select physical implementations under a budget using greedy cascade.
    """

    def __init__(
        self,
        estimator_result_path: str,
        augment_fallback_estimator_path: Optional[str] = None,
        cost_mode: str = "expected",
        min_q: float = 1e-6,
        kappa: float = 0.0,
    ):
        self.estimator_result_path = estimator_result_path
        self.augment_fallback_estimator_path = str(augment_fallback_estimator_path or "").strip()
        self.cost_mode = str(cost_mode).strip().lower()
        if self.cost_mode not in {"expected", "upper"}:
            raise ValueError("E: cost_mode must be one of {'expected', 'upper'}.")
        self.min_q = max(1e-12, float(min_q))
        self.kappa = max(0.0, float(kappa))
        self.estimator_merge_info: Dict[str, Any] = {
            "fallback_path": self.augment_fallback_estimator_path,
            "fallback_used": False,
            "fallback_added_quality": 0,
            "fallback_added_cost": 0,
            "fallback_added_quality_by_op": {},
            "fallback_added_cost_by_op": {},
            # Backward-compatible keys.
            "augment_fallback_path": self.augment_fallback_estimator_path,
            "augment_fallback_used": False,
            "augment_fallback_added_quality": 0,
            "augment_fallback_added_cost": 0,
        }
        self.online_N_by_op: Dict[str, int] = {}
        self.online_fail_by_op_impl_model: Dict[Tuple[str, str, str], int] = {}
        self._load_estimates()

    def get_online_quality_state(self) -> Dict[str, Any]:
        return {
            "kappa": float(self.kappa),
            "N_by_op": {k: int(v) for k, v in self.online_N_by_op.items()},
            "fail_by_op_impl_model": {
                f"{k[0]}|{k[1]}|{k[2]}": int(v)
                for k, v in self.online_fail_by_op_impl_model.items()
            },
        }

    def load_online_quality_state(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        if "kappa" in state:
            try:
                self.kappa = max(0.0, float(state["kappa"]))
            except Exception:
                pass
        n_by_op = state.get("N_by_op", {})
        if isinstance(n_by_op, dict):
            self.online_N_by_op = {str(k): int(v) for k, v in n_by_op.items()}
        fail_dic = state.get("fail_by_op_impl_model", {})
        parsed_fail: Dict[Tuple[str, str, str], int] = {}
        if isinstance(fail_dic, dict):
            for k, v in fail_dic.items():
                parts = str(k).split("|")
                if len(parts) != 3:
                    continue
                parsed_fail[(parts[0], parts[1], parts[2])] = int(v)
        self.online_fail_by_op_impl_model = parsed_fail

    def update_online_quality_feedback(self, chains, assignment: Dict[int, Dict[str, Any]], qa_success: int) -> None:
        fail = 0 if int(qa_success) == 1 else 1
        for idx, op in enumerate(chains):
            op_type = str(getattr(op, "type", ""))
            if op_type not in QUALITY_OP_TYPES:
                continue
            conf = assignment.get(idx)
            if not isinstance(conf, dict):
                continue
            impl_id = str(conf.get("impl_id", ""))
            model = str(conf.get("model", ""))
            self.online_N_by_op[op_type] = int(self.online_N_by_op.get(op_type, 0)) + 1
            if fail == 1:
                k = (op_type, impl_id, model)
                self.online_fail_by_op_impl_model[k] = int(self.online_fail_by_op_impl_model.get(k, 0)) + 1

    def _q_penalty(self, op_type: str, impl_id: str, model: str) -> float:
        n_total = float(self.online_N_by_op.get(str(op_type), 0))
        n_fail = float(self.online_fail_by_op_impl_model.get((str(op_type), str(impl_id), str(model)), 0))
        return float(self.kappa) * math.sqrt(n_fail / (n_total + 1.0))

    def _effective_q(self, op_type: str, impl_id: str, model: str, q_off: float) -> float:
        return max(self.min_q, float(q_off) - self._q_penalty(op_type, impl_id, model))

    def _load_estimates(self):
        with open(self.estimator_result_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        quality = payload.get("quality_estimates", {})
        costs = payload.get("cost_estimates", {})
        if not isinstance(quality, dict) or not isinstance(costs, dict):
            raise ValueError("E: invalid estimator result format.")

        fallback_path = str(self.augment_fallback_estimator_path).strip()
        if len(fallback_path) > 0:
            try:
                with open(fallback_path, "r", encoding="utf-8") as f:
                    fallback_payload = json.load(f)
                fallback_quality = fallback_payload.get("quality_estimates", {})
                fallback_costs = fallback_payload.get("cost_estimates", {})
                if isinstance(fallback_quality, dict) and isinstance(fallback_costs, dict):
                    added_q = 0
                    added_c = 0
                    added_q_by_op: Dict[str, int] = {}
                    added_c_by_op: Dict[str, int] = {}
                    for key, qv in fallback_quality.items():
                        op_type = str((qv or {}).get("op_type", "")).strip() or "Unknown"
                        cv = fallback_costs.get(key)
                        if cv is None:
                            continue

                        if key not in quality:
                            quality[key] = qv
                            added_q += 1
                            added_q_by_op[op_type] = int(added_q_by_op.get(op_type, 0)) + 1
                        if key not in costs:
                            costs[key] = cv
                            added_c += 1
                            added_c_by_op[op_type] = int(added_c_by_op.get(op_type, 0)) + 1

                    self.estimator_merge_info["fallback_added_quality"] = int(added_q)
                    self.estimator_merge_info["fallback_added_cost"] = int(added_c)
                    self.estimator_merge_info["fallback_used"] = bool((added_q + added_c) > 0)
                    self.estimator_merge_info["fallback_added_quality_by_op"] = added_q_by_op
                    self.estimator_merge_info["fallback_added_cost_by_op"] = added_c_by_op
                    # Backward-compatible keys.
                    self.estimator_merge_info["augment_fallback_added_quality"] = int(added_q)
                    self.estimator_merge_info["augment_fallback_added_cost"] = int(added_c)
                    self.estimator_merge_info["augment_fallback_used"] = bool((added_q + added_c) > 0)
            except Exception:
                # Keep primary estimator behavior if fallback file is unavailable or malformed.
                pass

        self.by_op: Dict[str, List[Dict[str, Any]]] = {}
        self.by_op_impl_model: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for key, qv in quality.items():
            cv = costs.get(key)
            if cv is None:
                continue
            op_type = str(qv.get("op_type", ""))
            impl_id = str(qv.get("impl_id", ""))
            model = str(qv.get("model", ""))
            if impl_id not in SUPPORTED_IMPL_IDS:
                continue
            q = float(qv.get("Q", 0.0))
            cost_key = "expected_cost_usd" if self.cost_mode == "expected" else "upper_bound_cost_usd"
            c = float(cv.get(cost_key, 0.0))
            item = {
                "op_type": op_type,
                "impl_id": impl_id,
                "model": model,
                "Q_off": max(self.min_q, q),
                "static_cost": max(0.0, c),
                "avg_calls": max(0.0, float(cv.get("avg_calls", 0.0))),
                "k_calls": max(0.0, float(cv.get("K_i_budget", 0.0))),
                "t_in_bar": max(0.0, float(cv.get("t_in_bar", 0.0))),
                "t_out_hat": max(0.0, float(cv.get("t_out_hat", 0.0))),
                "t_template_bar": max(0.0, float(cv.get("t_template_bar", 0.0))),
                "t_data_bar": max(0.0, float(cv.get("t_data_bar", 0.0))),
                "t_out_off": max(0.0, float(cv.get("t_out_off", 0.0))),
                "rho_out_per_data_token_mean": max(0.0, float(cv.get("rho_out_per_data_token_mean", 0.0))),
                "direct_output_from_data": bool(cv.get("direct_output_from_data", False)),
                "raw_quality": qv,
                "raw_cost": cv,
            }
            self.by_op.setdefault(op_type, []).append(item)
            self.by_op_impl_model[(op_type, impl_id, model)] = item

    def _candidates_for_op(self, op_type: str) -> List[Dict[str, Any]]:
        return list(self.by_op.get(str(op_type), []))

    def _safe_cal_tokens(self, text: str) -> float:
        try:
            return float(cal_tokens(text))
        except Exception:
            return max(1.0, float(len(text)) / 4.0)

    def _effective_table_tokens_for_op2coder(self, mdp, data, op_cols, op_req: str) -> float:
        row_len = min(int(len(data.tbl)), int(DEFAULT_ROW_CUT))
        if row_len <= 0:
            return 0.0
        glb = mdp.op2coder._ans_gen_prompt.__globals__
        demo = glb.get("DEMO_OP2CODE", "")
        query_t = glb.get("QUERY_OP2CODE", "")
        col_str = ", ".join([f"`{col}`" for col in op_cols])
        best_table = ""
        for row_lim in range(row_len, 0, -2):
            table_ret = df_to_str_columns_add_quo(
                df=data.tbl,
                exclude_cols=[c for c in data.tbl.columns if c not in op_cols],
                cut_line=row_lim,
            )
            query = query_t.format(table=table_ret, col=col_str, question=op_req)
            prompt = demo + "\n\n" + query
            best_table = table_ret
            if self._safe_cal_tokens(prompt) <= float(MAX_INPUT_LIMIT - MAX_OUTPUT_LIMIT):
                break
        return self._safe_cal_tokens(best_table)

    def _effective_table_tokens_for_programmer(self, agent, data, op_cols, op_req: str) -> float:
        row_len = min(int(len(data.tbl)), int(DEFAULT_ROW_CUT))
        if row_len <= 0:
            return 0.0
        catalog = agent.PROMPT["_catalog"]
        head = agent.PROMPT["_head"]
        query_temp = agent.PROMPT["_query"]
        col_str = ", ".join([f"`{col}`" for col in op_cols])
        fewshot_demos = "\n\n".join([agent._get_physical_op_prompt(op_type) for op_type in catalog])
        best_table = ""
        for row_lim in range(row_len, 0, -2):
            table = df_to_str_columns_add_quo(
                df=data.tbl,
                exclude_cols=[c for c in data.tbl.columns if c not in op_cols],
                cut_line=row_lim,
            )
            query = query_temp.format(table=table, col=col_str, question=op_req)
            prompt = head + "\n\n" + fewshot_demos + "\n\n" + query
            best_table = table
            if self._safe_cal_tokens(prompt) <= float(MAX_INPUT_LIMIT - MAX_OUTPUT_LIMIT):
                break
        return self._safe_cal_tokens(best_table)

    def _estimate_join_input_components_online(self, data, op, impl_id: str, mdp) -> Dict[str, float]:
        if not hasattr(mdp, "join_impl_catalog"):
            raise ValueError("E: online Join cost estimation requires mdp.join_impl_catalog.")

        impl_id = str(impl_id).strip().lower()
        catalog = mdp.join_impl_catalog

        if impl_id in {"param_generation", "param_generation_self_correction"}:
            prompt, _ = catalog._build_param_prompt(data, op)
        elif impl_id in {"direct_codegen", "codegen_self_correction"}:
            source_cols = catalog._codegen_source_cols(data, op)
            other_df, other_table = catalog._prepare_codegen_other_df(data, op)
            prompt, _ = catalog._build_join_codegen_prompt(
                data=data,
                logical_op=op,
                source_cols=source_cols,
                other_df=other_df,
                other_table=other_table,
            )
        else:
            raise ValueError(f"E: unsupported Join implementation for online cost estimation: {impl_id}")

        t_in = self._safe_cal_tokens(prompt)
        if t_in <= 0.0:
            raise ValueError(f"E: online Join cost estimation produced empty prompt for {impl_id}.")
        return {
            "t_in": max(0.0, float(t_in)),
            "t_data": max(0.0, float(t_in)),
            "t_template": 0.0,
        }

    def _estimate_input_components_online(self, data, op, impl_id: str, mdp=None) -> Dict[str, float]:
        if data is None or mdp is None:
            raise ValueError("E: online cost estimation requires both data and mdp.")
        try:
            op_type = str(getattr(op, "type", ""))
            op_cols = [c for c in (getattr(op, "cols", []) or []) if c in data.tbl.columns]
            op_req = str(getattr(op, "req", ""))
            impl_id = str(impl_id).strip().lower()

            if op_type == "Join":
                return self._estimate_join_input_components_online(data, op, impl_id, mdp)

            if op_type in {"Augment", "Normalize"} and len(op_cols) == 0:
                raise ValueError(f"E: online cost estimation has no valid columns for {op_type}.")

            if impl_id in DIRECT_IMPL_IDS:
                prompt = mdp.direct_llm_executor._generate_prompt(data, op_type, op_cols, op_req)
                row_ids = data.tbl["row_id"].tolist() if "row_id" in data.tbl.columns else list(range(len(data.tbl)))
                rel_cols = {c: data.tbl[c].tolist() for c in op_cols}
                data_payload = json.dumps({"row_ids": row_ids, "columns": rel_cols}, ensure_ascii=False)
                t_in = self._safe_cal_tokens(prompt)
                t_data_sample = self._safe_cal_tokens(data_payload)
                t_data = self._direct_data_tokens_from_column_totals(data, op_cols)
                if t_data is None:
                    row_count = self._estimated_row_count(data)
                    sample_rows = max(1.0, float(len(data.tbl)))
                    t_data = float(t_data_sample) * max(1.0, float(row_count) / sample_rows)
                return {
                    "t_in": max(0.0, float(t_in - t_data_sample + t_data)),
                    "t_data": max(0.0, float(t_data)),
                    "t_template": max(0.0, float(t_in - t_data_sample)),
                }

            if impl_id in {"direct_codegen", "codegen_self_correction"}:
                prompt = mdp.op2coder._ans_gen_prompt(data, op_cols, op_req)
                t_in = self._safe_cal_tokens(prompt)
                t_data = self._effective_table_tokens_for_op2coder(mdp, data, op_cols, op_req)
                return {
                    "t_in": max(0.0, float(t_in)),
                    "t_data": max(0.0, float(t_data)),
                    "t_template": max(0.0, float(t_in - t_data)),
                }

            if impl_id in {"param_generation", "param_generation_self_correction"}:
                if op_type == "Augment":
                    prompt = mdp.augmenter._generate_prompt(data, op_cols, op_req)
                    t_in = self._safe_cal_tokens(prompt)
                    t_data = self._effective_table_tokens_for_programmer(mdp.augmenter, data, op_cols, op_req)
                    return {
                        "t_in": max(0.0, float(t_in)),
                        "t_data": max(0.0, float(t_data)),
                        "t_template": max(0.0, float(t_in - t_data)),
                    }
                if op_type == "Normalize":
                    prompt = mdp.normalizer._generate_prompt(data, op_cols, op_req)
                    t_in = self._safe_cal_tokens(prompt)
                    t_data = self._effective_table_tokens_for_programmer(mdp.normalizer, data, op_cols, op_req)
                    return {
                        "t_in": max(0.0, float(t_in)),
                        "t_data": max(0.0, float(t_data)),
                        "t_template": max(0.0, float(t_in - t_data)),
                    }

            raise ValueError(
                f"E: unsupported implementation for online cost estimation: {op_type}|{impl_id}"
            )
        except Exception as e:
            raise ValueError(
                f"E: online cost estimation failed for "
                f"{str(getattr(op, 'type', ''))}|{str(impl_id)}: {e}"
            )

    def _estimate_output_tokens_online(self, cand: Dict[str, Any], t_data_online: float) -> float:
        direct_output_from_data = bool(cand.get("direct_output_from_data", False))
        if direct_output_from_data:
            rho = max(0.0, float(cand.get("rho_out_per_data_token_mean", 0.0)))
            return rho * max(0.0, float(t_data_online))
        return max(0.0, float(cand.get("t_out_off", 0.0)))

    def _candidate_cost(self, cand: Dict[str, Any], data, op, mdp=None) -> float:
        static_cost = max(0.0, float(cand.get("static_cost", 0.0)))
        if data is None:
            return static_cost

        model = str(cand.get("model", ""))
        price = MODEL_PRICING_PER_1M.get(model)
        if price is None:
            raise ValueError(f"E: missing model pricing for online cost estimation: {model}")

        calls = float(cand.get("avg_calls", 0.0)) if self.cost_mode == "expected" else float(cand.get("k_calls", 0.0))
        calls = max(0.0, calls)
        if calls <= 0.0:
            raise ValueError(
                f"E: invalid call count for online cost estimation: "
                f"{cand.get('op_type', '')}|{cand.get('impl_id', '')}|{model}"
            )

        in_comp = self._estimate_input_components_online(
            data=data,
            op=op,
            impl_id=str(cand.get("impl_id", "")),
            mdp=mdp,
        )
        t_data_online = float(in_comp.get("t_data", 0.0))
        t_template_online = float(in_comp.get("t_template", 0.0))
        if t_template_online <= 0.0 and t_data_online <= 0.0:
            raise ValueError(
                "E: online cost estimation returned zero input components; "
                "refusing to fall back to historical average cost."
            )
        t_out_hat = self._estimate_output_tokens_online(cand=cand, t_data_online=t_data_online)
        lam_in = float(price["input"]) / 1_000_000.0
        lam_out = float(price["output"]) / 1_000_000.0
        return calls * (lam_in * (t_template_online + t_data_online) + lam_out * t_out_hat)

    def _resolve_join_key_for_df(self, df: pd.DataFrame, table_name: str, key: str) -> str:
        cols = list(getattr(df, "columns", []))
        direct = f"{str(table_name).strip()}.{str(key).strip()}"
        if direct in cols:
            return direct
        if str(key).strip() in cols:
            return str(key).strip()

        direct_low = direct.lower()
        key_low = str(key).strip().lower()
        for c in cols:
            cs = str(c)
            if cs.lower() == direct_low or cs.lower() == key_low:
                return cs
        for c in cols:
            cs = str(c)
            if cs.lower().endswith("." + key_low):
                return cs
        raise ValueError(f"E: cannot resolve join key `{table_name}.{key}` in current dataframe.")

    def _estimated_row_count(self, data) -> float:
        if data is None:
            return 0.0
        try:
            est = float(getattr(data, "_online_estimated_row_count", 0.0) or 0.0)
        except Exception:
            est = 0.0
        try:
            cur = float(len(getattr(data, "tbl", [])))
        except Exception:
            cur = 0.0
        return max(est, cur)

    def _key_count_frame(self, df: pd.DataFrame, key_cols: List[str]) -> pd.DataFrame:
        if df is None or len(df) == 0 or len(key_cols) == 0:
            return pd.DataFrame()
        keys = df[key_cols].copy()
        key_names = [f"__k{i}" for i in range(len(key_cols))]
        keys.columns = key_names
        return keys.groupby(key_names, dropna=False).size().reset_index(name="__n")

    def _group_key(self, cols: List[str]) -> Tuple[str, ...]:
        return tuple(str(c) for c in cols)

    def _named_count_frame(self, df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
        group_cols = [str(c) for c in group_cols]
        if df is None or len(df) == 0 or len(group_cols) == 0:
            return pd.DataFrame(columns=group_cols + ["__n"])
        return df[group_cols].groupby(group_cols, dropna=False).size().reset_index(name="__n")

    def _metadata_count_frame(self, data, group_cols: List[str]) -> Optional[pd.DataFrame]:
        counts = getattr(data, "_online_group_counts", None)
        if not isinstance(counts, dict):
            return None
        frame = counts.get(self._group_key(group_cols))
        if isinstance(frame, pd.DataFrame):
            return frame.copy()
        return None

    def _side_count_frame(self, data, df: pd.DataFrame, group_cols: List[str], prefer_metadata: bool) -> pd.DataFrame:
        group_cols = [str(c) for c in group_cols]
        if prefer_metadata:
            frame = self._metadata_count_frame(data, group_cols)
            if frame is not None:
                return frame
        return self._named_count_frame(df, group_cols)

    def _common_join_counts(
        self,
        left_counts: pd.DataFrame,
        right_counts: pd.DataFrame,
        left_on: List[str],
        right_on: List[str],
    ) -> pd.DataFrame:
        if len(left_counts) == 0 or len(right_counts) == 0:
            return pd.DataFrame()
        normalize_keys = any(left_counts[l].dtype != right_counts[r].dtype for l, r in zip(left_on, right_on))
        try:
            if normalize_keys:
                def _format_numeric_key(v):
                    if pd.isna(v):
                        return pd.NA
                    fv = float(v)
                    if fv.is_integer():
                        return str(int(fv))
                    return format(fv, ".15g")

                def _canonical_pair(left_s: pd.Series, right_s: pd.Series) -> Tuple[pd.Series, pd.Series]:
                    left_non_null = left_s.notna()
                    right_non_null = right_s.notna()
                    left_num = pd.to_numeric(left_s, errors="coerce")
                    right_num = pd.to_numeric(right_s, errors="coerce")
                    left_all_numeric = bool(left_non_null.any()) and bool(left_num[left_non_null].notna().all())
                    right_all_numeric = bool(right_non_null.any()) and bool(right_num[right_non_null].notna().all())
                    if left_all_numeric and right_all_numeric:
                        return (
                            left_num.map(_format_numeric_key).astype("string"),
                            right_num.map(_format_numeric_key).astype("string"),
                        )
                    return left_s.astype("string"), right_s.astype("string")

                left_work = left_counts.copy()
                right_work = right_counts.copy()
                merge_left: List[str] = []
                merge_right: List[str] = []
                for i, (lcol, rcol) in enumerate(zip(left_on, right_on)):
                    lk = f"__online_join_key_left_{i}"
                    rk = f"__online_join_key_right_{i}"
                    left_work[lk], right_work[rk] = _canonical_pair(left_work[lcol], right_work[rcol])
                    merge_left.append(lk)
                    merge_right.append(rk)
                common = left_work.merge(
                    right_work,
                    left_on=merge_left,
                    right_on=merge_right,
                    how="inner",
                    suffixes=("_left", "_right"),
                )
            else:
                common = left_counts.merge(
                    right_counts,
                    left_on=left_on,
                    right_on=right_on,
                    how="inner",
                    suffixes=("_left", "_right"),
                )
        except ValueError as e:
            raise ValueError(
                "E: incompatible join key dtypes during online cost estimation: "
                f"{left_on} vs {right_on}: {e}"
            )
        if len(common) == 0:
            return common
        if normalize_keys:
            for i in range(len(left_on)):
                common[f"__k{i}"] = common[f"__online_join_key_left_{i}"]
        else:
            rename_map: Dict[str, str] = {}
            for i, col in enumerate(left_on):
                rename_map[str(col)] = f"__k{i}"
            common = common.rename(columns=rename_map)
        keep_cols = [f"__k{i}" for i in range(len(left_on))] + ["__n_left", "__n_right"]
        return common[keep_cols]

    def _estimate_inner_join_rows(
        self,
        left_counts: pd.DataFrame,
        right_counts: pd.DataFrame,
        left_on: List[str],
        right_on: List[str],
    ) -> Tuple[float, pd.DataFrame]:
        if len(left_counts) == 0 or len(right_counts) == 0:
            return 0.0, pd.DataFrame()
        common = self._common_join_counts(left_counts, right_counts, left_on, right_on)
        if len(common) == 0:
            return 0.0, common
        estimated_rows = float((common["__n_left"] * common["__n_right"]).sum())
        return estimated_rows, common

    def _joined_count_frame_for_group(
        self,
        data,
        left_df: pd.DataFrame,
        right_df: pd.DataFrame,
        left_on: List[str],
        right_on: List[str],
        group_cols: List[str],
        left_prefer_metadata: bool,
        right_prefer_metadata: bool,
    ) -> pd.DataFrame:
        group_cols = [str(c) for c in group_cols]
        if len(group_cols) == 0:
            return pd.DataFrame()
        left_cols = [c for c in group_cols if c in left_df.columns]
        right_cols = [c for c in group_cols if c in right_df.columns and c not in left_cols]
        left_group = list(dict.fromkeys([str(c) for c in left_on] + left_cols))
        right_group = list(dict.fromkeys([str(c) for c in right_on] + right_cols))
        left_counts = self._side_count_frame(data, left_df, left_group, prefer_metadata=left_prefer_metadata)
        right_counts = self._side_count_frame(data, right_df, right_group, prefer_metadata=right_prefer_metadata)
        if len(left_counts) == 0 or len(right_counts) == 0:
            return pd.DataFrame(columns=group_cols + ["__n"])
        normalize_keys = any(left_counts[l].dtype != right_counts[r].dtype for l, r in zip(left_on, right_on))
        merge_left = list(left_on)
        merge_right = list(right_on)
        if normalize_keys:
            left_counts = left_counts.copy()
            right_counts = right_counts.copy()
            merge_left = []
            merge_right = []
            for i, (lcol, rcol) in enumerate(zip(left_on, right_on)):
                lk = f"__group_join_key_left_{i}"
                rk = f"__group_join_key_right_{i}"
                left_counts[lk], right_counts[rk] = _canonical_join_key_pair(left_counts[lcol], right_counts[rcol])
                merge_left.append(lk)
                merge_right.append(rk)
        merged = left_counts.merge(
            right_counts,
            left_on=merge_left,
            right_on=merge_right,
            how="inner",
            suffixes=("_left", "_right"),
        )
        if len(merged) == 0:
            return pd.DataFrame(columns=group_cols + ["__n"])
        merged["__n"] = merged["__n_left"] * merged["__n_right"]
        missing = [c for c in group_cols if c not in merged.columns]
        if len(missing) > 0:
            return pd.DataFrame(columns=group_cols + ["__n"])
        return merged[group_cols + ["__n"]].groupby(group_cols, dropna=False)["__n"].sum().reset_index()

    def _sample_rows_for_join_keys(self, df: pd.DataFrame, key_cols: List[str], common_keys: pd.DataFrame, row_limit: int) -> pd.DataFrame:
        if df is None or len(df) == 0 or len(key_cols) == 0 or len(common_keys) == 0:
            return pd.DataFrame(columns=list(getattr(df, "columns", [])))
        key_names = [f"__k{i}" for i in range(len(key_cols))]
        keys = common_keys[key_names].drop_duplicates().head(max(1, int(row_limit))).copy()
        row_keys = df[key_cols].copy()
        row_keys.columns = key_names
        for key_name in key_names:
            if key_name in row_keys.columns and key_name in keys.columns and row_keys[key_name].dtype != keys[key_name].dtype:
                row_keys[key_name], keys[key_name] = _canonical_join_key_pair(row_keys[key_name], keys[key_name])
        row_keys["__row_pos"] = range(len(row_keys))
        matched = row_keys.merge(keys, on=key_names, how="inner")
        if len(matched) == 0:
            return pd.DataFrame(columns=list(df.columns))
        positions = matched["__row_pos"].head(max(1, int(row_limit))).tolist()
        return df.iloc[positions].copy()

    def _json_value_token_sum(self, vals: List[Any]) -> float:
        total = 0.0
        for v in vals:
            try:
                text = json.dumps(v, ensure_ascii=False)
            except Exception:
                text = json.dumps(str(v), ensure_ascii=False)
            total += self._safe_cal_tokens(text)
        return float(total)

    def _token_sums_by_key(self, df: pd.DataFrame, key_cols: List[str], value_col: str) -> pd.DataFrame:
        if df is None or len(df) == 0 or len(key_cols) == 0 or value_col not in df.columns:
            return pd.DataFrame()
        key_names = [f"__k{i}" for i in range(len(key_cols))]
        work = df[key_cols + [value_col]].copy()
        work.columns = key_names + ["__value"]
        toks: List[float] = []
        for v in work["__value"].tolist():
            try:
                text = json.dumps(v, ensure_ascii=False)
            except Exception:
                text = json.dumps(str(v), ensure_ascii=False)
            toks.append(float(self._safe_cal_tokens(text)))
        work["__tok"] = toks
        return work.groupby(key_names, dropna=False)["__tok"].sum().reset_index()

    def _weighted_join_column_token_totals(
        self,
        left_df: pd.DataFrame,
        right_df: pd.DataFrame,
        left_on: List[str],
        right_on: List[str],
        common_keys: pd.DataFrame,
    ) -> Dict[str, float]:
        if len(common_keys) == 0:
            return {}
        key_names = [f"__k{i}" for i in range(len(left_on))]
        totals: Dict[str, float] = {}
        right_weights = common_keys[key_names + ["__n_right"]].copy()
        left_weights = common_keys[key_names + ["__n_left"]].copy()

        for col in left_df.columns:
            by_key = self._token_sums_by_key(left_df, left_on, str(col))
            if len(by_key) == 0:
                totals[str(col)] = 0.0
                continue
            for key_name in key_names:
                if key_name in by_key.columns and key_name in right_weights.columns and by_key[key_name].dtype != right_weights[key_name].dtype:
                    by_key[key_name], right_weights[key_name] = _canonical_join_key_pair(by_key[key_name], right_weights[key_name])
            weighted = by_key.merge(right_weights, on=key_names, how="inner")
            totals[str(col)] = float((weighted["__tok"] * weighted["__n_right"]).sum())

        for col in right_df.columns:
            col_name = str(col)
            by_key = self._token_sums_by_key(right_df, right_on, col_name)
            if len(by_key) == 0:
                totals[col_name] = 0.0
                continue
            for key_name in key_names:
                if key_name in by_key.columns and key_name in left_weights.columns and by_key[key_name].dtype != left_weights[key_name].dtype:
                    by_key[key_name], left_weights[key_name] = _canonical_join_key_pair(by_key[key_name], left_weights[key_name])
            weighted = by_key.merge(left_weights, on=key_names, how="inner")
            totals[col_name] = float((weighted["__tok"] * weighted["__n_left"]).sum())

        return totals

    def _direct_data_tokens_from_column_totals(self, data, op_cols: List[str]) -> Optional[float]:
        totals = getattr(data, "_online_column_token_totals", None)
        if not isinstance(totals, dict):
            return None
        missing = [c for c in op_cols if c not in totals]
        if len(missing) > 0:
            return None
        row_count = max(0.0, self._estimated_row_count(data))
        # Account for JSON list punctuation and row_ids with a conservative per-row overhead.
        return float(sum(float(totals[c]) for c in op_cols) + (2.0 * row_count))

    def _load_prefixed_db_table_for_estimation(self, data, table_name: str, alias: str = "") -> pd.DataFrame:
        db_path = str(getattr(data, "db_path", "") or "").strip()
        t = str(table_name).strip()
        if len(db_path) == 0 or len(t) == 0:
            return pd.DataFrame()
        safe_table = t.replace('"', '""')
        conn = _connect_readonly_sqlite(db_path)
        try:
            df = pd.read_sql_query(f'SELECT * FROM "{safe_table}"', conn)
        finally:
            conn.close()
        prefix_name = str(alias).strip() if isinstance(alias, str) and len(str(alias).strip()) > 0 else t
        df.columns = [f"{prefix_name}.{str(c)}" for c in df.columns]
        return df

    def _advance_estimation_data(self, data, op, mdp=None, future_cols: Optional[Set[str]] = None):
        if data is None:
            return None

        op_type = str(getattr(op, "type", ""))
        if op_type == "Filter":
            out = copy.deepcopy(data)
            cols = [c for c in (getattr(op, "cols", []) or []) if c in out.tbl.columns]
            if len(cols) > 0:
                out.tbl = out.tbl[cols].copy()
            return out

        if op_type in {"Normalize", "Augment"}:
            return data

        if op_type != "Join":
            return data
        if mdp is None or not hasattr(mdp, "join_impl_catalog"):
            raise ValueError("E: online cost estimation cannot advance Join without mdp.join_impl_catalog.")

        catalog = mdp.join_impl_catalog
        join_columns = catalog._parse_join_columns(op, data)
        table_to_keys: Dict[str, List[str]] = {}
        table_order: List[str] = []
        for jc in join_columns:
            if not isinstance(jc, str) or "." not in jc:
                continue
            table_name, key = jc.split(".", 1)
            table_name = table_name.strip()
            key = key.strip()
            if len(table_name) == 0 or len(key) == 0:
                continue
            table_to_keys.setdefault(table_name, [])
            if key not in table_to_keys[table_name]:
                table_to_keys[table_name].append(key)
            if table_name not in table_order:
                table_order.append(table_name)

        if len(table_order) != 2:
            raise ValueError(f"E: online Join cost estimation expects exactly 2 join tables, got {table_order}.")

        left_table, right_table = table_order
        left_keys = table_to_keys.get(left_table, [])
        right_keys = table_to_keys.get(right_table, [])
        if len(left_keys) == 0 or len(left_keys) != len(right_keys):
            raise ValueError(f"E: invalid join keys for online cost estimation: {join_columns}.")
        left_alias = str(getattr(op, "left_alias", "") or "").strip()
        right_alias = str(getattr(op, "right_alias", "") or "").strip()
        left_prefix_name = left_alias if len(left_alias) > 0 else left_table
        right_prefix_name = right_alias if len(right_alias) > 0 else right_table

        current_df = getattr(data, "tbl", None)
        current_cols = list(getattr(current_df, "columns", [])) if current_df is not None else []
        has_left = any(str(c).startswith(f"{left_prefix_name}.") for c in current_cols)
        has_right = any(str(c).startswith(f"{right_prefix_name}.") for c in current_cols)

        if has_left:
            left_df = current_df
            right_df = catalog._load_prefixed_full_table(data, right_table, alias=right_alias)
            left_prefer_metadata = True
            right_prefer_metadata = False
        elif has_right:
            left_df = catalog._load_prefixed_full_table(data, left_table, alias=left_alias)
            right_df = current_df
            left_prefer_metadata = False
            right_prefer_metadata = True
        else:
            left_df = catalog._load_prefixed_full_table(data, left_table, alias=left_alias)
            right_df = catalog._load_prefixed_full_table(data, right_table, alias=right_alias)
            left_prefer_metadata = False
            right_prefer_metadata = False

        if left_df is None or right_df is None or len(left_df.columns) == 0 or len(right_df.columns) == 0:
            raise ValueError(f"E: failed to load join tables for online cost estimation: {table_order}.")

        left_on = [self._resolve_join_key_for_df(left_df, left_prefix_name, k) for k in left_keys]
        right_on = [self._resolve_join_key_for_df(right_df, right_prefix_name, k) for k in right_keys]
        left_counts = self._side_count_frame(data, left_df, left_on, prefer_metadata=left_prefer_metadata)
        right_counts = self._side_count_frame(data, right_df, right_on, prefer_metadata=right_prefer_metadata)
        estimated_rows, common_keys = self._estimate_inner_join_rows(left_counts, right_counts, left_on, right_on)
        if estimated_rows <= 0.0 and (left_prefer_metadata or right_prefer_metadata):
            # Metadata can be incomplete after a chain of sampled estimation
            # joins. Re-check the current estimation rows directly before
            # declaring the logical join empty.
            sample_left_counts = self._named_count_frame(left_df, left_on)
            sample_right_counts = self._named_count_frame(right_df, right_on)
            sample_rows, sample_common_keys = self._estimate_inner_join_rows(
                sample_left_counts,
                sample_right_counts,
                left_on,
                right_on,
            )
            if sample_rows > 0.0:
                estimated_rows, common_keys = sample_rows, sample_common_keys
        if estimated_rows <= 0.0:
            # Last-resort key-distribution fallback: use the original source
            # tables only for row-count estimation. This keeps online cost
            # estimation from aborting when the sampled intermediate table has
            # lost join-key coverage, without materializing the full join.
            base_left_df = self._load_prefixed_db_table_for_estimation(data, left_table, alias=left_alias)
            base_right_df = self._load_prefixed_db_table_for_estimation(data, right_table, alias=right_alias)
            if base_left_df is not None and base_right_df is not None:
                base_left_on = [self._resolve_join_key_for_df(base_left_df, left_prefix_name, k) for k in left_keys]
                base_right_on = [self._resolve_join_key_for_df(base_right_df, right_prefix_name, k) for k in right_keys]
                base_left_counts = self._named_count_frame(base_left_df, base_left_on)
                base_right_counts = self._named_count_frame(base_right_df, base_right_on)
                base_rows, base_common_keys = self._estimate_inner_join_rows(
                    base_left_counts,
                    base_right_counts,
                    base_left_on,
                    base_right_on,
                )
                if base_rows > 0.0:
                    estimated_rows, common_keys = base_rows, base_common_keys
        if estimated_rows <= 0.0:
            raise ValueError(f"E: Join produced empty estimation table for online cost estimation: {join_columns}.")

        sample_side_rows = 128
        sample_output_rows = 512
        left_sample = self._sample_rows_for_join_keys(left_df, left_on, common_keys, row_limit=sample_side_rows)
        right_sample = self._sample_rows_for_join_keys(right_df, right_on, common_keys, row_limit=sample_side_rows)
        joined = _merge_with_canonical_join_keys(left_sample, right_sample, left_on, right_on, how="inner")
        if len(joined) > sample_output_rows:
            joined = joined.head(sample_output_rows).copy()
        if len(joined) == 0:
            left_one = left_df.head(1).reset_index(drop=True)
            right_one = right_df.head(1).reset_index(drop=True)
            joined = pd.concat([left_one, right_one], axis=1)

        column_token_totals = self._weighted_join_column_token_totals(
            left_df=left_df,
            right_df=right_df,
            left_on=left_on,
            right_on=right_on,
            common_keys=common_keys,
        )
        missing_cols = [str(c) for c in joined.columns if str(c) not in column_token_totals]
        if len(missing_cols) > 0:
            sample_rows = max(1.0, float(len(joined)))
            scale = float(estimated_rows) / sample_rows
            for col in missing_cols:
                column_token_totals[col] = self._json_value_token_sum(joined[col].tolist()) * scale

        out = copy.deepcopy(data)
        out.tbl = joined
        out._online_estimated_row_count = float(estimated_rows)
        out._online_column_token_totals = column_token_totals
        joined_cols = [str(c) for c in joined.columns]
        future = set(str(c) for c in (future_cols or set()))
        needed_cols = [c for c in joined_cols if (len(future) == 0 or c in future)]
        needed_cols = list(dict.fromkeys(needed_cols + [str(c) for c in left_on] + [str(c) for c in right_on]))
        group_counts: Dict[Tuple[str, ...], pd.DataFrame] = {}
        for col in needed_cols:
            if col not in joined_cols:
                continue
            frame = self._joined_count_frame_for_group(
                data=data,
                left_df=left_df,
                right_df=right_df,
                left_on=left_on,
                right_on=right_on,
                group_cols=[col],
                left_prefer_metadata=left_prefer_metadata,
                right_prefer_metadata=right_prefer_metadata,
            )
            if len(frame) > 0:
                group_counts[self._group_key([col])] = frame

        # Store pair counts only for columns the remaining plan can use.  The
        # next join may need count(current_join_key, future_column) to advance
        # another exact key-frequency estimate without materializing the join.
        for key_col in needed_cols:
            if key_col not in joined_cols:
                continue
            for value_col in needed_cols:
                if value_col not in joined_cols or value_col == key_col:
                    continue
                frame = self._joined_count_frame_for_group(
                    data=data,
                    left_df=left_df,
                    right_df=right_df,
                    left_on=left_on,
                    right_on=right_on,
                    group_cols=[key_col, value_col],
                    left_prefer_metadata=left_prefer_metadata,
                    right_prefer_metadata=right_prefer_metadata,
                )
                if len(frame) > 0:
                    group_counts[self._group_key([key_col, value_col])] = frame
        out._online_group_counts = group_counts
        return out

    def _future_referenced_columns(self, chains, start_idx: int) -> Set[str]:
        cols: Set[str] = set()
        for op in list(chains or [])[int(start_idx):]:
            for c in (getattr(op, "cols", []) or []):
                if isinstance(c, str) and len(c.strip()) > 0:
                    cols.add(c.strip())
            for c in (getattr(op, "join_columns", []) or []):
                if isinstance(c, str) and len(c.strip()) > 0:
                    cols.add(c.strip())
            new_col = getattr(op, "new_column", None)
            if isinstance(new_col, str) and len(new_col.strip()) > 0:
                cols.add(new_col.strip())
        return cols

    def _build_plan_candidates(self, chains, data=None, mdp=None) -> Optional[Dict[int, List[Dict[str, Any]]]]:
        by_idx: Dict[int, List[Dict[str, Any]]] = {}
        est_data = copy.deepcopy(data) if data is not None else None
        if est_data is not None and mdp is not None and hasattr(mdp, "_align_tbl_for_first_operator"):
            est_data = mdp._align_tbl_for_first_operator(est_data, chains)
        for idx, op in enumerate(chains):
            op_type = str(getattr(op, "type", ""))
            if op_type not in QUALITY_OP_TYPES:
                est_data = self._advance_estimation_data(
                    est_data,
                    op,
                    mdp=mdp,
                    future_cols=self._future_referenced_columns(chains, idx + 1),
                )
                continue
            raw = self._candidates_for_op(op_type)
            if len(raw) == 0:
                return None
            cands: List[Dict[str, Any]] = []
            for cand in raw:
                q_off = float(cand.get("Q_off", self.min_q))
                q_eff = self._effective_q(
                    op_type=op_type,
                    impl_id=str(cand.get("impl_id", "")),
                    model=str(cand.get("model", "")),
                    q_off=q_off,
                )
                cands.append(
                    {
                        "op_type": op_type,
                        "impl_id": str(cand.get("impl_id", "")),
                        "model": str(cand.get("model", "")),
                        "Q_off": q_off,
                        "Q_eff": q_eff,
                        "cost": float(self._candidate_cost(cand, est_data, op, mdp=mdp)),
                    }
                )
            by_idx[idx] = cands
            est_data = self._advance_estimation_data(
                est_data,
                op,
                mdp=mdp,
                future_cols=self._future_referenced_columns(chains, idx + 1),
            )
        return by_idx

    def _prune_rule2_dominated_impls(
        self,
        by_idx: Dict[int, List[Dict[str, Any]]],
    ) -> Tuple[Dict[int, List[Dict[str, Any]]], Dict[str, Any]]:
        pruned: Dict[int, List[Dict[str, Any]]] = {}
        removed_total = 0
        removed_by_idx: Dict[str, int] = {}
        eps = 1e-12
        for idx, cands in by_idx.items():
            keep: List[Dict[str, Any]] = []
            for i, ci in enumerate(cands):
                dominated = False
                for j, cj in enumerate(cands):
                    if i == j:
                        continue
                    cheaper_or_equal = float(cj["cost"]) <= float(ci["cost"]) + eps
                    better_or_equal = float(cj["Q_eff"]) >= float(ci["Q_eff"]) - eps
                    strictly_better = (
                        float(cj["cost"]) < float(ci["cost"]) - eps
                        or float(cj["Q_eff"]) > float(ci["Q_eff"]) + eps
                    )
                    if cheaper_or_equal and better_or_equal and strictly_better:
                        dominated = True
                        break
                if not dominated:
                    keep.append(ci)
            removed = max(0, len(cands) - len(keep))
            removed_total += removed
            removed_by_idx[str(idx)] = removed
            pruned[idx] = keep
        return pruned, {
            "rule2_removed_candidates": int(removed_total),
            "rule2_removed_by_op_index": removed_by_idx,
        }

    def _plan_min_cost(self, by_idx: Dict[int, List[Dict[str, Any]]]) -> float:
        total = 0.0
        for cands in by_idx.values():
            if len(cands) == 0:
                return float("inf")
            total += min(float(c["cost"]) for c in cands)
        return total

    def _baseline_for_plan(self, by_idx: Dict[int, List[Dict[str, Any]]]) -> Dict[int, Dict[str, Any]]:
        assignment: Dict[int, Dict[str, Any]] = {}
        for idx, cands in by_idx.items():
            best = sorted(
                cands,
                key=lambda x: (float(x["cost"]), -float(x["Q_eff"])),
            )[0]
            assignment[idx] = {
                "impl_id": str(best["impl_id"]),
                "model": str(best["model"]),
                "Q_off": float(best["Q_off"]),
                "Q_eff": float(best["Q_eff"]),
                "cost": float(best["cost"]),
            }
        return assignment

    def _score_assignment(self, chains, assignment: Dict[int, Dict[str, Any]]) -> Tuple[float, float]:
        total_cost = 0.0
        sum_log_q = 0.0
        for idx, op in enumerate(chains):
            op_type = str(op.type)
            if op_type in QUALITY_OP_TYPES:
                conf = assignment.get(idx)
                if conf is None:
                    # Missing assignment for an operator that requires implementation.
                    return float("inf"), float("-inf")
                total_cost += float(conf["cost"])
                q_eff = float(conf.get("Q_eff", conf.get("Q_off", conf.get("Q", self.min_q))))
                sum_log_q += math.log(max(self.min_q, q_eff))
        return total_cost, sum_log_q

    def _prune_rule3_locally_dominated_upgrades(
        self,
        upgrades: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], int]:
        keep: List[Dict[str, Any]] = []
        eps = 1e-12
        for i, ui in enumerate(upgrades):
            dominated = False
            for j, uj in enumerate(upgrades):
                if i == j:
                    continue
                cheaper_or_equal = float(uj["dcost"]) <= float(ui["dcost"]) + eps
                better_or_equal = float(uj["dq"]) >= float(ui["dq"]) - eps
                strictly_better = (
                    float(uj["dcost"]) < float(ui["dcost"]) - eps
                    or float(uj["dq"]) > float(ui["dq"]) + eps
                )
                if cheaper_or_equal and better_or_equal and strictly_better:
                    dominated = True
                    break
            if not dominated:
                keep.append(ui)
        return keep, max(0, len(upgrades) - len(keep))

    def _upper_bound_log_quality(
        self,
        assignment: Dict[int, Dict[str, Any]],
        by_idx: Dict[int, List[Dict[str, Any]]],
        fixed_ops: Set[int],
    ) -> float:
        ub = 0.0
        for idx, cands in by_idx.items():
            if idx in fixed_ops:
                conf = assignment.get(idx)
                q_eff = float(conf.get("Q_eff", self.min_q)) if isinstance(conf, dict) else self.min_q
                ub += math.log(max(self.min_q, q_eff))
            else:
                best_q = max(float(c["Q_eff"]) for c in cands) if len(cands) > 0 else self.min_q
                ub += math.log(max(self.min_q, best_q))
        return ub

    def _greedy_upgrade(
        self,
        chains,
        assignment: Dict[int, Dict[str, Any]],
        by_idx: Dict[int, List[Dict[str, Any]]],
        budget: float,
        incumbent_sum_log_q: float = float("-inf"),
        data=None,
        mdp=None,
    ) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
        stats = {
            "upgrade_steps": 0,
            "evaluated_upgrades": 0,
            "rule3_pruned_upgrades": 0,
            "rule4_terminated": False,
            "rule4_upper_bound": None,
            "rule4_incumbent_sum_log_q": float(incumbent_sum_log_q),
        }
        if budget < 0:
            return assignment, stats

        total_cost, _ = self._score_assignment(chains, assignment)
        fixed_ops: Set[int] = set()
        eps = 1e-12
        while True:
            ub = self._upper_bound_log_quality(assignment, by_idx, fixed_ops)
            stats["rule4_upper_bound"] = float(ub)
            if float(ub) <= float(incumbent_sum_log_q) + eps:
                stats["rule4_terminated"] = True
                break

            upgrade_pool: List[Dict[str, Any]] = []
            for idx, cands in by_idx.items():
                if idx in fixed_ops:
                    continue
                if idx >= len(chains):
                    continue
                cur_conf = assignment.get(idx)
                if not isinstance(cur_conf, dict):
                    continue
                cur_log_q = math.log(max(self.min_q, float(cur_conf.get("Q_eff", self.min_q))))
                per_op_upgrades: List[Dict[str, Any]] = []
                for cand in cands:
                    if (
                        str(cand["impl_id"]) == str(cur_conf.get("impl_id", ""))
                        and str(cand["model"]) == str(cur_conf.get("model", ""))
                    ):
                        continue
                    dcost = float(cand["cost"]) - float(cur_conf.get("cost", 0.0))
                    if dcost <= 0:
                        continue
                    if total_cost + dcost > budget:
                        continue
                    dq = math.log(max(self.min_q, float(cand.get("Q_eff", self.min_q)))) - cur_log_q
                    if dq <= 0:
                        continue
                    per_op_upgrades.append(
                        {
                            "idx": idx,
                            "cand": cand,
                            "dcost": float(dcost),
                            "dq": float(dq),
                            "ratio": float(dq / dcost),
                        }
                    )
                stats["evaluated_upgrades"] += len(per_op_upgrades)
                if len(per_op_upgrades) == 0:
                    continue
                kept, pruned_num = self._prune_rule3_locally_dominated_upgrades(per_op_upgrades)
                stats["rule3_pruned_upgrades"] += int(pruned_num)
                upgrade_pool.extend(kept)

            if len(upgrade_pool) == 0:
                break

            best_upgrade = sorted(
                upgrade_pool,
                key=lambda x: (float(x["ratio"]), float(x["dq"]), -float(x["dcost"])),
                reverse=True,
            )[0]
            idx = int(best_upgrade["idx"])
            cand = best_upgrade["cand"]
            dcost = float(best_upgrade["dcost"])
            assignment[idx] = {
                "impl_id": str(cand["impl_id"]),
                "model": str(cand["model"]),
                "Q_off": float(cand["Q_off"]),
                "Q_eff": float(cand["Q_eff"]),
                "cost": float(cand["cost"]),
            }
            total_cost += dcost
            fixed_ops.add(idx)
            stats["upgrade_steps"] += 1

        return assignment, stats

    def select_for_plan(
        self,
        chains,
        budget: float,
        data=None,
        mdp=None,
        incumbent_sum_log_q: float = float("-inf"),
    ) -> Optional[Dict[str, Any]]:
        by_idx = self._build_plan_candidates(chains, data=data, mdp=mdp)
        if by_idx is None:
            return None

        by_idx, rule2_stats = self._prune_rule2_dominated_impls(by_idx)
        if any(len(cands) == 0 for cands in by_idx.values()):
            return None

        c_min = self._plan_min_cost(by_idx)
        if c_min > float(budget):
            return {
                "assignment": {},
                "total_cost": float(c_min),
                "sum_log_quality": float("-inf"),
                "plan_quality_product": 0.0,
                "feasible": False,
                "search_stats": {
                    **rule2_stats,
                    "rule1_min_cost": float(c_min),
                    "rule1_pruned": True,
                    "n_quality_ops": int(len(by_idx)),
                    "upgrade_steps": 0,
                    "evaluated_upgrades": 0,
                    "rule3_pruned_upgrades": 0,
                    "rule4_terminated": False,
                    "rule4_upper_bound": None,
                    "rule4_incumbent_sum_log_q": float(incumbent_sum_log_q),
                },
            }

        assignment = self._baseline_for_plan(by_idx)
        assignment, greedy_stats = self._greedy_upgrade(
            chains=chains,
            assignment=assignment,
            by_idx=by_idx,
            budget=float(budget),
            incumbent_sum_log_q=float(incumbent_sum_log_q),
            data=data,
            mdp=mdp,
        )
        total_cost, sum_log_q = self._score_assignment(chains, assignment)
        feasible = total_cost <= float(budget)
        return {
            "assignment": assignment,
            "total_cost": total_cost,
            "sum_log_quality": sum_log_q,
            "plan_quality_product": math.exp(sum_log_q) if sum_log_q > -700 else 0.0,
            "feasible": feasible,
            "search_stats": {
                **rule2_stats,
                **greedy_stats,
                "rule1_min_cost": float(c_min),
                "rule1_pruned": False,
                "n_quality_ops": int(len(by_idx)),
            },
        }

    def select_from_candidate_plans(self, candidate_plans: List[Dict[str, Any]], budget: float, data=None, mdp=None) -> Optional[Dict[str, Any]]:
        best = None
        filter_only_fallback = None
        for p in candidate_plans:
            chains = p.get("logical_ops", [])
            has_quality_ops = any(str(getattr(op, "type", "")) in QUALITY_OP_TYPES for op in chains)
            incumbent_sum_log_q = float("-inf")
            if best is not None:
                incumbent_sum_log_q = float(best["selection"].get("sum_log_quality", float("-inf")))
            sel = self.select_for_plan(
                chains=chains,
                budget=float(budget),
                data=data,
                mdp=mdp,
                incumbent_sum_log_q=incumbent_sum_log_q,
            )
            if sel is None:
                continue
            item = {
                "plan": p,
                "selection": sel,
            }

            # Keep filter-only plan as the last-resort fallback only.
            if not has_quality_ops:
                if (
                    filter_only_fallback is None
                    or sel["total_cost"] < filter_only_fallback["selection"]["total_cost"]
                ):
                    filter_only_fallback = item
                continue

            if not sel["feasible"]:
                continue
            if best is None:
                best = item
                continue
            b = best["selection"]
            if sel["sum_log_quality"] > b["sum_log_quality"] + 1e-12:
                best = item
            elif abs(sel["sum_log_quality"] - b["sum_log_quality"]) <= 1e-12 and sel["total_cost"] < b["total_cost"]:
                best = item

        if best is not None:
            return best
        return filter_only_fallback
