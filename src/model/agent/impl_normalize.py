from collections import Counter
from datetime import datetime
from typing import Tuple

from .direct_LLM_executor import DirectLLMExecutor
from .op2coder import Op2Coder
from .programmer import Normalizer
from .simple_agent import *


class DirectNormalizePhysicalOp:
    def __init__(self, impl_id: str, payload: Dict[str, Any], target_cols: List[str]):
        self.impl_id = impl_id
        self.type = "Normalize"
        self.args = {
            "impl_id": impl_id,
            "column": payload.get("column_name"),
            "target_cols": target_cols,
            "values_len": len(payload.get("values", [])),
        }

    def op_string(self):
        return f"direct_llm_normalize({self.args})"


class NormalizeImplementationCatalog:
    def __init__(
        self,
        llm_name=LLM_NAME,
        logger_root="tmp/table_llm_log",
        logger_file=f"mula_tabpro_v{TABLELLM_VERSION}.log",
    ):
        self.direct_executor = DirectLLMExecutor(
            llm_name=llm_name, logger_root=logger_root, logger_file=logger_file
        )
        self.normalizer = Normalizer(
            llm_name=llm_name, logger_root=logger_root, logger_file=logger_file
        )
        self.op2coder = Op2Coder(
            llm_name=llm_name, logger_root=logger_root, logger_file=logger_file
        )
        self.logger = Logger(
            name="NormalizeImplementationCatalog", root=logger_root, log_file=logger_file
        )

    def run(
        self,
        data: TQAData,
        logical_op: NormalizeOp,
        impl_id: str = NORMALIZE_IMPL,
        model_name: str = None,
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        impl_id = str(impl_id).strip().lower()
        result = None
        if impl_id == "direct_reasoning":
            result = self._run_direct_reasoning(data, logical_op, model_name=model_name)
        elif impl_id == "direct_critic_refine":
            result = self._run_direct_critic_refine(data, logical_op, model_name=model_name)
        elif impl_id == "direct_codegen":
            result = self._run_direct_codegen(data, logical_op, model_name=model_name)
        elif impl_id == "codegen_self_correction":
            result = self._run_codegen_self_correction(data, logical_op, model_name=model_name)
        elif impl_id == "param_generation":
            result = self._run_param_generation(data, logical_op, model_name=model_name)
        elif impl_id == "param_generation_self_correction":
            result = self._run_param_generation_self_correction(data, logical_op, model_name=model_name)
        else:
            raise ValueError(f"E: Unsupported normalize implementation: {impl_id}")

        new_data, physical_op, trace = result
        ok, reason = self._normalize_quality_ok(data, new_data, logical_op)
        if not ok:
            raise ValueError(reason)
        return new_data, physical_op, trace

    def _usage_snapshot(self, agent: Agent) -> Dict[str, int]:
        if hasattr(agent, "gpt") and hasattr(agent.gpt, "usage"):
            return copy.deepcopy(agent.gpt.usage)
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_calls": 0}

    def _usage_delta(self, before: Dict[str, int], after: Dict[str, int]) -> Dict[str, int]:
        return {
            "prompt_tokens": max(0, after.get("prompt_tokens", 0) - before.get("prompt_tokens", 0)),
            "completion_tokens": max(0, after.get("completion_tokens", 0) - before.get("completion_tokens", 0)),
            "total_tokens": max(0, after.get("total_tokens", 0) - before.get("total_tokens", 0)),
            "num_calls": max(0, after.get("num_calls", 0) - before.get("num_calls", 0)),
        }

    def _row_ids(self, data: TQAData) -> List[Any]:
        if "row_id" in data.tbl.columns:
            return data.tbl["row_id"].tolist()
        return list(range(len(data.tbl)))

    def _canonical_value(self, v: Any) -> str:
        if v is None:
            return "[n.a.]"
        s = str(v).strip()
        if len(s) == 0:
            return "[n.a.]"
        sl = s.lower()
        if sl in {"[n.a.]", "n/a", "na", "none", "null", "nan"}:
            return "[n.a.]"
        try:
            f = float(s.replace(",", ""))
            return f"num:{f:.6f}"
        except Exception:
            pass
        try:
            d = datetime.fromisoformat(s.replace("Z", "+00:00"))
            return f"dt:{d.strftime('%Y-%m-%d %H:%M:%S')}"
        except Exception:
            pass
        return f"str:{s}"

    def _is_informative_values(self, values: List[Any]) -> bool:
        if not isinstance(values, list) or len(values) == 0:
            return False
        non_na = 0
        for v in values:
            if self._canonical_value(v) != "[n.a.]":
                non_na += 1
        return non_na > 0

    def _majority_vote_values(self, all_values: List[List[Any]]) -> List[Any]:
        if len(all_values) == 0:
            return []
        row_n = len(all_values[0])
        voted: List[Any] = []
        for i in range(row_n):
            candidates = [vals[i] for vals in all_values if len(vals) == row_n]
            if len(candidates) == 0:
                voted.append("[n.a.]")
                continue
            canon = [self._canonical_value(v) for v in candidates]
            counter = Counter(canon)
            top = counter.most_common(1)[0][0]
            if top.startswith("num:"):
                try:
                    fv = float(top.split(":", 1)[1])
                    voted.append(fv)
                    continue
                except Exception:
                    pass
            if top.startswith("dt:"):
                voted.append(top.split(":", 1)[1])
                continue
            if top.startswith("str:"):
                voted.append(top.split(":", 1)[1])
                continue
            voted.append("[n.a.]")
        return voted

    def _build_row_values(self, row_ids: List[Any], values: List[Any]) -> List[Dict[str, Any]]:
        return [{"row_id": rid, "value": val} for rid, val in zip(row_ids, values)]

    def _normalize_quality_ok(self, before_data: TQAData, after_data: TQAData, logical_op: NormalizeOp) -> Tuple[bool, str]:
        target_cols = [c for c in logical_op.cols if c in before_data.tbl.columns and c in after_data.tbl.columns]
        if len(target_cols) == 0:
            return False, "E: Normalize has no valid target column."
        for col in target_cols:
            after_vals = [self._canonical_value(v) for v in after_data.tbl[col].tolist()]
            informative = sum(1 for v in after_vals if v != "[n.a.]")
            if informative == 0:
                return False, f"E: Normalize output for `{col}` is uninformative (all [n.a.])."
        return True, ""

    def _count_dirty_normalize_values(self, vals: List[Any]) -> int:
        bad = 0
        for v in vals:
            if v is None:
                continue
            s = str(v).strip().lower()
            if len(s) == 0 or s in {"[n.a.]", "n/a", "na", "none", "null", "nan"}:
                continue
            # Mixed-token corruption examples: "10/13[n.a.]", "12[n.a.]", "[n.a.]foo".
            if "[n.a.]" in s:
                bad += 1
                continue
            # Typical numeric-like strings should not contain trailing bracketed tags.
            if re.search(r"\d+\s*/\s*\d+\s*\[[^\]]+\]", s):
                bad += 1
                continue
        return bad

    def _score_normalize_candidate(self, before_data: TQAData, after_data: TQAData, logical_op: NormalizeOp) -> float:
        ok, _ = self._normalize_quality_ok(before_data, after_data, logical_op)
        if not ok:
            return -1.0
        target_cols = [c for c in logical_op.cols if c in before_data.tbl.columns and c in after_data.tbl.columns]
        inf_ratios = []
        changed_ratios = []
        for col in target_cols:
            before_vals = [self._canonical_value(v) for v in before_data.tbl[col].tolist()]
            after_vals = [self._canonical_value(v) for v in after_data.tbl[col].tolist()]
            n = max(1, len(after_vals))
            inf = sum(1 for v in after_vals if v != "[n.a.]") / n
            chg = sum(1 for b, a in zip(before_vals, after_vals) if b != a) / n
            inf_ratios.append(inf)
            changed_ratios.append(chg)
        informative_ratio = sum(inf_ratios) / max(1, len(inf_ratios))
        changed_ratio = sum(changed_ratios) / max(1, len(changed_ratios))
        return informative_ratio + 0.3 * changed_ratio

    def _run_direct_reasoning(
        self, data: TQAData, logical_op: NormalizeOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.direct_executor)
        old_temp = self.direct_executor.gpt.temp
        old_model = self.direct_executor.gpt.model
        model_name = model_name if isinstance(model_name, str) and len(model_name.strip()) > 0 else NORMALIZE_DIRECT_REASONING_MODEL
        if model_name not in LLM_DIRECT_MODEL_CANDIDATES:
            raise ValueError(f"E: NORMALIZE_DIRECT_REASONING_MODEL {model_name} not in LLM_DIRECT_MODEL_CANDIDATES")
        try:
            self.direct_executor.gpt.temp = 0
            self.direct_executor.gpt.model = model_name
            prompt = self.direct_executor._generate_prompt(
                data, logical_op.type, logical_op.cols, logical_op.req
            )
            out = self.direct_executor.gpt.query(prompt)
            payload = self.direct_executor._parse_output_to_json(out)
            payload = self.direct_executor._validate_payload(payload, data, logical_op)
            new_data = self.direct_executor._apply_payload(data, logical_op, payload)
        finally:
            self.direct_executor.gpt.temp = old_temp
            self.direct_executor.gpt.model = old_model
        after = self._usage_snapshot(self.direct_executor)

        physical_op = DirectNormalizePhysicalOp(
            impl_id="direct_reasoning", payload=payload, target_cols=logical_op.cols
        )
        token_delta = self._usage_delta(before, after)
        trace = {
            "impl_id": "direct_reasoning",
            "model": model_name,
            "llm_calls": token_delta["num_calls"],
            "token_cost": token_delta,
            "valid_samples": 1,
        }
        return new_data, physical_op, trace

    def _run_direct_critic_refine(
        self, data: TQAData, logical_op: NormalizeOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.direct_executor)
        old_temp = self.direct_executor.gpt.temp
        old_model = self.direct_executor.gpt.model
        model_name = (
            model_name
            if isinstance(model_name, str) and len(model_name.strip()) > 0
            else NORMALIZE_DIRECT_REASONING_MODEL
        )
        if model_name not in LLM_DIRECT_MODEL_CANDIDATES:
            raise ValueError(
                f"E: direct_critic_refine model {model_name} not in LLM_DIRECT_MODEL_CANDIDATES"
            )

        max_calls = DIRECT_CRITIC_REFINE_MAX_CALLS
        attempts = 0
        last_err = ""
        prev_payload = None
        prev_output = ""
        new_data = None
        payload = None

        try:
            self.direct_executor.gpt.model = model_name
            self.direct_executor.gpt.temp = 0
            while attempts < max_calls:
                attempts += 1
                base_prompt = self.direct_executor._generate_prompt(
                    data, logical_op.type, logical_op.cols, logical_op.req
                )
                if attempts == 1:
                    prompt = base_prompt
                else:
                    prompt = (
                        base_prompt
                        + "\nRefine your previous answer.\n"
                        + "Keep the same JSON schema and fix all validation issues.\n"
                        + f"Last Error: {last_err}\n"
                        + (
                            f"Previous Payload: {json.dumps(prev_payload, ensure_ascii=False)}\n"
                            if isinstance(prev_payload, dict)
                            else f"Previous Output: {prev_output}\n"
                        )
                    )
                out = self.direct_executor._query_structured_with_fallback(
                    prompt, logical_op.type, logical_op.cols
                )
                prev_output = out
                try:
                    candidate_payload = self.direct_executor._parse_output_to_json(out)
                    candidate_payload = self.direct_executor._validate_payload(
                        candidate_payload, data, logical_op
                    )
                    candidate_new_data = self.direct_executor._apply_payload(
                        data, logical_op, candidate_payload
                    )
                    ok, reason = self._normalize_quality_ok(
                        data, candidate_new_data, logical_op
                    )
                    if ok:
                        payload = candidate_payload
                        new_data = candidate_new_data
                        break
                    last_err = reason
                    prev_payload = candidate_payload
                except Exception as e:
                    last_err = str(e)
                    try:
                        parsed = self.direct_executor._parse_output_to_json(out)
                        if isinstance(parsed, dict):
                            prev_payload = parsed
                    except Exception:
                        pass
                    continue
        finally:
            self.direct_executor.gpt.temp = old_temp
            self.direct_executor.gpt.model = old_model
        after = self._usage_snapshot(self.direct_executor)

        if new_data is None or payload is None:
            raise ValueError(last_err or "E: direct_critic_refine failed.")

        physical_op = DirectNormalizePhysicalOp(
            impl_id="direct_critic_refine", payload=payload, target_cols=logical_op.cols
        )
        token_delta = self._usage_delta(before, after)
        trace = {
            "impl_id": "direct_critic_refine",
            "model": model_name,
            "llm_calls": token_delta["num_calls"],
            "token_cost": token_delta,
            "valid_samples": 1,
            "attempts": attempts,
            "refine_rounds": max(0, attempts - 1),
        }
        return new_data, physical_op, trace

    def _run_direct_codegen(
        self, data: TQAData, logical_op: NormalizeOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.op2coder)
        old_model = self.op2coder.gpt.model
        model_name = model_name if isinstance(model_name, str) and len(model_name.strip()) > 0 else NORMALIZE_DIRECT_CODEGEN_MODEL
        if model_name not in CODEGEN_MODEL_CANDIDATES:
            raise ValueError(f"E: NORMALIZE_DIRECT_CODEGEN_MODEL {model_name} not in CODEGEN_MODEL_CANDIDATES")
        try:
            self.op2coder.gpt.model = model_name
            prompt = self.op2coder._ans_gen_prompt(data, logical_op.cols, logical_op.req)
            out = self.op2coder.gpt.query(prompt)
            op = LLMCodePhysicalOp(
                llm_model=self.op2coder.gpt.model,
                log_root=self.op2coder.logger.root,
                log_file=self.op2coder.logger.log_file,
            )
            new_data = copy.deepcopy(data)
            op.complete_args(new_data, out, allowed_source_cols=logical_op.cols)
            op.execute(new_data)
        finally:
            self.op2coder.gpt.model = old_model
        after = self._usage_snapshot(self.op2coder)

        token_delta = self._usage_delta(before, after)
        trace = {
            "impl_id": "direct_codegen",
            "model": model_name,
            "llm_calls": token_delta["num_calls"],
            "token_cost": token_delta,
            "valid_samples": 1,
        }
        return new_data, op, trace

    def _run_codegen_self_correction(
        self, data: TQAData, logical_op: NormalizeOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.op2coder)
        old_model = self.op2coder.gpt.model
        old_temp = self.op2coder.gpt.temp
        model_name = model_name if isinstance(model_name, str) and len(model_name.strip()) > 0 else NORMALIZE_CODEGEN_SELF_CORRECTION_MODEL
        if model_name not in CODEGEN_MODEL_CANDIDATES:
            raise ValueError(f"E: NORMALIZE_CODEGEN_SELF_CORRECTION_MODEL {model_name} not in CODEGEN_MODEL_CANDIDATES")
        max_attempts = CODEGEN_SELF_CORRECTION_MAX_ATTEMPTS
        min_attempts = 2
        attempts = 0
        last_err = None
        new_data, op = None, None
        try:
            self.op2coder.gpt.model = model_name
            self.op2coder.gpt.temp = NORMALIZE_CODEGEN_SC_TEMPERATURE
            self.op2coder.last_log = None
            while attempts < max_attempts:
                attempts += 1
                work_data = copy.deepcopy(data)
                prompt = self.op2coder._ans_gen_prompt(work_data, logical_op.cols, logical_op.req)
                out = self.op2coder.gpt.query(prompt)
                try:
                    op = LLMCodePhysicalOp(
                        llm_model=self.op2coder.gpt.model,
                        log_root=self.op2coder.logger.root,
                        log_file=self.op2coder.logger.log_file,
                    )
                    op.complete_args(work_data, out, allowed_source_cols=logical_op.cols)
                    op.execute(work_data)
                    ok, reason = self._normalize_quality_ok(data, work_data, logical_op)
                    if not ok:
                        last_err = reason
                        self.op2coder.last_log = reason
                        continue
                    if attempts < min_attempts:
                        last_err = "E: Need one more improved candidate for self-correction."
                        self.op2coder.last_log = last_err
                        continue
                    new_data = work_data
                    break
                except Exception as e:
                    last_err = str(e)
                    self.op2coder.last_log = last_err
                    continue
            if new_data is None or op is None:
                raise ValueError(last_err or "E: codegen_self_correction failed.")
        finally:
            self.op2coder.gpt.model = old_model
            self.op2coder.gpt.temp = old_temp
            self.op2coder.last_log = None
        after = self._usage_snapshot(self.op2coder)
        token_delta = self._usage_delta(before, after)
        trace = {
            "impl_id": "codegen_self_correction",
            "model": model_name,
            "llm_calls": token_delta["num_calls"],
            "token_cost": token_delta,
            "valid_samples": 1,
            "attempts": attempts,
        }
        return new_data, op, trace

    def _run_param_generation(
        self, data: TQAData, logical_op: NormalizeOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.normalizer)
        old_model = self.normalizer.gpt.model
        if isinstance(model_name, str) and len(model_name.strip()) > 0:
            self.normalizer.gpt.model = model_name.strip()
        try:
            prompt = self.normalizer._generate_prompt(data, logical_op.cols, logical_op.req)
            out = self.normalizer.gpt.query(prompt)
            out = parse_any_string(out).strip("`")
            OpClass = AutoOP.deduce_op(out, type=logical_op.type)
            op = OpClass(
                llm_model=self.normalizer.gpt.model,
                log_root=self.normalizer.logger.root,
                log_file=self.normalizer.logger.log_file,
            )
            new_data = copy.deepcopy(data)
            op.complete_args_with_output(new_data, out)
            op.execute(new_data)
        finally:
            self.normalizer.gpt.model = old_model
        after = self._usage_snapshot(self.normalizer)
        used_model = model_name.strip() if isinstance(model_name, str) and len(model_name.strip()) > 0 else old_model
        token_delta = self._usage_delta(before, after)
        trace = {
            "impl_id": "param_generation",
            "model": used_model,
            "llm_calls": token_delta["num_calls"],
            "token_cost": token_delta,
            "valid_samples": 1,
        }
        return new_data, op, trace

    def _run_param_generation_self_correction(
        self, data: TQAData, logical_op: NormalizeOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.normalizer)
        old_model = self.normalizer.gpt.model
        old_temp = self.normalizer.gpt.temp
        if isinstance(model_name, str) and len(model_name.strip()) > 0:
            self.normalizer.gpt.model = model_name.strip()
        try:
            self.normalizer.gpt.temp = NORMALIZE_PARAM_SC_TEMPERATURE
            new_data, op = self.normalizer.implement_normalize(
                copy.deepcopy(data),
                logical_op,
                min_attempts=2,
                enable_quality_check=True,
            )
        finally:
            self.normalizer.gpt.model = old_model
            self.normalizer.gpt.temp = old_temp
        after = self._usage_snapshot(self.normalizer)
        used_model = model_name.strip() if isinstance(model_name, str) and len(model_name.strip()) > 0 else old_model
        token_delta = self._usage_delta(before, after)
        trace = {
            "impl_id": "param_generation_self_correction",
            "model": used_model,
            "llm_calls": token_delta["num_calls"],
            "token_cost": token_delta,
            "valid_samples": 1,
        }
        return new_data, op, trace
