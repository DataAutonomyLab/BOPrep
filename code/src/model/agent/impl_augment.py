from collections import Counter
from datetime import datetime
from typing import Tuple

from .direct_LLM_executor import DirectLLMExecutor
from .op2coder import Op2Coder
from .programmer import Augmenter
from .simple_agent import *


class DirectAugmentPhysicalOp:
    def __init__(self, impl_id: str, payload: Dict[str, Any], source_cols: List[str]):
        self.impl_id = impl_id
        self.type = "Augment"
        self.args = {
            "impl_id": impl_id,
            "new_column": payload.get("new_column_name"),
            "source_cols": source_cols,
            "values_len": len(payload.get("values", [])),
        }

    def op_string(self):
        return f"direct_llm_augment({self.args})"


class AugmentImplementationCatalog:
    def __init__(
        self,
        llm_name=LLM_NAME,
        logger_root="tmp/table_llm_log",
        logger_file=f"mula_tabpro_v{TABLELLM_VERSION}.log",
    ):
        self.direct_executor = DirectLLMExecutor(
            llm_name=llm_name, logger_root=logger_root, logger_file=logger_file
        )
        self.augmenter = Augmenter(
            llm_name=llm_name, logger_root=logger_root, logger_file=logger_file
        )
        self.op2coder = Op2Coder(
            llm_name=llm_name, logger_root=logger_root, logger_file=logger_file
        )
        self.logger = Logger(
            name="AugmentImplementationCatalog", root=logger_root, log_file=logger_file
        )

    def run(
        self,
        data: TQAData,
        logical_op: AugmentOp,
        impl_id: str = AUGMENT_IMPL,
        model_name: str = None,
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        impl_id = str(impl_id).strip().lower()
        if impl_id == "direct_reasoning":
            return self._run_direct_reasoning(data, logical_op, model_name=model_name)
        if impl_id == "direct_critic_refine":
            return self._run_direct_critic_refine(data, logical_op, model_name=model_name)
        if impl_id == "direct_codegen":
            return self._run_direct_codegen(data, logical_op, model_name=model_name)
        if impl_id == "codegen_self_correction":
            return self._run_codegen_self_correction(data, logical_op, model_name=model_name)
        if impl_id == "param_generation":
            return self._run_param_generation(data, logical_op, model_name=model_name)
        if impl_id == "param_generation_self_correction":
            return self._run_param_generation_self_correction(data, logical_op, model_name=model_name)
        raise ValueError(f"E: Unsupported augment implementation: {impl_id}")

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

    def _augment_quality_ok(self, before_data: TQAData, after_data: TQAData) -> Tuple[bool, str]:
        before_cols = set(before_data.tbl.columns.tolist())
        after_cols = after_data.tbl.columns.tolist()
        added_cols = [c for c in after_cols if c not in before_cols]
        if len(added_cols) != 1:
            return False, f"E: Augment should add exactly one new column, got {added_cols}"
        new_col = added_cols[0]
        vals = after_data.tbl[new_col].tolist()
        informative = 0
        for v in vals:
            if self._canonical_value(v) != "[n.a.]":
                informative += 1
        if informative == 0:
            return False, "E: Augment output is uninformative (all values are [n.a.])."
        return True, ""

    def _score_augment_candidate(self, before_data: TQAData, after_data: TQAData) -> float:
        ok, _ = self._augment_quality_ok(before_data, after_data)
        if not ok:
            return -1.0
        before_cols = set(before_data.tbl.columns.tolist())
        new_col = [c for c in after_data.tbl.columns.tolist() if c not in before_cols][0]
        vals = [self._canonical_value(v) for v in after_data.tbl[new_col].tolist()]
        n = max(1, len(vals))
        non_na = [v for v in vals if v != "[n.a.]"]
        informative_ratio = len(non_na) / n
        uniq_non_na = len(set(non_na))
        diversity_ratio = (uniq_non_na / max(1, len(non_na))) if len(non_na) > 0 else 0.0
        constant_penalty = 0.15 if len(non_na) > 1 and uniq_non_na == 1 else 0.0
        return informative_ratio + 0.2 * diversity_ratio - constant_penalty

    def _align_param_generation_new_column_name(
        self, before_data: TQAData, after_data: TQAData, logical_op: AugmentOp, physical_op: Any
    ) -> Dict[str, Any]:
        expected = str(getattr(logical_op, "new_column", "") or "").strip()
        if len(expected) == 0:
            return {}

        before_cols = list(getattr(before_data.tbl, "columns", []))
        after_cols = list(getattr(after_data.tbl, "columns", []))
        if len(after_cols) == 0:
            return {}

        actual = ""
        try:
            actual = str(getattr(physical_op, "args", {}).get("new_column", "") or "").strip()
        except Exception:
            actual = ""

        if len(actual) == 0:
            added_cols = [c for c in after_cols if c not in set(before_cols)]
            if len(added_cols) == 1:
                actual = str(added_cols[0]).strip()

        if len(actual) == 0 or actual == expected:
            return {}
        if actual not in after_data.tbl.columns:
            return {}
        if expected in after_data.tbl.columns and expected != actual:
            # Avoid clobbering existing column if expected already exists.
            return {}

        after_data.tbl = after_data.tbl.rename(columns={actual: expected})
        try:
            if hasattr(physical_op, "args") and isinstance(physical_op.args, dict):
                physical_op.args["new_column"] = expected
        except Exception:
            pass
        try:
            cfs = str(getattr(physical_op, "complete_func_str", "") or "")
            if len(cfs) > 0:
                cfs = cfs.replace(f'new_column="{actual}"', f'new_column="{expected}"')
                cfs = cfs.replace(f"new_column='{actual}'", f"new_column='{expected}'")
                setattr(physical_op, "complete_func_str", cfs)
        except Exception:
            pass

        return {"expected_new_column": expected, "actual_new_column": actual, "aligned": True}

    def _run_direct_reasoning(
        self, data: TQAData, logical_op: AugmentOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.direct_executor)
        old_temp = self.direct_executor.gpt.temp
        old_model = self.direct_executor.gpt.model
        model_name = model_name if isinstance(model_name, str) and len(model_name.strip()) > 0 else AUGMENT_DIRECT_REASONING_MODEL
        if model_name not in LLM_DIRECT_MODEL_CANDIDATES:
            raise ValueError(f"E: AUGMENT_DIRECT_REASONING_MODEL {model_name} not in LLM_DIRECT_MODEL_CANDIDATES")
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

        physical_op = DirectAugmentPhysicalOp(
            impl_id="direct_reasoning", payload=payload, source_cols=logical_op.cols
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
        self, data: TQAData, logical_op: AugmentOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.direct_executor)
        old_temp = self.direct_executor.gpt.temp
        old_model = self.direct_executor.gpt.model
        model_name = (
            model_name
            if isinstance(model_name, str) and len(model_name.strip()) > 0
            else AUGMENT_DIRECT_REASONING_MODEL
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
                    ok, reason = self._augment_quality_ok(data, candidate_new_data)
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

        physical_op = DirectAugmentPhysicalOp(
            impl_id="direct_critic_refine", payload=payload, source_cols=logical_op.cols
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
        self, data: TQAData, logical_op: AugmentOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.op2coder)
        old_model = self.op2coder.gpt.model
        model_name = model_name if isinstance(model_name, str) and len(model_name.strip()) > 0 else AUGMENT_DIRECT_CODEGEN_MODEL
        if model_name not in CODEGEN_MODEL_CANDIDATES:
            raise ValueError(f"E: AUGMENT_DIRECT_CODEGEN_MODEL {model_name} not in CODEGEN_MODEL_CANDIDATES")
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
        self, data: TQAData, logical_op: AugmentOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.op2coder)
        old_model = self.op2coder.gpt.model
        old_temp = self.op2coder.gpt.temp
        model_name = model_name if isinstance(model_name, str) and len(model_name.strip()) > 0 else AUGMENT_CODEGEN_SELF_CORRECTION_MODEL
        if model_name not in CODEGEN_MODEL_CANDIDATES:
            raise ValueError(f"E: AUGMENT_CODEGEN_SELF_CORRECTION_MODEL {model_name} not in CODEGEN_MODEL_CANDIDATES")
        max_attempts = CODEGEN_SELF_CORRECTION_MAX_ATTEMPTS
        min_attempts = 2
        attempts = 0
        last_err = None
        new_data, op = None, None
        try:
            self.op2coder.gpt.model = model_name
            self.op2coder.gpt.temp = AUGMENT_CODEGEN_SC_TEMPERATURE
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
                    ok, reason = self._augment_quality_ok(data, work_data)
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
        self, data: TQAData, logical_op: AugmentOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.augmenter)
        old_model = self.augmenter.gpt.model
        if isinstance(model_name, str) and len(model_name.strip()) > 0:
            self.augmenter.gpt.model = model_name.strip()
        try:
            prompt = self.augmenter._generate_prompt(data, logical_op.cols, logical_op.req)
            out = self.augmenter.gpt.query(prompt)
            out = parse_any_string(out).strip("`")
            OpClass = AutoOP.deduce_op(out, type=logical_op.type)
            op = OpClass(
                llm_model=self.augmenter.gpt.model,
                log_root=self.augmenter.logger.root,
                log_file=self.augmenter.logger.log_file,
            )
            new_data = copy.deepcopy(data)
            op.complete_args_with_output(new_data, out)
            op.execute(new_data)
            align_info = self._align_param_generation_new_column_name(
                before_data=data, after_data=new_data, logical_op=logical_op, physical_op=op
            )
        finally:
            self.augmenter.gpt.model = old_model
        after = self._usage_snapshot(self.augmenter)
        used_model = model_name.strip() if isinstance(model_name, str) and len(model_name.strip()) > 0 else old_model
        token_delta = self._usage_delta(before, after)
        trace = {
            "impl_id": "param_generation",
            "model": used_model,
            "llm_calls": token_delta["num_calls"],
            "token_cost": token_delta,
            "valid_samples": 1,
        }
        if isinstance(align_info, dict) and len(align_info) > 0:
            trace["new_column_align"] = align_info
        return new_data, op, trace

    def _run_param_generation_self_correction(
        self, data: TQAData, logical_op: AugmentOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.augmenter)
        old_model = self.augmenter.gpt.model
        old_temp = self.augmenter.gpt.temp
        if isinstance(model_name, str) and len(model_name.strip()) > 0:
            self.augmenter.gpt.model = model_name.strip()
        try:
            self.augmenter.gpt.temp = AUGMENT_PARAM_SC_TEMPERATURE
            new_data, op = self.augmenter.implement_augment(
                copy.deepcopy(data),
                logical_op,
                min_attempts=2,
                enable_quality_check=True,
            )
            align_info = self._align_param_generation_new_column_name(
                before_data=data, after_data=new_data, logical_op=logical_op, physical_op=op
            )
        finally:
            self.augmenter.gpt.model = old_model
            self.augmenter.gpt.temp = old_temp
        after = self._usage_snapshot(self.augmenter)
        used_model = model_name.strip() if isinstance(model_name, str) and len(model_name.strip()) > 0 else old_model
        token_delta = self._usage_delta(before, after)
        trace = {
            "impl_id": "param_generation_self_correction",
            "model": used_model,
            "llm_calls": token_delta["num_calls"],
            "token_cost": token_delta,
            "valid_samples": 1,
        }
        if isinstance(align_info, dict) and len(align_info) > 0:
            trace["new_column_align"] = align_info
        return new_data, op, trace
