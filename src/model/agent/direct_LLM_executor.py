import ast
import copy
import json
import re
from typing import Any, Dict, List

import pandas as pd

from .simple_agent import *


class DirectLLMExecutor(Agent):
    def __init__(
        self,
        llm_name=LLM_NAME,
        chains: List = [InitOP()],
        PROMPT=None,
        agent_name="direct_llm_executor",
        logger_root="tmp/table_llm_log",
        logger_file=f"mula_tabpro_v{TABLELLM_VERSION}.log",
    ):
        super().__init__(
            llm_name=llm_name,
            chains=chains,
            PROMPT=PROMPT,
            agent_name=agent_name,
            logger_root=logger_root,
            logger_file=logger_file,
        )

    def implement_augment(self, data: TQAData, augmentop: AugmentOp):
        return self.implement_logical_operator(data, augmentop)

    def implement_normalize(self, data: TQAData, normalizeop: NormalizeOp):
        return self.implement_logical_operator(data, normalizeop)

    def implement_logical_operator(self, data: TQAData, logical_op: LogicalOperator):
        self.last_log = None
        self.self_corr_inses = []
        self.icl_inses = []
        self.err_raise_cnt = 0

        cols, require = logical_op.cols, logical_op.req
        for col in cols:
            if col not in data.tbl.columns:
                raise ValueError(f"E: The column {col} does not exist in the table!")

        while True:
            prompt = self._generate_prompt(data, logical_op.type, cols, require)
            out = self._query_structured_with_fallback(prompt, logical_op.type, cols)
            self.logger.log_message(line_limit=cut_log, level="debug", msg="Prompt: " + prompt)
            self.logger.log_message(line_limit=cut_log, level="debug", msg=f"Output: {out}")

            try:
                payload = self._parse_output_to_json(out)
                payload = self._validate_payload(payload, data, logical_op)
                updated_data = self._apply_payload(data, logical_op, payload)
                self.logger.log_message(line_limit=cut_log, level="debug", msg=f"Payload: {payload}")
                data = updated_data
                break
            except Exception as e:
                self._record_error_raise(data.id + "(ID)" + str(e))

        if self.last_log is not None:
            self.last_log = None
            self.logger.log_message(
                msg=f"[DEBUG_CORRECT_FLAG]---- ID: {data.id}, SUCCESSFULLY DEBUG IN {self.err_raise_cnt} times! ----"
            )
        else:
            self.logger.log_message(msg=f"[NO_BUG_FLAG]---- ID: {data.id}, NO BUGS! ----")

        return data, payload

    def _schema_row_values(self) -> Dict[str, Any]:
        return {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["row_id", "value"],
                "properties": {
                    "row_id": {"anyOf": [{"type": "integer"}, {"type": "number"}, {"type": "string"}]},
                    "value": {
                        "anyOf": [
                            {"type": "string"},
                            {"type": "number"},
                            {"type": "integer"},
                            {"type": "boolean"},
                            {"type": "null"},
                        ]
                    },
                },
            },
        }

    def _build_output_schema(self, op_type: str, cols: List[str]) -> Dict[str, Any]:
        if op_type == "Augment":
            return {
                "type": "object",
                "additionalProperties": False,
                "required": ["new_column_name", "row_values"],
                "properties": {
                    "new_column_name": {"type": "string"},
                    "row_values": self._schema_row_values(),
                },
            }
        if op_type == "Normalize":
            normalize_col_schema: Dict[str, Any] = {"type": "string"}
            if isinstance(cols, list) and len(cols) > 0:
                normalize_col_schema["enum"] = [str(c) for c in cols]
            return {
                "type": "object",
                "additionalProperties": False,
                "required": ["column_name", "row_values"],
                "properties": {
                    "column_name": normalize_col_schema,
                    "row_values": self._schema_row_values(),
                },
            }
        raise ValueError(f"E: Unsupported op type for structured schema: {op_type}")

    def _query_structured_with_fallback(self, prompt: str, op_type: str, cols: List[str]) -> str:
        schema_name = f"{str(op_type).lower()}_payload"
        schema = self._build_output_schema(op_type, cols)
        try:
            return self.gpt.query_with_json_schema(prompt, schema_name=schema_name, schema=schema)
        except Exception as e:
            self.logger.log_message(
                line_limit=cut_log,
                level="debug",
                msg=f"Structured call failed, fallback to plain query. Error: {e}",
            )
            return self.gpt.query(prompt)

    def _generate_prompt(self, data: TQAData, op_type: str, cols: List[str], requirement: str) -> str:
        row_len = len(data.tbl)
        row_ids = data.tbl["row_id"].tolist() if "row_id" in data.tbl.columns else list(range(len(data.tbl)))
        rel_cols = {}
        for col in cols:
            rel_cols[col] = data.tbl[col].tolist()

        prompt = ""
        for _ in range(min(row_len, DEFAULT_ROW_CUT), 0, -2):
            if op_type == "Augment":
                query = self._augment_prompt(data, cols, requirement, row_ids, rel_cols)
            elif op_type == "Normalize":
                query = self._normalize_prompt(data, cols, requirement, row_ids, rel_cols)
            else:
                raise ValueError(f"E: Unsupported op type for direct LLM executor: {op_type}")

            if self.self_correction and self.last_log is not None:
                query += f"Last Error: {self.last_log}\n"
            prompt = query
            if cal_tokens(prompt) <= MAX_INPUT_LIMIT - MAX_OUTPUT_LIMIT:
                break

        if len(prompt) == 0:
            raise ValueError("E: The prompt is empty, likely due to token constraints.")
        return prompt

    def _augment_prompt(
        self,
        data: TQAData,
        cols: List[str],
        requirement: str,
        row_ids: List[Any],
        rel_cols: Dict[str, List[Any]],
    ) -> str:
        target_col = self._target_col_from_requirement(requirement)
        expected_col_hint = (
            f'- new_column_name must be exactly "{target_col}".\n' if len(target_col) > 0 else ""
        )
        return (
            "You are an Augment operator.\n"
            "Goal: create one new derived column from the provided source columns.\n"
            f"Question: {data.question}\n"
            f"Requirement: {requirement}\n"
            f"Source Columns: {json.dumps(cols, ensure_ascii=False)}\n"
            f"Row IDs: {json.dumps(row_ids, ensure_ascii=False)}\n"
            f"Source Column Values: {json.dumps(rel_cols, ensure_ascii=False)}\n"
            "Output STRICT JSON only with keys:\n"
            "{\n"
            '  "new_column_name": <string>,\n'
            '  "row_values": [{"row_id": <id>, "value": <value>}, ...]\n'
            "}\n"
            "Constraints:\n"
            f"- You may ONLY use these source columns: {json.dumps(cols, ensure_ascii=False)}.\n"
            + expected_col_hint
            + "- Do not reference any unseen column names.\n"
            + "- row_values must cover every row_id exactly once.\n"
            + "- Keep row order aligned by row_id; do not add/remove rows.\n"
            + '- If value cannot be derived, set value to "[n.a.]".\n'
            + "- Do not output markdown fences or extra text.\n"
        )

    def _target_col_from_requirement(self, requirement: str) -> str:
        if not isinstance(requirement, str):
            return ""
        m = re.search(r'derive\s+"([^"]+)"\s+from\s+source\s+columns', requirement, flags=re.IGNORECASE)
        if m is None:
            return ""
        return str(m.group(1)).strip()

    def _normalize_prompt(
        self,
        data: TQAData,
        cols: List[str],
        requirement: str,
        row_ids: List[Any],
        rel_cols: Dict[str, List[Any]],
    ) -> str:
        target_col = cols[0] if len(cols) == 1 else None
        return (
            "You are a Normalize operator.\n"
            "Goal: rewrite values of existing column(s) into a normalized format.\n"
            f"Question: {data.question}\n"
            f"Requirement: {requirement}\n"
            f"Target Columns: {json.dumps(cols, ensure_ascii=False)}\n"
            f"Row IDs: {json.dumps(row_ids, ensure_ascii=False)}\n"
            f"Column Values: {json.dumps(rel_cols, ensure_ascii=False)}\n"
            "Output STRICT JSON only with keys:\n"
            "{\n"
            '  "column_name": <string>,\n'
            '  "row_values": [{"row_id": <id>, "value": <value>}, ...]\n'
            "}\n"
            "Constraints:\n"
            f"- column_name must be one of {json.dumps(cols, ensure_ascii=False)}.\n"
            + (
                f'- If unsure, use "{target_col}" as column_name.\n' if target_col is not None else ""
            )
            + "- Normalize only the target column values; do not infer or use extra columns.\n"
            + "- row_values must cover every row_id exactly once.\n"
            "- Keep row count and row identity unchanged.\n"
            '- If normalization fails for a row, set value to "[n.a.]".\n'
            + '- The missing marker must be exactly "[n.a.]" alone.\n'
            + '- Never concatenate "[n.a.]" with other text or numbers (e.g., "10[n.a.]" is invalid).\n'
            "- Do not output markdown fences or extra text.\n"
        )

    def _parse_output_to_json(self, out: str) -> Dict[str, Any]:
        text = parse_any_string(out).strip()
        text = text.strip("`").strip()
        for cand in self._json_repair_candidates(text):
            obj = self._try_parse_json_like(cand)
            if isinstance(obj, dict):
                return obj
            if isinstance(obj, list):
                for it in obj:
                    if isinstance(it, dict):
                        return it

        for obj_text in self._extract_balanced_json_objects(text):
            for cand in self._json_repair_candidates(obj_text):
                obj = self._try_parse_json_like(cand)
                if isinstance(obj, dict):
                    return obj
                if isinstance(obj, list):
                    for it in obj:
                        if isinstance(it, dict):
                            return it

        raise ValueError("E: Output is not valid JSON object.")

    def _try_parse_json_like(self, text: str):
        try:
            return json.loads(text)
        except Exception:
            pass
        try:
            return ast.literal_eval(text)
        except Exception:
            return None

    def _json_repair_candidates(self, text: str) -> List[str]:
        if not isinstance(text, str):
            return []
        s = text.strip()
        cands = [s]

        normalized = (
            s.replace("“", '"')
            .replace("”", '"')
            .replace("‘", "'")
            .replace("’", "'")
        )
        if normalized != s:
            cands.append(normalized)

        for base in list(cands):
            # Common JSON-ish issues from LLMs: python literals and trailing commas.
            repaired = re.sub(r"\bNone\b", "null", base)
            repaired = re.sub(r"\bTrue\b", "true", repaired)
            repaired = re.sub(r"\bFalse\b", "false", repaired)
            repaired = re.sub(r",\s*([}\]])", r"\1", repaired)
            if repaired != base:
                cands.append(repaired)

        # Keep order while removing duplicates.
        uniq = []
        seen = set()
        for c in cands:
            if c not in seen:
                seen.add(c)
                uniq.append(c)
        return uniq

    def _extract_balanced_json_objects(self, text: str) -> List[str]:
        objs: List[str] = []
        if not isinstance(text, str) or len(text) == 0:
            return objs

        in_str = False
        esc = False
        depth = 0
        start = -1

        for i, ch in enumerate(text):
            if in_str:
                if esc:
                    esc = False
                    continue
                if ch == "\\":
                    esc = True
                    continue
                if ch == '"':
                    in_str = False
                continue

            if ch == '"':
                in_str = True
                continue

            if ch == "{":
                if depth == 0:
                    start = i
                depth += 1
                continue

            if ch == "}":
                if depth > 0:
                    depth -= 1
                    if depth == 0 and start >= 0:
                        objs.append(text[start : i + 1])
                        start = -1

        return objs

    def _row_id_key(self, rid: Any) -> str:
        return str(rid).strip()

    def _row_values_to_values(self, row_values: List[Dict[str, Any]], data: TQAData) -> List[Any]:
        if not isinstance(row_values, list):
            raise ValueError("E: row_values must be a list.")

        row_id_list = data.tbl["row_id"].tolist() if "row_id" in data.tbl.columns else list(range(len(data.tbl)))
        id_to_pos = {}
        for i, rid in enumerate(row_id_list):
            key = self._row_id_key(rid)
            if key in id_to_pos:
                raise ValueError(f"E: duplicated row_id in table: {rid}")
            id_to_pos[key] = i

        values = ["[n.a.]"] * len(row_id_list)
        seen = set()
        for rec in row_values:
            if not isinstance(rec, dict):
                raise ValueError("E: each item in row_values must be an object with row_id and value.")
            if "row_id" not in rec or "value" not in rec:
                raise ValueError("E: each item in row_values must contain row_id and value.")
            key = self._row_id_key(rec["row_id"])
            if key not in id_to_pos:
                raise ValueError(f"E: output row_id {rec['row_id']} does not exist in current table.")
            if key in seen:
                raise ValueError(f"E: duplicated row_id in output: {rec['row_id']}")
            seen.add(key)
            values[id_to_pos[key]] = rec["value"]

        if len(seen) != len(row_id_list):
            raise ValueError(f"E: row_values must cover all rows, expected {len(row_id_list)}, got {len(seen)}.")

        return values

    def _validate_payload(self, payload: Dict[str, Any], data: TQAData, logical_op: LogicalOperator) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("E: Payload must be a dict.")

        if logical_op.type == "Augment":
            if "new_column_name" not in payload:
                raise ValueError("E: Augment payload must include new_column_name.")
            if not isinstance(payload["new_column_name"], str) or len(payload["new_column_name"].strip()) == 0:
                raise ValueError("E: new_column_name must be a non-empty string.")
            payload["new_column_name"] = payload["new_column_name"].strip()
            expected_col = str(getattr(logical_op, "new_column", "") or "").strip()
            if len(expected_col) == 0:
                expected_col = self._target_col_from_requirement(str(getattr(logical_op, "req", "") or ""))
            if len(expected_col) > 0 and payload["new_column_name"] != expected_col:
                self.logger.log_message(
                    level="debug",
                    msg=(
                        f"[AugmentColumnAlign] rename payload new_column_name "
                        f"from `{payload['new_column_name']}` to `{expected_col}`."
                    ),
                )
                payload["new_column_name"] = expected_col
            if "row_values" not in payload:
                raise ValueError("E: Augment payload must include row_values.")
            payload["values"] = self._row_values_to_values(payload["row_values"], data)
            if payload["new_column_name"] in data.tbl.columns:
                raise ValueError(f"E: target column {payload['new_column_name']} already exists.")
            return payload

        if logical_op.type == "Normalize":
            if "column_name" not in payload:
                if len(logical_op.cols) != 1:
                    raise ValueError("E: Normalize payload missing column_name for multi-column op.")
                payload["column_name"] = logical_op.cols[0]
            if not isinstance(payload["column_name"], str) or len(payload["column_name"].strip()) == 0:
                raise ValueError("E: column_name must be a non-empty string.")
            if payload["column_name"] not in data.tbl.columns:
                raise ValueError(f"E: normalize column {payload['column_name']} does not exist.")
            if payload["column_name"] not in logical_op.cols:
                raise ValueError(f"E: normalize column {payload['column_name']} not in logical op columns {logical_op.cols}.")
            if "row_values" not in payload:
                raise ValueError("E: Normalize payload must include row_values.")
            payload["values"] = self._row_values_to_values(payload["row_values"], data)
            return payload

        raise ValueError(f"E: Unsupported logical op type: {logical_op.type}")

    def _apply_payload(self, data: TQAData, logical_op: LogicalOperator, payload: Dict[str, Any]) -> TQAData:
        ret = copy.deepcopy(data)
        if logical_op.type == "Augment":
            new_col = payload["new_column_name"]
            values = payload["values"]
            ret.tbl[new_col] = values
            ret.tbl[new_col] = ret.tbl[new_col].apply(lambda x: "[n.a.]" if pd.isna(x) else x)
            return ret

        if logical_op.type == "Normalize":
            col = payload["column_name"]
            values = payload["values"]
            ret.tbl[col] = values
            ret.tbl[col] = ret.tbl[col].apply(lambda x: "[n.a.]" if pd.isna(x) else x)
            return ret

        raise ValueError(f"E: Unsupported logical op type: {logical_op.type}")
