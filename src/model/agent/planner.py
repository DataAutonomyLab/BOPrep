import ast
import json
import os
import re
import sqlite3
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import pandas as pd

from .simple_agent import *


def _connect_readonly_sqlite(db_path: str):
    try:
        uri = Path(str(db_path)).resolve().as_uri() + "?mode=ro&immutable=1"
        return sqlite3.connect(uri, uri=True, timeout=30)
    except Exception:
        return sqlite3.connect(str(db_path), timeout=30)


class Planner(Agent):
    def __init__(
        self,
        llm_name=LLM_NAME,
        chains: List = [InitOP()],
        PROMPT=None,
        agent_name="planner",
        logger_root="tmp/table_llm_log",
        logger_file=f"mula_tabpro_v{TABLELLM_VERSION}.log",
        sketch_k=None,
    ):
        super().__init__(
            llm_name=llm_name,
            chains=chains,
            PROMPT=PROMPT,
            agent_name=agent_name,
            logger_root=logger_root,
            logger_file=logger_file,
        )
        self.sketch_k = self._resolve_sketch_k(sketch_k)
        self.raw_sketch_dump_path = os.path.join(TMP_DIR, "outputs", f"planner_raw_sketches_{LLM_NAME}.json")
        # Cache for coverage evidence values: (db_path, table, column) -> distinct values
        self._coverage_value_cache: Dict[Tuple[str, str, str], List[str]] = {}
        self._description_cache: Dict[str, Dict[Tuple[str, str], str]] = {}

    def _resolve_sketch_k(self, sketch_k) -> int:
        raw = sketch_k
        if raw is None:
            raw = os.getenv("PLANNER_SKETCH_K", "5")
        try:
            k = int(raw)
        except Exception:
            k = 5
        return max(1, k)

    def process(self, data: TQAData):
        self.logger.log_message(
            msg="\n".join(
                [
                    "/*************** describe data ***************/",
                    f"title‘{data.title}",
                    f"Question‘{data.question}",
                    f"Answer‘{data.label}",
                ]
            )
        )

        schema_sketch = self._build_schema_sketch(data)
        raw_sketches = self._generate_multi_sketches(data, schema_sketch)
        self._persist_raw_sketches(data, schema_sketch, raw_sketches)
        sketches = self._prefilter_sketches(data, raw_sketches)
        table_columns = getattr(data, "table_columns", None)
        is_multitable = TASK_TYPE == "birdqa" and isinstance(table_columns, dict) and len(table_columns) > 0

        candidate_plans: List[Dict[str, Any]] = []
        for idx, sketch in enumerate(sketches):
            chains = self._construct_plan_from_sketch(data, sketch)
            chains = self._apply_join_role_aliases(chains)
            chains = self._drop_nonintroducing_joins(chains)
            if len(chains) == 0:
                continue
            if is_multitable and self._has_unavailable_multitable_refs(chains):
                continue
            rel_cols = self._collect_related_cols_from_ops(chains, data.tbl.columns.tolist())
            plan_summary = self._plan_to_summary(chains)
            candidate_plans.append(
                {
                    "sketch_idx": idx,
                    "sketch": sketch,
                    "plan_summary": plan_summary,
                    "related_columns": rel_cols,
                    "logical_ops": chains,
                }
            )

        self.logger.log_message(
            msg="\n".join(
                [
                    "/*************** multi-sketch candidate planner ***************/",
                    f"Raw Sketch Count‘{len(raw_sketches)}",
                    f"Sketch Count After Prefilter‘{len(sketches)}",
                    f"Candidate Plan Count‘{len(candidate_plans)}",
                    "Candidate Plans"
                    + json.dumps(
                        [
                            {
                                "sketch_idx": p["sketch_idx"],
                                "plan_summary": p["plan_summary"],
                                "related_columns": p["related_columns"],
                                "logical_ops": [str(op) for op in p["logical_ops"]],
                            }
                            for p in candidate_plans
                        ],
                        ensure_ascii=False,
                    ),
                ]
            )
        )
        return candidate_plans

    def _persist_raw_sketches(self, data: TQAData, schema_sketch: str, raw_sketches: List[Dict[str, Any]]) -> None:
        try:
            out_dir = os.path.dirname(self.raw_sketch_dump_path)
            if len(out_dir) > 0:
                os.makedirs(out_dir, exist_ok=True)

            payload: Dict[str, Any] = {}
            if os.path.exists(self.raw_sketch_dump_path):
                try:
                    with open(self.raw_sketch_dump_path, "r", encoding="utf-8") as f:
                        old_payload = json.load(f)
                    if isinstance(old_payload, dict):
                        payload = old_payload
                except Exception:
                    payload = {}

            data_id = str(getattr(data, "id", "unknown_id"))
            payload[data_id] = {
                "title": str(getattr(data, "title", "")),
                "question": str(getattr(data, "question", "")),
                "schema_sketch": schema_sketch,
                "raw_sketch_count": len(raw_sketches) if isinstance(raw_sketches, list) else 0,
                "raw_sketches": raw_sketches if isinstance(raw_sketches, list) else [],
            }

            with open(self.raw_sketch_dump_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.log_message(level="warning", msg=f"W: failed to persist raw sketches: {e}")

    def _build_schema_sketch(self, data: TQAData) -> str:
        table_columns = getattr(data, "table_columns", None)
        if isinstance(table_columns, dict) and len(table_columns) > 0:
            return self._build_multi_table_schema_sketch(data, table_columns)

        df = data.tbl
        row_cnt, col_cnt = len(df), len(df.columns)
        cols = list(df.columns)
        first_row = df.iloc[0].to_dict() if row_cnt > 0 else {}
        last_row = df.iloc[-1].to_dict() if row_cnt > 0 else {}
        first_row = {k: str(v) for k, v in first_row.items()}
        last_row = {k: str(v) for k, v in last_row.items()}
        table_name = self._resolve_table_name(data)
        sketch = {
            "table_name": table_name,
            "columns": cols,
            "first_row": first_row,
            "last_row": last_row,
            "row_count": row_cnt,
            "column_count": col_cnt,
        }
        return json.dumps([sketch], ensure_ascii=False)

    def _description_dir_for_data(self, data: TQAData) -> str:
        desc_dir = str(getattr(data, "db_descriptions", "") or "").strip()
        if len(desc_dir) > 0 and os.path.isdir(desc_dir):
            return desc_dir
        db_path = str(getattr(data, "db_path", "") or "").strip()
        if len(db_path) == 0:
            return ""
        maybe_desc = os.path.join(os.path.dirname(db_path), "database_description")
        if os.path.isdir(maybe_desc):
            return maybe_desc
        return ""

    def _load_column_descriptions_for_planner(self, desc_dir: str) -> Dict[Tuple[str, str], str]:
        desc_dir = str(desc_dir or "").strip()
        if len(desc_dir) == 0 or not os.path.isdir(desc_dir):
            return {}
        if desc_dir in self._description_cache:
            return self._description_cache[desc_dir]
        out: Dict[Tuple[str, str], str] = {}
        try:
            files = [x for x in os.listdir(desc_dir) if str(x).lower().endswith(".csv")]
        except Exception:
            self._description_cache[desc_dir] = out
            return out
        for fn in files:
            table_name = str(fn).rsplit(".", 1)[0]
            path = os.path.join(desc_dir, fn)
            try:
                df = pd.read_csv(path, encoding="utf-8-sig")
            except Exception:
                try:
                    df = pd.read_csv(path, encoding="latin-1")
                except Exception:
                    continue
            df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
            for _, row in df.iterrows():
                raw_col = str(row.get("original_column_name", "")).strip()
                if len(raw_col) == 0:
                    continue
                parts = []
                for key in ["column_name", "column_description", "value_description"]:
                    val = str(row.get(key, "")).strip()
                    if len(val) > 0 and val.lower() != "nan" and val not in parts:
                        parts.append(val)
                if len(parts) == 0:
                    continue
                desc = re.sub(r"\s+", " ", "; ".join(parts)).strip()
                out[(table_name.lower(), raw_col.lower())] = desc[:220]
        self._description_cache[desc_dir] = out
        return out

    def _table_column_description_lines(self, data: TQAData, table_name: str, col_names: List[str]) -> List[str]:
        descs = self._load_column_descriptions_for_planner(self._description_dir_for_data(data))
        if len(descs) == 0:
            return []
        out: List[str] = []
        table_key = str(table_name).strip().lower()
        for col in col_names:
            col_name = str(col).strip()
            desc = descs.get((table_key, col_name.lower()), "")
            if len(desc) == 0:
                continue
            out.append(f"- {table_name}.{col_name}: {desc}")
        return out

    def _build_multi_table_schema_sketch(self, data: TQAData, table_columns: Dict[str, List[str]]) -> str:
        previews = getattr(data, "table_preview", {}) or {}
        db_title = str(getattr(data, "title", "")).strip()
        blocks: List[str] = []
        table_name_map = {str(t).strip().lower(): str(t) for t in table_columns.keys()}

        def _canon_table(t: Any) -> str:
            key = str(t).strip().lower()
            return table_name_map.get(key, str(t).strip())

        def _has_column(t: str, c: str) -> bool:
            cols = table_columns.get(t, [])
            if not isinstance(cols, list):
                return False
            ck = str(c).strip().lower()
            return any(str(x).strip().lower() == ck for x in cols)

        for table_name, cols in table_columns.items():
            tname = str(table_name).strip()
            col_names = [str(c).strip() for c in (cols if isinstance(cols, list) else []) if len(str(c).strip()) > 0]
            qualified_cols = [f"{tname}.{c}" for c in col_names]
            pv = previews.get(tname, {}) if isinstance(previews, dict) else {}

            title_name = f"{db_title}.{tname}" if len(db_title) > 0 else tname
            lines = [
                f"Title: {title_name}",
                "Columns: " + ", ".join([json.dumps(c, ensure_ascii=False) for c in qualified_cols]),
            ]
            desc_lines = self._table_column_description_lines(data, tname, col_names)
            if len(desc_lines) > 0:
                lines.append("Column descriptions:")
                lines.extend(desc_lines)
            lines.append("/*")
            for qcol in qualified_cols:
                values = self._compose_schema_sample_values(pv, qcol)
                val_text = " | ".join([json.dumps(v, ensure_ascii=False) for v in values])
                lines.append(f"{json.dumps(qcol, ensure_ascii=False)}: {val_text}")
            lines.append("*/")
            blocks.append("\n".join(lines))

        fk_lines: List[str] = []
        fk_hints = getattr(data, "foreign_keys", None)
        if isinstance(fk_hints, list) and len(fk_hints) > 0:
            seen = set()
            for fk in fk_hints:
                if not isinstance(fk, dict):
                    continue
                lt = _canon_table(fk.get("left_table", ""))
                rt = _canon_table(fk.get("right_table", ""))
                lc = str(fk.get("left_column", "")).strip()
                rc = str(fk.get("right_column", "")).strip()
                if len(lt) == 0 or len(rt) == 0 or len(lc) == 0 or len(rc) == 0:
                    continue
                if lt not in table_columns or rt not in table_columns:
                    continue
                if not _has_column(lt, lc) or not _has_column(rt, rc):
                    continue
                pair = (f"{lt}.{lc}", f"{rt}.{rc}")
                key = tuple(sorted([pair[0].lower(), pair[1].lower()]))
                if key in seen:
                    continue
                seen.add(key)
                fk_lines.append(
                    f"- {json.dumps(pair[0], ensure_ascii=False)} = {json.dumps(pair[1], ensure_ascii=False)}"
                )
        if len(fk_lines) > 0:
            blocks.append("FK Hints:\n" + "\n".join(fk_lines))

        q_hint = ""
        for attr in ("hint", "evidence"):
            raw = getattr(data, attr, None)
            if raw is None:
                continue
            txt = str(raw).strip()
            if len(txt) > 0:
                q_hint = txt
                break
        if len(q_hint) > 0:
            blocks.append("Question Hint:\n" + q_hint)

        return "\n\n".join(blocks)

    def _compose_schema_sample_values(self, table_preview: Any, qualified_col: str) -> List[str]:
        pv = table_preview if isinstance(table_preview, dict) else {}
        sampled = pv.get("sampled_values", {})
        seq: List[str] = []
        if isinstance(sampled, dict):
            raw_seq = sampled.get(qualified_col, [])
            if isinstance(raw_seq, list):
                seq = [self._preview_val_to_text(x) for x in raw_seq]

        first_row = pv.get("first_row", {})
        last_row = pv.get("last_row", {})
        if not isinstance(first_row, dict):
            first_row = {}
        if not isinstance(last_row, dict):
            last_row = {}

        first_v = seq[0] if len(seq) > 0 else self._preview_val_to_text(first_row.get(qualified_col, ""))
        last_v = seq[1] if len(seq) > 1 else self._preview_val_to_text(last_row.get(qualified_col, ""))

        extra_candidates = seq[2:] if len(seq) > 2 else []
        extra_one = ""
        for v in extra_candidates:
            text = self._preview_val_to_text(v)
            if self._is_preview_empty(text):
                continue
            if text == first_v or text == last_v:
                continue
            extra_one = text
            break
        values = [first_v, last_v, extra_one]
        return values

    def _preview_val_to_text(self, v: Any) -> str:
        if v is None:
            return ""
        return str(v)

    def _is_preview_empty(self, v: Any) -> bool:
        txt = str(v).strip() if v is not None else ""
        if len(txt) == 0:
            return True
        return txt.lower() in {"none", "null", "nan", "[n.a.]", "n/a", "na"}

    def _resolve_table_name(self, data: TQAData) -> str:
        title = getattr(data, "title", None)
        if title is not None:
            name = str(title).strip()
            if len(name) > 0:
                return name

        data_id = getattr(data, "id", None)
        if data_id is not None:
            name = str(data_id).strip()
            if len(name) > 0:
                return name
        return "w"

    def _generate_multi_sketches(self, data: TQAData, schema_sketch: str) -> List[Dict[str, Any]]:
        self.last_log = None
        self.err_raise_cnt = 0
        self.self_corr_inses = []
        self.icl_inses = []

        while True:
            prompt = self._multi_sketch_prompt(data, schema_sketch)
            out = self.gpt.query(prompt)
            self.logger.log_message(line_limit=cut_log, level="debug", msg="Prompt: " + prompt)
            self.logger.log_message(line_limit=cut_log, level="debug", msg=f"Output: {out}")
            try:
                sketches = self._parse_json_array(out)
                if not isinstance(sketches, list) or len(sketches) == 0:
                    raise ValueError("E: sketches must be a non-empty list.")
                sketches = [s for s in sketches if isinstance(s, dict)]
                if len(sketches) == 0:
                    raise ValueError("E: no valid sketch object found.")
                return sketches[: self.sketch_k]
            except Exception as e:
                self._record_error_raise(data.id + "(ID)" + str(e))

    def _multi_sketch_prompt(self, data: TQAData, schema_sketch: str) -> str:
        demo = DEMO_MULTI_SKETCH_PLANNER
        query = QUERY_MULTI_SKETCH_PLANNER_STRICT.format(
            K=self.sketch_k,
            question=data.question,
            schema_sketch=schema_sketch,
        )
        prompt = demo + "\n\n" + query
        if self.self_correction and self.last_log is not None:
            prompt += f"\nLast Error: {self.last_log}\n"
        if cal_tokens(prompt) > MAX_INPUT_LIMIT - MAX_OUTPUT_LIMIT:
            raise ValueError("E: planner multi-sketch prompt exceeds token limit.")
        return prompt

    def _parse_json_array(self, out: str) -> List[Any]:
        text = parse_any_string(out).strip().strip("`").strip()
        try:
            obj = json.loads(text)
            if isinstance(obj, list):
                return obj
        except Exception:
            pass

        m = re.search(r"\[.*\]", text, re.DOTALL)
        if m is not None:
            frag = m.group(0)
            try:
                obj = json.loads(frag)
                if isinstance(obj, list):
                    return obj
            except Exception:
                pass
            try:
                obj = ast.literal_eval(frag)
                if isinstance(obj, list):
                    return obj
            except Exception:
                pass
        raise ValueError("E: planner output is not valid JSON array.")

    def _prefilter_sketches(self, data: TQAData, sketches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        table_cols = set([str(c).strip().lower() for c in data.tbl.columns.tolist()])
        table_columns = getattr(data, "table_columns", None)
        is_multitable = TASK_TYPE == "birdqa" and isinstance(table_columns, dict) and len(table_columns) > 0
        if isinstance(table_columns, dict):
            for tname, cols in table_columns.items():
                table_cols.add(str(tname).strip().lower())
                if isinstance(cols, list):
                    for c in cols:
                        col = str(c).strip()
                        if len(col) == 0:
                            continue
                        table_cols.add(col.lower())
                        table_cols.add(f"{str(tname).strip().lower()}.{col.lower()}")
        valid_sketches: List[Dict[str, Any]] = []
        schema_invalid_sketch_seen = False

        for sketch in sketches:
            if not isinstance(sketch, dict):
                continue
            if is_multitable:
                sketch = self._drop_disconnected_unneeded_sketch(sketch)
                sketch = self._drop_nonintroducing_sketch_joins(data, sketch, table_columns)
                if not isinstance(sketch, dict):
                    continue
            if is_multitable and (not self._sketch_has_join(sketch)) and self._sketch_table_ref_count(sketch) < 2:
                continue
            if is_multitable and self._has_redundant_join_graph(sketch):
                continue
            if self._has_invalid_augment_target(sketch, table_cols):
                schema_invalid_sketch_seen = True
                continue
            if self._has_unresolved_input_columns(sketch, table_cols):
                schema_invalid_sketch_seen = True
                continue
            valid_sketches.append(sketch)

        if len(valid_sketches) == 0:
            if schema_invalid_sketch_seen:
                return []
            if is_multitable:
                return []
            valid_sketches = [s for s in sketches if isinstance(s, dict)]
            if len(valid_sketches) == 0:
                return sketches

        if is_multitable:
            return valid_sketches[: self.sketch_k]

        # Semantic Coverage-Based Sketch Filtering:
        # For each sketch, compute coverage using its own question_grounding
        # and its own operator-side evidence.
        scored: List[tuple] = []
        best_score = -1.0
        for sketch in valid_sketches:
            question_elements = self._extract_question_elements([sketch])
            evidence = self._extract_sketch_evidence(data, sketch)
            if len(question_elements) == 0:
                score = 0.0
            else:
                score = self._coverage_score(question_elements, evidence)
            scored.append((sketch, score))
            if score > best_score:
                best_score = score

        eps = 1e-12
        kept = [s for s, score in scored if abs(score - best_score) <= eps]
        if len(kept) == 0:
            return valid_sketches
        return kept

    def _drop_disconnected_unneeded_sketch(self, sketch: Dict[str, Any]) -> Dict[str, Any]:
        op_ins = sketch.get("operator_instructions", [])
        if not isinstance(op_ins, list) or len(op_ins) == 0:
            return sketch

        join_edges: List[Dict[str, Any]] = []
        join_key_refs: Set[str] = set()
        for idx, ins in enumerate(op_ins):
            if not isinstance(ins, dict):
                continue
            if self._normalize_op_name(ins.get("op", "")) != "Join":
                continue
            join_cols = ins.get("join_columns", [])
            if not isinstance(join_cols, list) or len(join_cols) != 2:
                continue
            refs = [str(x).strip() for x in join_cols if isinstance(x, str) and "." in x]
            if len(refs) != 2:
                continue
            left_t, _ = self._join_ref_parts(refs[0])
            right_t, _ = self._join_ref_parts(refs[1])
            if len(left_t) == 0 or len(right_t) == 0:
                continue
            join_edges.append({"idx": idx, "tables": [left_t, right_t], "refs": refs})
            join_key_refs.update(refs)

        if len(join_edges) <= 1:
            return sketch

        parent: Dict[str, str] = {}

        def _find(x: str) -> str:
            x = str(x).strip().lower()
            parent.setdefault(x, x)
            if parent[x] != x:
                parent[x] = _find(parent[x])
            return parent[x]

        def _union(a: str, b: str):
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        for edge in join_edges:
            _union(edge["tables"][0], edge["tables"][1])

        edge_component: Dict[int, str] = {}
        component_tables: Dict[str, Set[str]] = defaultdict(set)
        for edge in join_edges:
            tables = [str(t).strip().lower() for t in edge["tables"]]
            root = _find(tables[0])
            edge_component[int(edge["idx"])] = root
            for t in tables:
                component_tables[root].add(t)

        if len(component_tables) <= 1:
            return sketch

        requested_cols: List[str] = []
        for ins in op_ins:
            if not isinstance(ins, dict):
                continue
            op_type = self._normalize_op_name(ins.get("op", ""))
            if op_type == "Join":
                continue
            if op_type == "Normalize":
                col = ins.get("column", None)
                if isinstance(col, str):
                    requested_cols.append(col.strip())
                continue
            for key in ["columns", "source_columns"]:
                vals = ins.get(key, [])
                if isinstance(vals, list):
                    requested_cols.extend([str(v).strip() for v in vals if isinstance(v, str)])

        def _prefix(col: str) -> str:
            return str(col).split(".", 1)[0].strip().lower() if "." in str(col) else ""

        scores: Dict[str, Tuple[int, int, int]] = {}
        for root, tables in component_tables.items():
            meaningful = 0
            total = 0
            for col in requested_cols:
                pref = _prefix(col)
                if len(pref) == 0 or pref not in tables:
                    continue
                total += 1
                if col not in join_key_refs:
                    meaningful += 1
            scores[root] = (meaningful, total, len(tables))

        best_root, best_score = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[0]
        if best_score[0] <= 0 and best_score[1] <= 0:
            return sketch
        keep_tables = component_tables.get(best_root, set())

        cleaned_ops: List[Dict[str, Any]] = []
        for idx, ins in enumerate(op_ins):
            if not isinstance(ins, dict):
                continue
            op_type = self._normalize_op_name(ins.get("op", ""))
            if op_type == "Join":
                if edge_component.get(idx) == best_root:
                    cleaned_ops.append(ins)
                continue

            new_ins = dict(ins)
            if op_type == "Normalize":
                col = str(new_ins.get("column", "")).strip()
                pref = _prefix(col)
                if len(pref) == 0 or pref in keep_tables:
                    cleaned_ops.append(new_ins)
                continue

            if op_type == "Filter":
                vals = new_ins.get("columns", [])
                if isinstance(vals, list):
                    cols = [
                        c for c in vals
                        if not isinstance(c, str) or "." not in c or _prefix(c) in keep_tables
                    ]
                    if len(cols) == 0:
                        continue
                    new_ins["columns"] = cols
                cleaned_ops.append(new_ins)
                continue

            if op_type == "Augment":
                vals = new_ins.get("source_columns", [])
                if isinstance(vals, list):
                    cols = [
                        c for c in vals
                        if not isinstance(c, str) or "." not in c or _prefix(c) in keep_tables
                    ]
                    if len(cols) == 0:
                        continue
                    new_ins["source_columns"] = cols
                cleaned_ops.append(new_ins)
                continue

            cleaned_ops.append(new_ins)

        if len(cleaned_ops) == len(op_ins):
            return sketch
        out = dict(sketch)
        out["operator_instructions"] = cleaned_ops
        return out

    def _drop_nonintroducing_sketch_joins(
        self,
        data: TQAData,
        sketch: Dict[str, Any],
        table_columns: Dict[str, List[str]],
    ) -> Any:
        op_ins = sketch.get("operator_instructions", [])
        if not isinstance(op_ins, list) or len(op_ins) == 0:
            return sketch
        if not isinstance(table_columns, dict) or len(table_columns) == 0:
            return sketch

        join_ops: List[LogicalOperator] = []
        join_positions: List[int] = []
        invalid_join_positions: Set[int] = set()
        repaired_refs_by_pos: Dict[int, List[str]] = {}
        join_replacements_by_pos: Dict[int, List[List[str]]] = {}
        for idx, ins in enumerate(op_ins):
            if not isinstance(ins, dict):
                continue
            if self._normalize_op_name(ins.get("op", "")) != "Join":
                continue
            join_cols = ins.get("join_columns", [])
            if not isinstance(join_cols, list) or len(join_cols) != 2:
                continue
            refs = [str(x).strip() for x in join_cols if isinstance(x, str) and "." in x]
            if len(refs) != 2:
                continue
            refs = self._repair_join_refs_to_unique_fk(data, refs, table_columns)
            if not isinstance(refs, list) or len(refs) != 2:
                continue
            if not all(isinstance(x, str) and "." in x for x in refs):
                continue
            left_t, _ = self._join_ref_parts(refs[0])
            right_t, _ = self._join_ref_parts(refs[1])
            left_t = self._resolve_table_name(left_t, table_columns)
            right_t = self._resolve_table_name(right_t, table_columns)
            if not self._is_direct_fk_join_refs(data, refs, table_columns):
                inferred_refs = self._repair_join_refs_to_inferred_fk(data, refs, table_columns)
                if not self._is_direct_fk_join_refs(data, inferred_refs, table_columns):
                    path = self._find_unique_fk_path_between_tables(
                        left_t,
                        right_t,
                        getattr(data, "foreign_keys", []) or [],
                        table_columns,
                    )
                    path_refs: List[List[str]] = []
                    if isinstance(path, list) and len(path) > 0:
                        path_valid = True
                        for edge in path:
                            if not isinstance(edge, tuple) or len(edge) != 4:
                                path_valid = False
                                break
                            edge_left_table, edge_left_col, edge_right_table, edge_right_col = edge
                            if not self._column_in_table(edge_left_table, edge_left_col, table_columns):
                                path_valid = False
                                break
                            if not self._column_in_table(edge_right_table, edge_right_col, table_columns):
                                path_valid = False
                                break
                            path_refs.append(
                                [
                                    f"{edge_left_table}.{edge_left_col}",
                                    f"{edge_right_table}.{edge_right_col}",
                                ]
                            )
                        if not path_valid:
                            path_refs = []
                    if len(path_refs) == 0:
                        invalid_join_positions.add(idx)
                        continue
                    join_replacements_by_pos[idx] = path_refs
                    refs = path_refs[0]
                else:
                    refs = inferred_refs
            repaired_refs_by_pos[idx] = refs
            for repl_refs in join_replacements_by_pos.get(idx, [refs]):
                join_positions.append(idx)
                join_ops.append(JoinOp(req=str(ins.get("req", "") or ins.get("requirement", "")), join_columns=repl_refs))

        if len(join_ops) <= 1 and len(invalid_join_positions) == 0:
            return sketch

        role_alias_join_positions: Set[int] = set()
        if len(join_ops) > 1:
            alias_by_join_side = self._role_alias_assignments(join_ops)
            role_alias_join_positions = {
                join_positions[join_idx]
                for join_idx, _table_key in alias_by_join_side.keys()
                if 0 <= join_idx < len(join_positions)
            }

        loaded_tables: Set[str] = set()
        cleaned_ops: List[Dict[str, Any]] = []
        changed = False

        for idx, ins in enumerate(op_ins):
            if not isinstance(ins, dict):
                cleaned_ops.append(ins)
                continue
            if self._normalize_op_name(ins.get("op", "")) != "Join":
                cleaned_ops.append(ins)
                continue

            if idx in invalid_join_positions:
                changed = True
                continue

            refs_list = join_replacements_by_pos.get(idx)
            refs = repaired_refs_by_pos.get(idx)
            if refs_list is None:
                refs_list = [refs] if isinstance(refs, list) and len(refs) == 2 else []
            if len(refs_list) == 0:
                cleaned_ops.append(ins)
                continue

            appended_any = False
            saw_valid_replacement = False
            for refs in refs_list:
                if not isinstance(refs, list) or len(refs) != 2:
                    continue

                tables = []
                for ref in refs:
                    table_name, _ = self._join_ref_parts(ref)
                    table_name = self._resolve_table_name(table_name, table_columns)
                    if len(table_name) > 0:
                        tables.append(table_name)
                if len(tables) != 2:
                    continue
                saw_valid_replacement = True

                introduces = any(t.lower() not in loaded_tables for t in tables)
                if (not introduces) and idx not in role_alias_join_positions:
                    changed = True
                    continue

                new_ins = dict(ins)
                old_refs = ins.get("join_columns", [])
                if old_refs != refs:
                    new_ins["join_columns"] = refs
                    new_ins["requirement"] = (
                        f"{tables[0]} join {tables[1]} using columns {refs[0]} and {refs[1]}"
                    )
                    changed = True
                cleaned_ops.append(new_ins)
                appended_any = True
                for table_name in tables:
                    loaded_tables.add(table_name.lower())
            if not appended_any and not saw_valid_replacement:
                cleaned_ops.append(ins)

        if not changed:
            return sketch
        out = dict(sketch)
        out["operator_instructions"] = cleaned_ops
        return out

    def _sketch_has_join(self, sketch: Dict[str, Any]) -> bool:
        op_ins = sketch.get("operator_instructions", [])
        if not isinstance(op_ins, list):
            return False
        for ins in op_ins:
            if not isinstance(ins, dict):
                continue
            if self._normalize_op_name(ins.get("op", "")) == "Join":
                return True
        return False

    def _sketch_table_ref_count(self, sketch: Dict[str, Any]) -> int:
        op_ins = sketch.get("operator_instructions", [])
        if not isinstance(op_ins, list):
            return 0
        tables: Set[str] = set()
        for ins in op_ins:
            if not isinstance(ins, dict):
                continue
            for key in ["columns", "source_columns", "join_columns"]:
                vals = ins.get(key, [])
                if isinstance(vals, str):
                    vals = [vals]
                if not isinstance(vals, list):
                    continue
                for v in vals:
                    if not isinstance(v, str) or "." not in v:
                        continue
                    t, _ = v.split(".", 1)
                    t = t.strip().lower()
                    if len(t) > 0:
                        tables.add(t)
        return len(tables)

    def _alias_stem_from_role_column(self, role_col: str, source_table: str, source_col: str) -> str:
        raw = str(role_col).strip()
        if len(raw) == 0:
            return ""
        raw = re.sub(r"([a-z])([A-Z])", r"\1_\2", raw)
        stem = re.sub(r"[^0-9a-zA-Z]+", "_", raw).strip("_").lower()
        stem = re.sub(r"_+", "_", stem)
        for suffix in ["_id", "id"]:
            if stem.endswith(suffix) and len(stem) > len(suffix):
                stem = stem[: -len(suffix)].strip("_")
                break
        source_norm = re.sub(r"[^0-9a-zA-Z]+", "_", str(source_table).strip()).strip("_").lower()
        source_col_norm = re.sub(r"[^0-9a-zA-Z]+", "_", str(source_col).strip()).strip("_").lower()
        source_col_stem = source_col_norm
        for suffix in ["_id", "id"]:
            if source_col_stem.endswith(suffix) and len(source_col_stem) > len(suffix):
                source_col_stem = source_col_stem[: -len(suffix)].strip("_")
                break
        generic = {"", "id", "key", "code", source_norm, source_col_norm, source_col_stem}
        if stem in generic:
            return ""
        return stem

    def _join_ref_parts(self, ref: Any) -> Tuple[str, str]:
        if not isinstance(ref, str) or "." not in ref:
            return "", ""
        t, c = ref.split(".", 1)
        return t.strip(), c.strip()

    def _role_alias_assignments(self, ops: List[LogicalOperator]) -> Dict[Tuple[int, str], str]:
        occurrences: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
        for idx, op in enumerate(list(ops or [])):
            if str(getattr(op, "type", "")) != "Join":
                continue
            refs = getattr(op, "join_columns", []) or []
            if not isinstance(refs, list) or len(refs) != 2:
                continue
            left_t, left_c = self._join_ref_parts(refs[0])
            right_t, right_c = self._join_ref_parts(refs[1])
            if len(left_t) == 0 or len(right_t) == 0:
                continue
            occurrences[(left_t.lower(), left_c.lower())].append(
                {"idx": idx, "table": left_t, "col": left_c, "other_table": right_t, "other_col": right_c}
            )
            occurrences[(right_t.lower(), right_c.lower())].append(
                {"idx": idx, "table": right_t, "col": right_c, "other_table": left_t, "other_col": left_c}
            )

        assigned: Dict[Tuple[int, str], str] = {}
        used_aliases: Set[str] = set()
        for (_table_key, _col_key), items in occurrences.items():
            if len(items) < 2:
                continue
            stems = [
                self._alias_stem_from_role_column(
                    item.get("other_col", ""),
                    item.get("table", ""),
                    item.get("col", ""),
                )
                for item in items
            ]
            nonempty = [s for s in stems if len(s) > 0]
            if len(set(nonempty)) < 2:
                continue
            for item, stem in zip(items, stems):
                if len(stem) == 0:
                    continue
                alias = stem
                table_norm = re.sub(r"[^0-9a-zA-Z]+", "_", str(item.get("table", "")).strip()).strip("_").lower()
                if alias == table_norm:
                    alias = f"{alias}_role"
                base = alias
                k = 2
                while alias in used_aliases:
                    alias = f"{base}_{k}"
                    k += 1
                used_aliases.add(alias)
                assigned[(int(item["idx"]), str(item["table"]).lower())] = alias
        return assigned

    def _apply_join_role_aliases(self, ops: List[LogicalOperator]) -> List[LogicalOperator]:
        alias_by_join_side = self._role_alias_assignments(ops)
        if len(alias_by_join_side) == 0:
            return ops

        out: List[LogicalOperator] = []
        available_aliases: Dict[str, List[str]] = defaultdict(list)
        last_alias: Dict[str, str] = {}

        def _rewrite_col(ref: str, mode: str = "single") -> List[str]:
            if not isinstance(ref, str) or "." not in ref:
                return [ref] if isinstance(ref, str) and len(ref.strip()) > 0 else []
            table_name, col_name = ref.split(".", 1)
            key = table_name.strip().lower()
            aliases = available_aliases.get(key, [])
            if len(aliases) == 0:
                return [ref.strip()]
            if mode == "all":
                return [f"{a}.{col_name.strip()}" for a in aliases]
            chosen = last_alias.get(key, aliases[-1])
            return [f"{chosen}.{col_name.strip()}"]

        for idx, op in enumerate(list(ops or [])):
            op_type = str(getattr(op, "type", ""))
            if op_type == "Join":
                refs = getattr(op, "join_columns", []) or []
                new_op = JoinOp(req=str(getattr(op, "req", "")), join_columns=refs)
                if isinstance(refs, list) and len(refs) == 2:
                    left_t, _ = self._join_ref_parts(refs[0])
                    right_t, _ = self._join_ref_parts(refs[1])
                    left_alias = alias_by_join_side.get((idx, left_t.lower()))
                    right_alias = alias_by_join_side.get((idx, right_t.lower()))
                    if isinstance(left_alias, str) and len(left_alias) > 0:
                        setattr(new_op, "left_alias", left_alias)
                        available_aliases[left_t.lower()].append(left_alias)
                        last_alias[left_t.lower()] = left_alias
                    elif len(left_t) > 0 and left_t.lower() not in available_aliases:
                        available_aliases[left_t.lower()].append(left_t)
                    if isinstance(right_alias, str) and len(right_alias) > 0:
                        setattr(new_op, "right_alias", right_alias)
                        available_aliases[right_t.lower()].append(right_alias)
                        last_alias[right_t.lower()] = right_alias
                    elif len(right_t) > 0 and right_t.lower() not in available_aliases:
                        available_aliases[right_t.lower()].append(right_t)
                out.append(new_op)
                continue

            if op_type == "Normalize":
                cols = getattr(op, "cols", []) or []
                if len(cols) == 0:
                    continue
                new_cols = _rewrite_col(str(cols[0]), mode="single")
                for c in new_cols:
                    out.append(NormalizeOp(req=str(getattr(op, "req", "")).replace(str(cols[0]), c), col=c))
                continue

            if op_type == "Filter":
                new_cols: List[str] = []
                for c in getattr(op, "cols", []) or []:
                    for rc in _rewrite_col(str(c), mode="all"):
                        if rc not in new_cols:
                            new_cols.append(rc)
                out.append(FilterOp(req=str(getattr(op, "req", "")), cols=new_cols))
                continue

            if op_type == "Augment":
                new_cols = []
                for c in getattr(op, "cols", []) or []:
                    for rc in _rewrite_col(str(c), mode="all"):
                        if rc not in new_cols:
                            new_cols.append(rc)
                new_op = AugmentOp(req=str(getattr(op, "req", "")), cols=new_cols)
                new_col = getattr(op, "new_column", None)
                if isinstance(new_col, str) and len(new_col.strip()) > 0:
                    setattr(new_op, "new_column", new_col.strip())
                out.append(new_op)
                continue

            out.append(op)

        return out

    def _join_output_prefixes(self, op: LogicalOperator) -> Tuple[str, str]:
        refs = getattr(op, "join_columns", []) or []
        if not isinstance(refs, list) or len(refs) != 2:
            return "", ""
        left_t, _ = self._join_ref_parts(refs[0])
        right_t, _ = self._join_ref_parts(refs[1])
        left_alias = str(getattr(op, "left_alias", "") or "").strip()
        right_alias = str(getattr(op, "right_alias", "") or "").strip()
        left_prefix = left_alias if len(left_alias) > 0 else left_t
        right_prefix = right_alias if len(right_alias) > 0 else right_t
        return left_prefix.strip(), right_prefix.strip()

    def _rewrite_cols_for_dropped_join(
        self,
        refs: List[str],
        loaded_by_table: Dict[str, str],
    ) -> Dict[str, str]:
        rewrites: Dict[str, str] = {}
        for ref in refs or []:
            table_name, col_name = self._join_ref_parts(ref)
            if len(table_name) == 0 or len(col_name) == 0:
                continue
            loaded_prefix = loaded_by_table.get(table_name.lower(), "")
            if len(loaded_prefix) == 0 or loaded_prefix == table_name:
                continue
            rewrites[f"{table_name}.{col_name}"] = f"{loaded_prefix}.{col_name}"
        return rewrites

    def _drop_nonintroducing_joins(self, ops: List[LogicalOperator]) -> List[LogicalOperator]:
        loaded_prefixes: Set[str] = set()
        loaded_by_table: Dict[str, str] = {}
        pending_rewrites: Dict[str, str] = {}
        out: List[LogicalOperator] = []

        def _rewrite_ref(ref: str) -> str:
            return pending_rewrites.get(str(ref), str(ref))

        for op in list(ops or []):
            op_type = str(getattr(op, "type", ""))
            if op_type != "Join":
                if len(pending_rewrites) == 0:
                    out.append(op)
                    continue
                if op_type == "Normalize":
                    cols = [_rewrite_ref(str(c)) for c in (getattr(op, "cols", []) or [])]
                    if len(cols) > 0:
                        out.append(NormalizeOp(req=str(getattr(op, "req", "")), col=cols[0]))
                    continue
                if op_type == "Filter":
                    cols = []
                    for c in getattr(op, "cols", []) or []:
                        rc = _rewrite_ref(str(c))
                        if rc not in cols:
                            cols.append(rc)
                    out.append(FilterOp(req=str(getattr(op, "req", "")), cols=cols))
                    continue
                if op_type == "Augment":
                    cols = []
                    for c in getattr(op, "cols", []) or []:
                        rc = _rewrite_ref(str(c))
                        if rc not in cols:
                            cols.append(rc)
                    new_op = AugmentOp(req=str(getattr(op, "req", "")), cols=cols)
                    new_col = getattr(op, "new_column", None)
                    if isinstance(new_col, str) and len(new_col.strip()) > 0:
                        setattr(new_op, "new_column", new_col.strip())
                    out.append(new_op)
                    continue
                out.append(op)
                continue

            left_prefix, right_prefix = self._join_output_prefixes(op)
            prefixes = [p for p in [left_prefix, right_prefix] if len(p) > 0]
            introduces = any(p.lower() not in loaded_prefixes for p in prefixes)
            if not introduces:
                refs = getattr(op, "join_columns", []) or []
                if isinstance(refs, list):
                    pending_rewrites.update(self._rewrite_cols_for_dropped_join(refs, loaded_by_table))
                continue

            out.append(op)
            refs = getattr(op, "join_columns", []) or []
            tables = []
            if isinstance(refs, list) and len(refs) == 2:
                tables = [self._join_ref_parts(refs[0])[0], self._join_ref_parts(refs[1])[0]]
            for table_name, prefix in zip(tables, prefixes):
                if len(prefix) == 0:
                    continue
                loaded_prefixes.add(prefix.lower())
                if len(table_name) > 0 and table_name.lower() not in loaded_by_table:
                    loaded_by_table[table_name.lower()] = prefix
        return out

    def _has_unavailable_multitable_refs(self, ops: List[LogicalOperator]) -> bool:
        available_prefixes: Set[str] = set()
        seen_join = False

        def _col_prefixes(cols: Any) -> List[str]:
            if not isinstance(cols, list):
                return []
            prefixes: List[str] = []
            for c in cols:
                if not isinstance(c, str):
                    continue
                cc = c.strip()
                if "." not in cc:
                    continue
                prefix, _ = cc.split(".", 1)
                prefix = prefix.strip().lower()
                if len(prefix) > 0:
                    prefixes.append(prefix)
            return prefixes

        for op in list(ops or []):
            op_type = str(getattr(op, "type", ""))
            if op_type == "Join":
                seen_join = True
                for prefix in self._join_output_prefixes(op):
                    p = str(prefix).strip().lower()
                    if len(p) > 0:
                        available_prefixes.add(p)
                continue

            refs = _col_prefixes(getattr(op, "cols", []) or [])
            if not seen_join:
                if len(set(refs)) > 1:
                    return True
                continue
            for prefix in refs:
                if prefix not in available_prefixes:
                    return True

        return False

    def _repair_join_refs_to_unique_fk(
        self,
        data: TQAData,
        join_refs: List[str],
        table_columns: Dict[str, List[str]],
    ) -> List[str]:
        if not isinstance(join_refs, list) or len(join_refs) != 2:
            return join_refs
        if not all(isinstance(x, str) and "." in x for x in join_refs):
            return join_refs
        left_t, _ = self._join_ref_parts(join_refs[0])
        right_t, _ = self._join_ref_parts(join_refs[1])
        left_t = self._resolve_table_name(left_t, table_columns)
        right_t = self._resolve_table_name(right_t, table_columns)
        if len(left_t) == 0 or len(right_t) == 0 or left_t.lower() == right_t.lower():
            return join_refs

        fk_hints = getattr(data, "foreign_keys", None)
        if not isinstance(fk_hints, list) or len(fk_hints) == 0:
            return join_refs
        fk_pair = self._find_unique_fk_between_tables(left_t, right_t, fk_hints, table_columns)
        if fk_pair is None:
            return join_refs
        left_col, right_col = str(fk_pair[0]).strip(), str(fk_pair[1]).strip()
        if len(left_col) == 0 or len(right_col) == 0:
            return join_refs
        return [f"{left_t}.{left_col}", f"{right_t}.{right_col}"]

    def _repair_join_refs_to_inferred_fk(
        self,
        data: TQAData,
        join_refs: List[str],
        table_columns: Dict[str, List[str]],
    ) -> List[str]:
        if not isinstance(join_refs, list) or len(join_refs) != 2:
            return join_refs
        if not all(isinstance(x, str) and "." in x for x in join_refs):
            return join_refs
        left_t, _left_c = self._join_ref_parts(join_refs[0])
        right_t, _right_c = self._join_ref_parts(join_refs[1])
        left_t = self._resolve_table_name(left_t, table_columns)
        right_t = self._resolve_table_name(right_t, table_columns)
        if len(left_t) == 0 or len(right_t) == 0 or left_t.lower() == right_t.lower():
            return join_refs

        fk_hints = getattr(data, "foreign_keys", None)
        if not isinstance(fk_hints, list):
            fk_hints = []
        fk_pair = self._find_unique_fk_between_tables(left_t, right_t, fk_hints, table_columns)
        if fk_pair is None:
            return join_refs
        left_col, right_col = str(fk_pair[0]).strip(), str(fk_pair[1]).strip()
        if len(left_col) == 0 or len(right_col) == 0:
            return join_refs
        return [f"{left_t}.{left_col}", f"{right_t}.{right_col}"]

    def _is_direct_fk_join_refs(
        self,
        data: TQAData,
        join_refs: List[str],
        table_columns: Dict[str, List[str]],
    ) -> bool:
        if not isinstance(join_refs, list) or len(join_refs) != 2:
            return False
        if not all(isinstance(x, str) and "." in x for x in join_refs):
            return False
        fk_hints = getattr(data, "foreign_keys", None)
        if not isinstance(fk_hints, list) or len(fk_hints) == 0:
            return True

        left_t, left_c = self._join_ref_parts(join_refs[0])
        right_t, right_c = self._join_ref_parts(join_refs[1])
        left_t = self._resolve_table_name(left_t, table_columns)
        right_t = self._resolve_table_name(right_t, table_columns)
        left_c = str(left_c).strip()
        right_c = str(right_c).strip()
        if len(left_t) == 0 or len(right_t) == 0 or len(left_c) == 0 or len(right_c) == 0:
            return False

        for lc, rc in self._candidate_join_edges_between_tables(left_t, right_t, fk_hints, table_columns):
            if (
                lc.lower() == left_c.lower()
                and rc.lower() == right_c.lower()
            ):
                return True
            if (
                lc.lower() == right_c.lower()
                and rc.lower() == left_c.lower()
            ):
                return True
        return False

    def _has_unaliased_repeated_loaded_join_table(self, ops: List[LogicalOperator]) -> bool:
        current_tables: Set[str] = set()
        loaded_counts: Dict[str, int] = defaultdict(int)

        for op in list(ops or []):
            if str(getattr(op, "type", "")) != "Join":
                continue
            join_cols = getattr(op, "join_columns", []) or []
            if not isinstance(join_cols, list):
                continue
            table_order: List[str] = []
            for raw in join_cols:
                if not isinstance(raw, str) or "." not in raw:
                    continue
                table_name = raw.split(".", 1)[0].strip().lower()
                if len(table_name) == 0 or table_name in table_order:
                    continue
                table_order.append(table_name)
            if len(table_order) != 2:
                continue

            left_table, right_table = table_order
            if left_table in current_tables:
                newly_loaded = [right_table]
            elif right_table in current_tables:
                newly_loaded = [left_table]
            else:
                newly_loaded = [left_table, right_table]

            for table_name in newly_loaded:
                loaded_counts[table_name] += 1
                if loaded_counts[table_name] > 1:
                    # The current physical join layer has no table alias support.
                    # Loading the same table a second time makes columns like
                    # colour.colour become pandas-suffixed (_x/_y), while logical
                    # downstream ops still refer to the unsuffixed name.
                    return True

            for table_name in table_order:
                current_tables.add(table_name)
        return False

    def _has_redundant_join_graph(self, sketch: Dict[str, Any]) -> bool:
        op_ins = sketch.get("operator_instructions", [])
        if not isinstance(op_ins, list):
            return False

        seen_edges: Set[Tuple[str, str]] = set()

        for ins in op_ins:
            if not isinstance(ins, dict):
                continue
            if self._normalize_op_name(ins.get("op", "")) != "Join":
                continue
            join_cols = ins.get("join_columns", [])
            if not isinstance(join_cols, list) or len(join_cols) != 2:
                continue
            refs = [str(jc).strip().lower() for jc in join_cols if isinstance(jc, str)]
            if len(refs) != 2 or "." not in refs[0] or "." not in refs[1]:
                continue

            edge = tuple(sorted(refs))
            if edge in seen_edges:
                return True
            seen_edges.add(edge)
        return False

    def _has_invalid_augment_target(self, sketch: Dict[str, Any], table_cols: Set[str]) -> bool:
        op_ins = sketch.get("operator_instructions", [])
        if not isinstance(op_ins, list):
            return False

        for ins in op_ins:
            if not isinstance(ins, dict):
                continue
            op_type = self._normalize_op_name(ins.get("op", ""))
            if op_type != "Augment":
                continue
            target_col = ins.get("target_column", None)
            if not isinstance(target_col, str):
                continue
            if target_col.strip().lower() in table_cols:
                return True
        return False

    def _has_unresolved_input_columns(self, sketch: Dict[str, Any], table_cols: Set[str]) -> bool:
        op_ins = sketch.get("operator_instructions", [])
        if not isinstance(op_ins, list):
            return False

        produced_cols: Set[str] = set()
        for ins in op_ins:
            if not isinstance(ins, dict):
                continue
            op_type = self._normalize_op_name(ins.get("op", ""))

            if op_type == "Normalize":
                raw_cols = []
                raw_col = ins.get("column", None)
                if isinstance(raw_col, str):
                    raw_cols.append(raw_col)
                raw_col_list = ins.get("columns", [])
                if isinstance(raw_col_list, list):
                    raw_cols.extend([c for c in raw_col_list if isinstance(c, str)])
                for raw_col in raw_cols:
                    if raw_col.strip().lower() not in table_cols:
                        return True
                continue

            if op_type == "Filter":
                keep_cols = ins.get("columns", [])
                if not isinstance(keep_cols, list):
                    continue
                for c in keep_cols:
                    if not isinstance(c, str):
                        continue
                    key = c.strip().lower()
                    if key not in table_cols and key not in produced_cols:
                        return True
                continue

            if op_type == "Augment":
                src_cols = ins.get("source_columns", [])
                if not isinstance(src_cols, list):
                    src_cols = ins.get("columns", [])
                if not isinstance(src_cols, list):
                    continue
                for c in src_cols:
                    if not isinstance(c, str):
                        continue
                    if c.strip().lower() not in table_cols:
                        return True
                target_col = ins.get("target_column", None)
                if isinstance(target_col, str) and len(target_col.strip()) > 0:
                    produced_cols.add(target_col.strip().lower())
                continue

            if op_type == "Join":
                join_cols = ins.get("join_columns", [])
                if not isinstance(join_cols, list) or len(join_cols) != 2:
                    return True
                join_tables: Set[str] = set()
                for jc in join_cols:
                    if not isinstance(jc, str):
                        return True
                    txt = jc.strip()
                    if len(txt) == 0 or txt.lower() not in table_cols:
                        return True
                    if "." not in txt:
                        return True
                    t, c = txt.split(".", 1)
                    if len(t.strip()) == 0 or len(c.strip()) == 0:
                        return True
                    join_tables.add(t.strip().lower())
                if len(join_tables) != 2:
                    return True
                continue
        return False

    def _extract_question_elements(self, sketches: List[Dict[str, Any]]) -> List[str]:
        # Extract entities/attributes from provided sketch list and deduplicate.
        # In prefilter scoring, this is called with [current_sketch].
        uniq: Dict[str, str] = {}
        for sketch in sketches:
            if not isinstance(sketch, dict):
                continue
            qg = sketch.get("question_grounding", {})
            if not isinstance(qg, dict):
                continue
            for key in ["entities", "attributes"]:
                vals = qg.get(key, [])
                if not isinstance(vals, list):
                    continue
                for v in vals:
                    if not isinstance(v, str):
                        continue
                    txt = v.strip()
                    if len(txt) == 0:
                        continue
                    norm = self._normalize_text(txt)
                    if len(norm) == 0:
                        continue
                    if norm not in uniq:
                        uniq[norm] = txt
        return list(uniq.values())

    def _normalize_evidence_value(self, raw_v: Any) -> str:
        v = str(raw_v).strip()
        if len(v) == 0:
            return ""
        lv = v.lower()
        if lv in {"nan", "none", "null", "[n.a.]", "n/a", "na"}:
            return ""
        return v

    def _all_distinct_values_for_qualified_column(self, data: TQAData, qcol: str) -> List[str]:
        if not isinstance(qcol, str):
            return []
        txt = qcol.strip()
        if len(txt) == 0 or "." not in txt:
            return []
        t, c = txt.split(".", 1)
        table = str(t).strip()
        col = str(c).strip()
        if len(table) == 0 or len(col) == 0:
            return []

        # 1) Try current working table directly.
        cur_tbl = getattr(data, "tbl", None)
        if cur_tbl is not None and len(getattr(cur_tbl, "columns", [])) > 0 and txt in cur_tbl.columns:
            seen = set()
            out: List[str] = []
            for raw_v in cur_tbl[txt].tolist():
                v = self._normalize_evidence_value(raw_v)
                if len(v) == 0:
                    continue
                k = v.lower()
                if k in seen:
                    continue
                seen.add(k)
                out.append(v)
            return out

        # 2) Fallback to DB full-column distinct scan.
        db_path = str(getattr(data, "db_path", "") or "").strip()
        if len(db_path) == 0:
            return []
        cache_key = (db_path, table.lower(), col.lower())
        if cache_key in self._coverage_value_cache:
            return self._coverage_value_cache[cache_key]

        safe_t = table.replace('"', '""')
        safe_c = col.replace('"', '""')
        query = f'SELECT DISTINCT "{safe_c}" AS v FROM "{safe_t}"'
        conn = _connect_readonly_sqlite(db_path)
        try:
            df = pd.read_sql_query(query, conn)
        except Exception:
            conn.close()
            self._coverage_value_cache[cache_key] = []
            return []
        finally:
            try:
                conn.close()
            except Exception:
                pass

        vals: List[str] = []
        seen = set()
        if "v" in df.columns:
            series_vals = df["v"].tolist()
        else:
            series_vals = df.iloc[:, 0].tolist() if len(df.columns) > 0 else []
        for raw_v in series_vals:
            v = self._normalize_evidence_value(raw_v)
            if len(v) == 0:
                continue
            k = v.lower()
            if k in seen:
                continue
            seen.add(k)
            vals.append(v)
        self._coverage_value_cache[cache_key] = vals
        return vals

    def _sample_values_for_qualified_column(self, data: TQAData, qcol: str, limit: int = 500) -> List[str]:
        if not isinstance(qcol, str):
            return []
        txt = qcol.strip()
        if len(txt) == 0:
            return []

        cur_tbl = getattr(data, "tbl", None)
        if cur_tbl is not None and len(getattr(cur_tbl, "columns", [])) > 0 and txt in cur_tbl.columns:
            raw_vals = cur_tbl[txt].tolist()
        else:
            if "." not in txt:
                return []
            table, col = txt.split(".", 1)
            table = table.strip()
            col = col.strip()
            db_path = str(getattr(data, "db_path", "") or "").strip()
            if len(table) == 0 or len(col) == 0 or len(db_path) == 0:
                return []
            safe_t = table.replace('"', '""')
            safe_c = col.replace('"', '""')
            query = f'SELECT "{safe_c}" AS v FROM "{safe_t}" WHERE "{safe_c}" IS NOT NULL LIMIT {int(limit)}'
            conn = _connect_readonly_sqlite(db_path)
            try:
                df = pd.read_sql_query(query, conn)
                raw_vals = df["v"].tolist() if "v" in df.columns else []
            except Exception:
                return []
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

        vals: List[str] = []
        for raw_v in raw_vals:
            v = self._normalize_evidence_value(raw_v)
            if len(v) == 0:
                continue
            vals.append(v)
            if len(vals) >= int(limit):
                break
        return vals

    def _value_format_signature(self, value: Any) -> str:
        s = str(value).strip()
        if len(s) == 0:
            return "null"
        if s.lower() in {"nan", "none", "null", "[n.a.]", "n/a", "na"}:
            return "null"

        # Numeric surface formats: keep punctuation and unit/currency cues.
        num = s.strip()
        prefix = "currency" if re.match(r"^[\$£€¥]", num) else ""
        if prefix:
            num = num[1:].strip()
        suffix = ""
        if num.endswith("%"):
            suffix = "percent"
            num = num[:-1].strip()
        elif re.search(r"\s*[A-Za-z]+$", num):
            suffix = "unit"
            num = re.sub(r"\s*[A-Za-z]+$", "", num).strip()
        bare = num.replace(",", "")
        if re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", bare):
            comma = "comma" if "," in num else "plain"
            kind = "decimal" if "." in bare else ("scientific" if "e" in bare.lower() else "integer")
            parts = [p for p in ["number", prefix, comma, kind, suffix] if len(p) > 0]
            return ":".join(parts)

        # Date/time surface formats: replace digits/letters but preserve separators.
        date_like = pd.to_datetime(pd.Series([s]), errors="coerce", infer_datetime_format=True).iloc[0]
        if not pd.isna(date_like):
            pattern = re.sub(r"\d", "9", s)
            pattern = re.sub(r"[A-Za-z]+", "A", pattern)
            return f"date:{pattern}"

        # Text surface formats.  This catches abbreviation/full-name mixtures
        # without hard-coding domains such as countries.
        words = re.findall(r"[A-Za-z]+", s)
        if len(words) == 0:
            return "text:nonalpha"
        if s.upper() == s and any(ch.isalpha() for ch in s):
            case = "upper"
        elif s.lower() == s and any(ch.isalpha() for ch in s):
            case = "lower"
        elif s.istitle():
            case = "title"
        else:
            case = "mixed"
        avg_len = sum(len(w) for w in words) / max(1, len(words))
        len_bucket = "abbr" if avg_len <= 3.0 else "full"
        punct = "punct" if re.search(r"[-_/.,&]", s) else "plain"
        return f"text:{case}:{len_bucket}:{punct}"

    def _is_format_uniform(self, values: List[str], threshold: float = 0.9) -> bool:
        sigs = [self._value_format_signature(v) for v in values]
        sigs = [s for s in sigs if s != "null"]
        if len(sigs) == 0:
            return True
        counts = Counter(sigs)
        return (max(counts.values()) / float(len(sigs))) >= float(threshold)

    def _is_categorical_for_normalize(self, values: List[str]) -> bool:
        vals = [str(v).strip().lower() for v in values if len(str(v).strip()) > 0]
        if len(vals) == 0:
            return True
        uniq = set(vals)
        if uniq.issubset({"0", "1", "true", "false", "yes", "no", "+", "-", "m", "f"}):
            return True

        # Treat repeated closed-set labels as categorical only when their surface
        # format is already uniform.  If formats are mixed (e.g., abbreviations
        # and full names), Normalize can still be useful.
        unique_ratio = len(uniq) / float(len(vals))
        avg_len = sum(len(v) for v in vals) / float(len(vals))
        return len(uniq) <= 30 and unique_ratio <= 0.2 and avg_len <= 40 and self._is_format_uniform(vals)

    def _should_skip_normalize_column(self, data: TQAData, qcol: str) -> bool:
        vals = self._sample_values_for_qualified_column(data, qcol, limit=500)
        if len(vals) == 0:
            return True
        if self._is_categorical_for_normalize(vals):
            return True
        return self._is_format_uniform(vals)

    def _extract_sketch_evidence(self, data: TQAData, sketch: Dict[str, Any]) -> Set[str]:
        # E(S_i): schema/value evidence referenced by this sketch's operator instructions.
        ev: Set[str] = set()
        op_ins = sketch.get("operator_instructions", [])
        if not isinstance(op_ins, list):
            return ev

        table_columns = getattr(data, "table_columns", {}) or {}
        if not isinstance(table_columns, dict):
            table_columns = {}
        is_multitable = TASK_TYPE == "birdqa" and len(table_columns) > 0

        all_cols = list(getattr(getattr(data, "tbl", None), "columns", []))
        lc_to_org = {str(c).strip().lower(): str(c) for c in all_cols}
        ref_current_cols: Set[str] = set()
        ref_qcols: Set[str] = set()

        def _add_text(v: Any):
            if not isinstance(v, str):
                return
            txt = v.strip()
            if len(txt) > 0:
                ev.add(txt)

        def _add_col_ref(raw: Any, table_hint: Any = None):
            if not isinstance(raw, str):
                return
            txt = raw.strip()
            if len(txt) == 0:
                return
            ev.add(txt)

            k = txt.lower()
            if k in lc_to_org:
                ref_current_cols.add(lc_to_org[k])

            resolved = ""
            if is_multitable:
                resolved = self._resolve_multi_table_column_ref(txt, table_hint, table_columns)
            elif "." in txt:
                resolved = txt
            elif k in lc_to_org:
                resolved = lc_to_org[k]

            if len(resolved) > 0:
                ev.add(resolved)
                ref_qcols.add(resolved)
                rk = resolved.lower()
                if rk in lc_to_org:
                    ref_current_cols.add(lc_to_org[rk])

        for ins in op_ins:
            if not isinstance(ins, dict):
                continue
            op_type = self._normalize_op_name(ins.get("op", ""))
            _add_text(ins.get("requirement", None))

            if op_type == "Filter":
                vals = ins.get("columns", [])
                if isinstance(vals, list):
                    for v in vals:
                        _add_col_ref(v)
                continue

            if op_type == "Normalize":
                _add_col_ref(ins.get("column", None), table_hint=ins.get("table", None))
                continue

            if op_type == "Augment":
                vals = ins.get("source_columns", [])
                if isinstance(vals, list):
                    for v in vals:
                        _add_col_ref(v)
                _add_text(ins.get("target_column", None))
                continue

            if op_type == "Join":
                vals = ins.get("join_columns", [])
                if isinstance(vals, list):
                    for v in vals:
                        _add_col_ref(v)
                continue

            # Generic fallback for any unknown instruction shape.
            for key in ["column", "target_column", "left_table", "right_table", "left_on", "right_on"]:
                _add_text(ins.get(key, None))
            for key in ["columns", "source_columns", "join_columns"]:
                vals = ins.get(key, [])
                if isinstance(vals, list):
                    for v in vals:
                        _add_col_ref(v)

        # Add all distinct values for referenced columns.
        # 1) current working table columns
        for col in sorted(ref_current_cols):
            try:
                vals = data.tbl[col].tolist()
            except Exception:
                continue
            seen = set()
            for raw_v in vals:
                v = self._normalize_evidence_value(raw_v)
                if len(v) == 0:
                    continue
                vk = v.lower()
                if vk in seen:
                    continue
                seen.add(vk)
                ev.add(v)

        # 2) referenced qualified columns possibly outside current data.tbl
        for qcol in sorted(ref_qcols):
            vals = self._all_distinct_values_for_qualified_column(data, qcol)
            for v in vals:
                ev.add(v)

        return ev

    def _normalize_text(self, text: str) -> str:
        x = str(text).strip()
        if len(x) == 0:
            return ""
        # Split camelCase / PascalCase and alpha-digit boundaries so
        # tokens like fastestLapTime can match "fastest lap time".
        x = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", x)
        x = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", x)
        x = re.sub(r"([a-zA-Z])([0-9])", r"\1 \2", x)
        x = re.sub(r"([0-9])([a-zA-Z])", r"\1 \2", x)
        x = x.lower()
        # Keep alphanumerics and spaces only for lexical matching.
        x = re.sub(r"[^a-z0-9]+", " ", x)
        x = re.sub(r"\s+", " ", x).strip()
        return x

    def _lexical_match(self, e: str, evidence: str) -> float:
        # Match(e, E(S_i)) uses lexical-unit overlap:
        # |Lex(e) ∩ Lex(e')| / |Lex(e)|
        lex_e = self._lex_units(e)
        lex_s = self._lex_units(evidence)
        if len(lex_e) == 0 or len(lex_s) == 0:
            return 0.0
        inter = lex_e.intersection(lex_s)
        return float(len(inter)) / float(len(lex_e))

    def _lex_units(self, text: str) -> Set[str]:
        norm = self._normalize_text(text)
        if len(norm) == 0:
            return set()
        return set([t for t in norm.split(" ") if len(t) > 0])

    def _coverage_score(self, question_elements: List[str], sketch_evidence: Set[str]) -> float:
        if len(question_elements) == 0:
            return 0.0
        if len(sketch_evidence) == 0:
            return 0.0
        score_sum = 0.0
        ev_list = list(sketch_evidence)
        for e in question_elements:
            best = 0.0
            for s in ev_list:
                best = max(best, self._lexical_match(e, s))
                if best >= 1.0:
                    break
            score_sum += best
        return float(score_sum) / float(len(question_elements))

    def _construct_plan_from_sketch(self, data: TQAData, sketch: Dict[str, Any]) -> List[LogicalOperator]:
        table_columns = getattr(data, "table_columns", None)
        if TASK_TYPE == "birdqa" and isinstance(table_columns, dict) and len(table_columns) > 0:
            blueprints = self._build_operator_blueprints_multi_table_qa(data, sketch)
        else:
            blueprints = self._build_operator_blueprints_single_table_qa(data, sketch)
        blueprints = self._prefilter_blueprints(data, blueprints)
        ordered = self._dependency_order(blueprints)
        ordered = self._retain_augment_columns_for_filters(ordered)
        ordered = self._merge_consecutive_filters(ordered)
        ops = self._blueprints_to_ops(ordered)
        ops = self._stabilize_filter_ops(data, ops, sketch=sketch)
        return ops

    def _stabilize_filter_ops(self, data: TQAData, ops: List[LogicalOperator], sketch: Dict[str, Any] = None) -> List[LogicalOperator]:
        if data is None or getattr(data, "tbl", None) is None:
            return ops
        all_cols = list(data.tbl.columns.tolist())
        if len(all_cols) == 0:
            return ops
        original_col_set = set(all_cols)
        produced_cols: List[str] = []
        table_columns = getattr(data, "table_columns", None)
        is_multitable = TASK_TYPE == "birdqa" and isinstance(table_columns, dict) and len(table_columns) > 0

        question = str(getattr(data, "question", "") or "")
        related_cols = self._question_related_columns(question, all_cols)
        # Also preserve columns implied by question_grounding.attributes.
        grounding_related_cols: List[str] = []
        if isinstance(sketch, dict):
            qg = sketch.get("question_grounding", {})
            if isinstance(qg, dict):
                attrs = qg.get("attributes", [])
                if isinstance(attrs, list):
                    attr_text = " ".join([str(a).strip() for a in attrs if isinstance(a, str) and len(a.strip()) > 0])
                    if len(attr_text) > 0:
                        grounding_related_cols = self._question_related_columns(attr_text, all_cols)
        for c in grounding_related_cols:
            if c not in related_cols:
                related_cols.append(c)
        related_set = set(related_cols)
        if len(related_set) == 0 and not is_multitable:
            return ops

        # Hard constraint: a Filter must keep columns required by Normalize/Augment
        # in the same plan, otherwise downstream execution may lose derived signals.
        required_cols_for_pipeline: List[str] = []

        def _append_required(col_name: Any):
            if not isinstance(col_name, str):
                return
            c = col_name.strip()
            if len(c) == 0:
                return
            if not is_multitable and c not in original_col_set:
                return
            if c not in required_cols_for_pipeline:
                required_cols_for_pipeline.append(c)

        for op in ops:
            op_type = str(getattr(op, "type", ""))
            if op_type == "Normalize":
                for c in getattr(op, "cols", []):
                    _append_required(c)
            if op_type == "Augment":
                for c in getattr(op, "cols", []):
                    _append_required(c)
                new_col = str(getattr(op, "new_column", "")).strip()
                if len(new_col) > 0:
                    if new_col not in produced_cols:
                        produced_cols.append(new_col)
                    if new_col not in required_cols_for_pipeline:
                        required_cols_for_pipeline.append(new_col)
            if is_multitable and op_type == "Join":
                for c in getattr(op, "join_columns", []):
                    _append_required(c)
        available_cols = set(all_cols).union(set(produced_cols))

        def _uniq(seq):
            out = []
            seen = set()
            for x in seq:
                if x in seen:
                    continue
                seen.add(x)
                out.append(x)
            return out

        for op in ops:
            if str(getattr(op, "type", "")) != "Filter":
                continue
            if is_multitable:
                keep = [str(c).strip() for c in getattr(op, "cols", []) if isinstance(c, str) and len(str(c).strip()) > 0]
            else:
                keep = [c for c in getattr(op, "cols", []) if c in available_cols]
            keep = _uniq(keep)

            # Always keep columns that are required by preceding/following quality ops.
            for c in required_cols_for_pipeline:
                if c not in keep:
                    keep.append(c)
            if len(keep) > 0:
                op.cols = keep
                keep_text = ", ".join([f'"{c}"' for c in keep])
                op.req = f'keep only columns [{keep_text}]'

        return ops

    def _question_related_columns(self, question: str, all_cols: List[str]) -> List[str]:
        q_norm = self._normalize_text(question)
        if len(q_norm) == 0:
            return []
        q_tokens = [t for t in q_norm.split(" ") if len(t) > 0]
        stop = {
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "is",
            "of", "on", "or", "the", "to", "was", "were", "what", "when", "where", "which", "who",
            "with", "all", "any", "only", "same", "than", "then",
        }
        q_tokens = [t for t in q_tokens if t not in stop and (len(t) >= 3 or t.isdigit())]
        if len(q_tokens) == 0:
            return []

        scored = []
        for col in all_cols:
            c_norm = self._normalize_text(str(col))
            if len(c_norm) == 0:
                continue
            c_tokens = [t for t in c_norm.split(" ") if len(t) > 0]
            overlap = len(set(c_tokens).intersection(set(q_tokens)))
            if overlap <= 0:
                continue
            scored.append((overlap, str(col)))

        scored.sort(key=lambda x: (-x[0], x[1]))
        return [c for _, c in scored]

    def _prefilter_blueprints(self, data: TQAData, blueprints: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for b in blueprints:
            if not isinstance(b, dict):
                continue
            if self._is_invalid_augment_blueprint(data, b):
                continue
            out.append(b)
        return out

    def _is_invalid_augment_blueprint(self, data: TQAData, blueprint: Dict[str, Any]) -> bool:
        if blueprint.get("type", "") != "Augment":
            return False

        cols = blueprint.get("columns", [])
        target = str(blueprint.get("new_column", "")).strip().lower()
        req = str(blueprint.get("requirement", "")).strip().lower()
        q = str(getattr(data, "question", "")).strip().lower()
        if not isinstance(cols, list):
            return False

        def _tokens(text: str) -> Set[str]:
            norm = self._normalize_text(text)
            if len(norm) == 0:
                return set()
            return set([t for t in norm.split(" ") if len(t) > 0])

        # Block common false-positive augments like:
        # derive "total_x" from single source column ["x"].
        agg_terms = {"total", "sum", "avg", "average", "count", "min", "max", "median"}
        agg_alias = {"minimum": "min", "maximum": "max"}
        target_tokens = _tokens(target)
        req_tokens = _tokens(req)
        q_tokens = _tokens(q)
        has_agg_signal = len((target_tokens.union(req_tokens)).intersection(agg_terms)) > 0
        normalized_q_tokens = set([agg_alias.get(t, t) for t in q_tokens])
        asks_aggregate_answer = len(normalized_q_tokens.intersection(agg_terms)) > 0
        if len(cols) <= 1 and has_agg_signal and asks_aggregate_answer:
            return True
        return False

    def _retain_augment_columns_for_filters(self, blueprints: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if len(blueprints) <= 1:
            return blueprints

        required_cols_before_filter: Set[str] = set()
        updated: List[Dict[str, Any]] = []

        for b in blueprints:
            if not isinstance(b, dict):
                updated.append(b)
                continue

            typ = b.get("type", "")
            if typ == "Augment":
                src_cols = b.get("columns", [])
                if isinstance(src_cols, list):
                    for c in src_cols:
                        if isinstance(c, str):
                            cc = c.strip()
                            if len(cc) > 0:
                                required_cols_before_filter.add(cc)
                new_col = b.get("new_column", "")
                if isinstance(new_col, str):
                    new_col = new_col.strip()
                    if len(new_col) > 0:
                        required_cols_before_filter.add(new_col)
                updated.append(b)
                continue

            if typ == "Normalize":
                n_cols = b.get("columns", [])
                if isinstance(n_cols, list):
                    for c in n_cols:
                        if isinstance(c, str):
                            cc = c.strip()
                            if len(cc) > 0:
                                required_cols_before_filter.add(cc)
                updated.append(b)
                continue

            if typ == "Filter" and len(required_cols_before_filter) > 0:
                cols = b.get("columns", [])
                if isinstance(cols, list):
                    keep_set = set([c for c in cols if isinstance(c, str)])
                    merged = list(cols)
                    for c in required_cols_before_filter:
                        if c not in keep_set:
                            merged.append(c)
                    b = dict(b)
                    b["columns"] = merged
            updated.append(b)

        return updated

    def _merge_consecutive_filters(self, blueprints: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if len(blueprints) <= 1:
            return blueprints

        merged: List[Dict[str, Any]] = []
        cur_filter = None

        def _norm_cols(cols):
            if not isinstance(cols, list):
                return []
            out = []
            for c in cols:
                if isinstance(c, str):
                    cc = c.strip()
                    if len(cc) > 0:
                        out.append(cc)
            return out

        def _ordered_union(a, b):
            out = []
            seen = set()
            for x in list(a) + list(b):
                if x in seen:
                    continue
                seen.add(x)
                out.append(x)
            return out

        def _flush():
            nonlocal cur_filter
            if cur_filter is not None:
                merged.append(cur_filter)
                cur_filter = None

        for b in blueprints:
            if not isinstance(b, dict):
                _flush()
                merged.append(b)
                continue

            if b.get("type", "") != "Filter":
                _flush()
                merged.append(b)
                continue

            b_cols = _norm_cols(b.get("columns", []))
            b_req = str(b.get("requirement", "")).strip()
            if len(b_cols) == 0:
                # Drop empty filters; they are non-informative and may cause failures downstream.
                continue

            if cur_filter is None:
                cur_filter = {"type": "Filter", "columns": b_cols, "requirement": b_req}
                continue

            cur_cols = _norm_cols(cur_filter.get("columns", []))
            # Merge all consecutive filters by union of kept columns.
            # This avoids losing columns needed by downstream filter steps.
            keep_cols = _ordered_union(cur_cols, b_cols)
            cur_filter["columns"] = keep_cols
            keep_text = ", ".join([f'"{c}"' for c in keep_cols])
            cur_filter["requirement"] = f'keep only columns [{keep_text}]'

        _flush()
        return merged

    def _build_operator_blueprints_single_table_qa(self, data: TQAData, sketch: Dict[str, Any]) -> List[Dict[str, Any]]:
        blueprints: List[Dict[str, Any]] = []
        all_cols = data.tbl.columns.tolist()
        table_columns = getattr(data, "table_columns", None)
        is_multitable = isinstance(table_columns, dict) and len(table_columns) > 0
        op_ins = sketch.get("operator_instructions", [])
        if not isinstance(op_ins, list):
            op_ins = []

        for ins in op_ins:
            if not isinstance(ins, dict):
                continue
            op_type = self._normalize_op_name(ins.get("op", ""))
            req = str(ins.get("requirement", "")).strip()

            if op_type == "Normalize":
                raw_col = ins.get("column", None)
                if not isinstance(raw_col, str):
                    continue
                cols = [raw_col.strip()] if is_multitable else self._resolve_columns([raw_col], all_cols)
                if len(cols) != 1:
                    continue
                if len(req) == 0:
                    req = f'normalize column "{cols[0]}"'
                blueprints.append(
                    {
                        "type": "Normalize",
                        "columns": [cols[0]],
                        "requirement": req,
                    }
                )
                continue

            if op_type == "Augment":
                raw_src = ins.get("source_columns", None)
                raw_tgt = ins.get("target_column", None)
                if not isinstance(raw_src, list) or not isinstance(raw_tgt, str):
                    continue
                source_cols = [c for c in raw_src if isinstance(c, str)]
                cols = [str(c).strip() for c in source_cols] if is_multitable else self._resolve_columns(source_cols, all_cols)
                if len(cols) == 0:
                    continue
                new_col = raw_tgt.strip()
                if len(new_col) == 0:
                    continue
                if len(req) == 0:
                    src_text = ", ".join([f'"{c}"' for c in cols])
                    req = f'derive "{new_col}" from source columns [{src_text}]'
                blueprints.append(
                    {
                        "type": "Augment",
                        "columns": cols,
                        "new_column": new_col,
                        "requirement": req,
                    }
                )
                continue

            if op_type == "Filter":
                keep_cols = ins.get("columns", [])
                if not isinstance(keep_cols, list):
                    continue
                cols = (
                    [str(c).strip() for c in keep_cols if isinstance(c, str)]
                    if is_multitable
                    else self._resolve_columns([c for c in keep_cols if isinstance(c, str)], all_cols)
                )
                if len(cols) == 0:
                    continue
                if len(req) == 0:
                    keep_text = ", ".join([f'"{c}"' for c in cols])
                    req = f'keep only columns [{keep_text}]'
                blueprints.append(
                    {
                        "type": "Filter",
                        "columns": cols,
                        "requirement": req,
                    }
                )

        return blueprints

    def _build_operator_blueprints_multi_table_qa(self, data: TQAData, sketch: Dict[str, Any]) -> List[Dict[str, Any]]:
        table_columns = getattr(data, "table_columns", None)
        if not isinstance(table_columns, dict) or len(table_columns) == 0:
            return self._build_operator_blueprints_single_table_qa(data, sketch)

        blueprints: List[Dict[str, Any]] = []
        op_ins = sketch.get("operator_instructions", [])
        if not isinstance(op_ins, list):
            op_ins = []

        def _uniq(vals: List[str]) -> List[str]:
            out = []
            seen = set()
            for v in vals:
                if not isinstance(v, str):
                    continue
                x = v.strip()
                if len(x) == 0:
                    continue
                k = x.lower()
                if k in seen:
                    continue
                seen.add(k)
                out.append(x)
            return out

        for ins in op_ins:
            if not isinstance(ins, dict):
                continue
            op_type = self._normalize_op_name(ins.get("op", ""))
            req = str(ins.get("requirement", "")).strip()

            if op_type == "Join":
                raw_join_cols = ins.get("join_columns", None)
                if not isinstance(raw_join_cols, list) or len(raw_join_cols) != 2:
                    continue

                join_cols: List[str] = []
                for raw_col in raw_join_cols:
                    if not isinstance(raw_col, str):
                        continue
                    col_ref = self._resolve_multi_table_column_ref(raw_col, None, table_columns)
                    if len(col_ref) > 0:
                        join_cols.append(col_ref)
                join_cols = _uniq(join_cols)
                if len(join_cols) != 2:
                    continue

                if "." not in join_cols[0] or "." not in join_cols[1]:
                    continue
                lt, lo = join_cols[0].split(".", 1)
                rt, ro = join_cols[1].split(".", 1)
                lt = lt.strip()
                lo = lo.strip()
                rt = rt.strip()
                ro = ro.strip()
                if len(lt) == 0 or len(rt) == 0 or len(lo) == 0 or len(ro) == 0:
                    continue
                if lt.lower() == rt.lower():
                    continue
                repaired_join_cols = self._repair_join_refs_to_unique_fk(
                    data,
                    [f"{lt}.{lo}", f"{rt}.{ro}"],
                    table_columns,
                )
                if (
                    isinstance(repaired_join_cols, list)
                    and len(repaired_join_cols) == 2
                    and "." in repaired_join_cols[0]
                    and "." in repaired_join_cols[1]
                ):
                    lt, lo = repaired_join_cols[0].split(".", 1)
                    rt, ro = repaired_join_cols[1].split(".", 1)
                    lt, lo, rt, ro = lt.strip(), lo.strip(), rt.strip(), ro.strip()
                    req = ""
                if not self._is_direct_fk_join_refs(
                    data,
                    [f"{lt}.{lo}", f"{rt}.{ro}"],
                    table_columns,
                ):
                    inferred_join_cols = self._repair_join_refs_to_inferred_fk(
                        data,
                        [f"{lt}.{lo}", f"{rt}.{ro}"],
                        table_columns,
                    )
                    if not self._is_direct_fk_join_refs(data, inferred_join_cols, table_columns):
                        continue
                    lt, lo = inferred_join_cols[0].split(".", 1)
                    rt, ro = inferred_join_cols[1].split(".", 1)
                    lt, lo, rt, ro = lt.strip(), lo.strip(), rt.strip(), ro.strip()
                    req = ""
                if len(req) == 0:
                    req = f'{lt} join {rt} using columns {lt}.{lo} and {rt}.{ro}'
                blueprints.append(
                    {
                        "type": "Join",
                        "columns": [f"{lt}.{lo}", f"{rt}.{ro}"],
                        "join_columns": [f"{lt}.{lo}", f"{rt}.{ro}"],
                        "tables": [lt, rt],
                        "requirement": req,
                    }
                )
                continue

            if op_type == "Normalize":
                raw_col = ins.get("column", None)
                if not isinstance(raw_col, str):
                    continue
                col_ref = self._resolve_multi_table_column_ref(raw_col, None, table_columns)
                if len(col_ref) == 0:
                    continue
                if len(req) == 0:
                    req = f'normalize column "{col_ref}"'
                blueprints.append({"type": "Normalize", "columns": [col_ref], "requirement": req})
                continue

            if op_type == "Augment":
                raw_src = ins.get("source_columns", None)
                raw_tgt = ins.get("target_column", None)
                if not isinstance(raw_src, list) or not isinstance(raw_tgt, str):
                    continue

                cols: List[str] = []
                for it in raw_src:
                    if isinstance(it, str):
                        col_ref = self._resolve_multi_table_column_ref(it, None, table_columns)
                    else:
                        col_ref = ""
                    if len(col_ref) > 0:
                        cols.append(col_ref)
                cols = _uniq(cols)
                if len(cols) == 0:
                    continue
                new_col = raw_tgt.strip()
                if len(new_col) == 0:
                    continue
                if len(req) == 0:
                    src_text = ", ".join([f'"{c}"' for c in cols])
                    req = f'derive "{new_col}" from source columns [{src_text}]'
                blueprints.append(
                    {
                        "type": "Augment",
                        "columns": cols,
                        "new_column": new_col,
                        "requirement": req,
                    }
                )
                continue

            if op_type == "Filter":
                keep_cols = ins.get("columns", [])
                if not isinstance(keep_cols, list):
                    continue

                cols = []
                for c in keep_cols:
                    if not isinstance(c, str):
                        continue
                    col_ref = self._resolve_multi_table_column_ref(c, None, table_columns)
                    if len(col_ref) > 0:
                        cols.append(col_ref)
                cols = _uniq(cols)
                if len(cols) == 0:
                    continue
                if len(req) == 0:
                    keep_text = ", ".join([f'"{c}"' for c in cols])
                    req = f'keep only columns [{keep_text}]'
                blueprints.append({"type": "Filter", "columns": cols, "requirement": req})
                continue

        blueprints = self._repair_join_blueprints_by_column_demand(
            data=data,
            blueprints=blueprints,
            table_columns=table_columns,
        )
        return blueprints

    def _normalize_op_name(self, raw: Any) -> str:
        x = str(raw).strip().lower()
        if x in {"augment", "derive"}:
            return "Augment"
        if x in {"normalize"}:
            return "Normalize"
        if x in {"filter"}:
            return "Filter"
        if x in {"join"}:
            return "Join"
        return ""

    def _resolve_table_name(self, table_or_data: Any, table_columns: Dict[str, List[str]] = None) -> str:
        """
        Backward-compatible table-name resolver.
        - Single-table call path: _resolve_table_name(data)
        - Multi-table call path: _resolve_table_name(table_name, table_columns)
        """
        # Single-table mode: preserve the original behavior used by schema sketching.
        if table_columns is None:
            data = table_or_data
            title = getattr(data, "title", None)
            if title is not None:
                name = str(title).strip()
                if len(name) > 0:
                    return name

            data_id = getattr(data, "id", None)
            if data_id is not None:
                name = str(data_id).strip()
                if len(name) > 0:
                    return name
            return "w"

        # Multi-table mode: resolve to canonical table name by case-insensitive match.
        table_name = table_or_data
        key = str(table_name).strip().lower()
        for t in table_columns.keys():
            if str(t).strip().lower() == key:
                return str(t)
        return str(table_name).strip()

    def _resolve_join_key(self, raw_key: str, table_name: str, table_columns: Dict[str, List[str]]) -> str:
        cols = table_columns.get(table_name, [])
        if not isinstance(cols, list):
            return str(raw_key).strip()
        key = str(raw_key).strip().lower()
        for c in cols:
            if str(c).strip().lower() == key:
                return str(c)
        # Keep unresolved token for downstream resolution.
        return str(raw_key).strip()

    def _resolve_multi_table_column_ref(self, raw_col: str, table_hint: Any, table_columns: Dict[str, List[str]]) -> str:
        col_text = str(raw_col).strip()
        if len(col_text) == 0:
            return ""

        parsed_table = ""
        parsed_col = col_text
        if "." in col_text:
            t, c = col_text.split(".", 1)
            if len(c.strip()) > 0:
                parsed_table = t.strip()
                parsed_col = c.strip()

        hint = str(table_hint).strip() if isinstance(table_hint, str) else ""
        table_name = parsed_table if len(parsed_table) > 0 else hint
        rt, rc = self._resolve_table_and_column_with_repair(parsed_col, table_name, table_columns)
        if len(rt) == 0 or len(rc) == 0:
            return ""
        return f"{rt}.{rc}"

    def _resolve_table_and_column_with_repair(
        self,
        raw_col: str,
        table_hint: str,
        table_columns: Dict[str, List[str]],
    ) -> Tuple[str, str]:
        raw = str(raw_col).strip()
        if len(raw) == 0:
            return "", ""

        parsed_table = ""
        col = raw
        if "." in raw:
            t, c = raw.split(".", 1)
            if len(c.strip()) > 0:
                parsed_table = t.strip()
                col = c.strip()

        hint = str(table_hint).strip() if isinstance(table_hint, str) else ""
        if len(parsed_table) > 0:
            hint = parsed_table
        if len(hint) > 0:
            rt = self._resolve_table_name(hint, table_columns)
            rc = self._resolve_join_key(col, rt, table_columns)
            if self._column_in_table(rt, rc, table_columns):
                return rt, rc

        hits = self._tables_with_column(col, table_columns)
        if len(hits) == 1:
            rt = hits[0]
            rc = self._resolve_join_key(col, rt, table_columns)
            if self._column_in_table(rt, rc, table_columns):
                return rt, rc
        return "", ""

    def _tables_with_column(self, raw_col: str, table_columns: Dict[str, List[str]]) -> List[str]:
        col_key = str(raw_col).strip().lower()
        if len(col_key) == 0:
            return []
        hits: List[str] = []
        for t, cols in table_columns.items():
            if not isinstance(cols, list):
                continue
            if any(str(c).strip().lower() == col_key for c in cols):
                hits.append(str(t))
        return hits

    def _column_in_table(self, table_name: str, col_name: str, table_columns: Dict[str, List[str]]) -> bool:
        cols = table_columns.get(table_name, [])
        if not isinstance(cols, list):
            return False
        col_key = str(col_name).strip().lower()
        return any(str(c).strip().lower() == col_key for c in cols)

    def _resolve_columns(self, cols: List[str], all_cols: List[str]) -> List[str]:
        resolved: List[str] = []
        lc_to_org = {str(c).strip().lower(): str(c) for c in all_cols}
        for c in cols:
            if not isinstance(c, str):
                continue
            key = c.strip().lower()
            if key in lc_to_org:
                resolved.append(lc_to_org[key])
            else:
                resolved.append(c.strip())
        return resolved

    def _repair_join_blueprints_by_column_demand(
        self,
        data: TQAData,
        blueprints: List[Dict[str, Any]],
        table_columns: Dict[str, List[str]],
    ) -> List[Dict[str, Any]]:
        if not isinstance(blueprints, list) or len(blueprints) == 0:
            return blueprints

        def _uniq_cols(vals: List[str]) -> List[str]:
            out: List[str] = []
            seen = set()
            for v in vals:
                if not isinstance(v, str):
                    continue
                x = v.strip()
                if len(x) == 0:
                    continue
                k = x.lower()
                if k in seen:
                    continue
                seen.add(k)
                out.append(x)
            return out

        # Repair table-column consistency for every operator.
        repaired_ops: List[Dict[str, Any]] = []
        produced_cols: Set[str] = set()
        for b in blueprints:
            if not isinstance(b, dict):
                continue
            typ = str(b.get("type", "")).strip()
            req = str(b.get("requirement", "")).strip()

            if typ == "Join":
                raw_join_cols = b.get("join_columns", b.get("columns", []))
                if not isinstance(raw_join_cols, list) or len(raw_join_cols) != 2:
                    continue

                fixed_join_cols: List[str] = []
                for c in raw_join_cols:
                    if not isinstance(c, str):
                        continue
                    col_ref = self._resolve_multi_table_column_ref(c, None, table_columns)
                    if len(col_ref) > 0:
                        fixed_join_cols.append(col_ref)
                fixed_join_cols = _uniq_cols(fixed_join_cols)
                if len(fixed_join_cols) != 2:
                    continue
                if "." not in fixed_join_cols[0] or "." not in fixed_join_cols[1]:
                    continue

                lt, lo = fixed_join_cols[0].split(".", 1)
                rt, ro = fixed_join_cols[1].split(".", 1)
                lt = lt.strip()
                lo = lo.strip()
                rt = rt.strip()
                ro = ro.strip()
                if len(lt) == 0 or len(rt) == 0 or len(lo) == 0 or len(ro) == 0:
                    continue
                if lt.lower() == rt.lower():
                    continue
                repaired_join_cols = self._repair_join_refs_to_unique_fk(
                    data,
                    [f"{lt}.{lo}", f"{rt}.{ro}"],
                    table_columns,
                )
                if (
                    isinstance(repaired_join_cols, list)
                    and len(repaired_join_cols) == 2
                    and "." in repaired_join_cols[0]
                    and "." in repaired_join_cols[1]
                ):
                    lt, lo = repaired_join_cols[0].split(".", 1)
                    rt, ro = repaired_join_cols[1].split(".", 1)
                    lt, lo, rt, ro = lt.strip(), lo.strip(), rt.strip(), ro.strip()
                    req = ""
                if not self._is_direct_fk_join_refs(
                    data,
                    [f"{lt}.{lo}", f"{rt}.{ro}"],
                    table_columns,
                ):
                    inferred_join_cols = self._repair_join_refs_to_inferred_fk(
                        data,
                        [f"{lt}.{lo}", f"{rt}.{ro}"],
                        table_columns,
                    )
                    if not self._is_direct_fk_join_refs(data, inferred_join_cols, table_columns):
                        continue
                    lt, lo = inferred_join_cols[0].split(".", 1)
                    rt, ro = inferred_join_cols[1].split(".", 1)
                    lt, lo, rt, ro = lt.strip(), lo.strip(), rt.strip(), ro.strip()
                    req = ""
                rb = dict(b)
                rb["columns"] = [f"{lt}.{lo}", f"{rt}.{ro}"]
                rb["join_columns"] = [f"{lt}.{lo}", f"{rt}.{ro}"]
                rb["tables"] = [lt, rt]
                if len(req) == 0:
                    req = f'{lt} join {rt} using columns {lt}.{lo} and {rt}.{ro}'
                rb["requirement"] = req
                repaired_ops.append(rb)
                continue

            if typ == "Normalize":
                cols = b.get("columns", [])
                if not isinstance(cols, list) or len(cols) == 0:
                    continue
                raw_col = str(cols[0]).strip()
                if len(raw_col) == 0:
                    continue
                if raw_col in produced_cols:
                    col_ref = raw_col
                else:
                    col_ref = self._resolve_multi_table_column_ref(raw_col, None, table_columns)
                if len(col_ref) == 0:
                    continue
                if self._should_skip_normalize_column(data, col_ref):
                    continue
                rb = dict(b)
                rb["columns"] = [col_ref]
                if len(req) == 0:
                    req = f'normalize column "{col_ref}"'
                rb["requirement"] = req
                repaired_ops.append(rb)
                continue

            if typ == "Augment":
                cols = b.get("columns", [])
                if not isinstance(cols, list):
                    continue
                fixed_cols: List[str] = []
                for c in cols:
                    if not isinstance(c, str):
                        continue
                    raw_col = c.strip()
                    if len(raw_col) == 0:
                        continue
                    if raw_col in produced_cols:
                        col_ref = raw_col
                    else:
                        col_ref = self._resolve_multi_table_column_ref(raw_col, None, table_columns)
                    if len(col_ref) > 0:
                        fixed_cols.append(col_ref)
                fixed_cols = _uniq_cols(fixed_cols)
                if len(fixed_cols) == 0:
                    continue
                new_col = str(b.get("new_column", "")).strip()
                if len(new_col) == 0:
                    continue
                rb = dict(b)
                rb["columns"] = fixed_cols
                rb["new_column"] = new_col
                if len(req) == 0:
                    src_text = ", ".join([f'"{c}"' for c in fixed_cols])
                    req = f'derive "{new_col}" from source columns [{src_text}]'
                rb["requirement"] = req
                repaired_ops.append(rb)
                produced_cols.add(new_col)
                continue

            if typ == "Filter":
                cols = b.get("columns", [])
                if not isinstance(cols, list):
                    continue
                fixed_cols: List[str] = []
                for c in cols:
                    if not isinstance(c, str):
                        continue
                    raw_col = c.strip()
                    if len(raw_col) == 0:
                        continue
                    if raw_col in produced_cols:
                        fixed_cols.append(raw_col)
                        continue
                    col_ref = self._resolve_multi_table_column_ref(raw_col, None, table_columns)
                    if len(col_ref) > 0:
                        fixed_cols.append(col_ref)
                fixed_cols = _uniq_cols(fixed_cols)
                if len(fixed_cols) == 0:
                    continue
                rb = dict(b)
                rb["columns"] = fixed_cols
                if len(req) == 0:
                    keep_text = ", ".join([f'"{c}"' for c in fixed_cols])
                    req = f'keep only columns [{keep_text}]'
                rb["requirement"] = req
                repaired_ops.append(rb)
                continue

            repaired_ops.append(dict(b))

        repaired_ops = self._dependency_order(repaired_ops)

        # Pass-2: ensure downstream operators only reference tables that are already
        # in joined context; if not, prepend a FK-grounded Join before that operator.
        fk_hints = getattr(data, "foreign_keys", None)
        if not isinstance(fk_hints, list):
            fk_hints = []

        def _extract_tables_from_columns(cols: Any) -> List[str]:
            if not isinstance(cols, list):
                return []
            out: List[str] = []
            seen = set()
            for c in cols:
                if not isinstance(c, str):
                    continue
                col_ref = c.strip()
                if "." not in col_ref:
                    continue
                t, _ = col_ref.split(".", 1)
                resolved_t = self._resolve_table_name(t.strip(), table_columns)
                if len(resolved_t) == 0:
                    continue
                k = resolved_t.lower()
                if k in seen:
                    continue
                seen.add(k)
                out.append(resolved_t)
            return out

        def _edge_key(left_ref: str, right_ref: str) -> frozenset:
            return frozenset([str(left_ref).strip().lower(), str(right_ref).strip().lower()])

        finalized_ops: List[Dict[str, Any]] = []
        joined_tables: List[str] = []
        joined_set: Set[str] = set()
        seen_join_edges: Set[frozenset] = set()
        # If two consecutive Join operators touch the same two tables, keep only the first one.
        last_join_edge_key: Any = None

        def _add_joined_table(raw_table: str):
            t = self._resolve_table_name(str(raw_table).strip(), table_columns)
            if len(t) == 0:
                return
            k = t.lower()
            if k in joined_set:
                return
            joined_set.add(k)
            joined_tables.append(t)

        base_table = str(getattr(data, "base_table", "")).strip()
        if len(base_table) > 0:
            _add_joined_table(base_table)

        for b in repaired_ops:
            if not isinstance(b, dict):
                continue

            typ = str(b.get("type", "")).strip()
            if typ == "Join":
                skip_duplicate_join = False
                pair_key = None
                current_join_key = None
                join_cols = b.get("join_columns", b.get("columns", []))
                if isinstance(join_cols, list) and len(join_cols) == 2:
                    jc0 = str(join_cols[0]).strip()
                    jc1 = str(join_cols[1]).strip()
                    if "." in jc0 and "." in jc1:
                        t0, _ = jc0.split(".", 1)
                        t1, _ = jc1.split(".", 1)
                        rt0 = self._resolve_table_name(t0.strip(), table_columns)
                        rt1 = self._resolve_table_name(t1.strip(), table_columns)
                        pair_key = frozenset([rt0.lower(), rt1.lower()])
                        ekey = _edge_key(jc0, jc1)
                        current_join_key = ekey
                        if last_join_edge_key is not None and ekey == last_join_edge_key:
                            continue
                        if ekey in seen_join_edges:
                            skip_duplicate_join = True
                        else:
                            seen_join_edges.add(ekey)
                        _add_joined_table(rt0)
                        _add_joined_table(rt1)
                if pair_key is None:
                    tables = b.get("tables", [])
                    if isinstance(tables, list) and len(tables) >= 2:
                        rt0 = self._resolve_table_name(str(tables[0]).strip(), table_columns)
                        rt1 = self._resolve_table_name(str(tables[1]).strip(), table_columns)
                        if len(rt0) > 0 and len(rt1) > 0:
                            pair_key = frozenset([rt0.lower(), rt1.lower()])
                            current_join_key = pair_key
                            if last_join_edge_key is not None and current_join_key == last_join_edge_key:
                                continue
                tables = b.get("tables", [])
                if isinstance(tables, list):
                    for t in tables:
                        if isinstance(t, str):
                            _add_joined_table(t)
                if skip_duplicate_join:
                    continue
                finalized_ops.append(b)
                last_join_edge_key = current_join_key
                continue

            # Join continuity is broken once we meet a non-Join operator.
            last_join_edge_key = None
            required_tables = _extract_tables_from_columns(b.get("columns", []))
            if len(joined_tables) == 0 and len(required_tables) > 0:
                # No joined context yet; seed from first required table.
                _add_joined_table(required_tables[0])

            pending = [t for t in required_tables if t.lower() not in joined_set]
            while len(pending) > 0 and len(joined_tables) > 0:
                progressed = False
                for need_table in list(pending):
                    inserted = False
                    for anchor_table in list(joined_tables):
                        if need_table.lower() == anchor_table.lower():
                            inserted = True
                            break

                        fk_path = self._find_unique_fk_path_between_tables(
                            anchor_table,
                            need_table,
                            fk_hints,
                            table_columns,
                        )
                        if fk_path is None:
                            continue
                        path_valid = True
                        for edge in fk_path:
                            edge_left_table, edge_left_col, edge_right_table, edge_right_col = edge
                            if not self._column_in_table(edge_left_table, edge_left_col, table_columns):
                                path_valid = False
                                break
                            if not self._column_in_table(edge_right_table, edge_right_col, table_columns):
                                path_valid = False
                                break
                        if not path_valid:
                            continue

                        for edge in fk_path:
                            edge_left_table, edge_left_col, edge_right_table, edge_right_col = edge
                            left_ref = f"{edge_left_table}.{edge_left_col}"
                            right_ref = f"{edge_right_table}.{edge_right_col}"
                            ekey = _edge_key(left_ref, right_ref)
                            if ekey not in seen_join_edges:
                                finalized_ops.append(
                                    {
                                        "type": "Join",
                                        "columns": [left_ref, right_ref],
                                        "join_columns": [left_ref, right_ref],
                                        "tables": [edge_left_table, edge_right_table],
                                        "requirement": (
                                            f"{edge_left_table} join {edge_right_table} using columns "
                                            f"{left_ref} and {right_ref}"
                                        ),
                                    }
                                )
                                seen_join_edges.add(ekey)
                            _add_joined_table(edge_left_table)
                            _add_joined_table(edge_right_table)
                        inserted = True
                        progressed = True
                        break

                    if inserted and need_table in pending:
                        pending.remove(need_table)

                if not progressed:
                    break

            if len(pending) > 0:
                return []

            finalized_ops.append(b)

        return finalized_ops

    def _find_unique_fk_between_tables(
        self,
        table_a: str,
        table_b: str,
        fk_hints: List[Dict[str, Any]],
        table_columns: Dict[str, List[str]],
    ) -> Any:
        ta = self._resolve_table_name(str(table_a).strip(), table_columns)
        tb = self._resolve_table_name(str(table_b).strip(), table_columns)
        if len(ta) == 0 or len(tb) == 0:
            return None

        hits = self._candidate_join_edges_between_tables(ta, tb, fk_hints, table_columns)

        uniq: List[Tuple[str, str]] = []
        seen = set()
        for a_col, b_col in hits:
            key = (a_col.lower(), b_col.lower())
            if key in seen:
                continue
            seen.add(key)
            uniq.append((a_col, b_col))
        if len(uniq) != 1:
            return None
        return uniq[0]

    def _candidate_join_edges_between_tables(
        self,
        table_a: str,
        table_b: str,
        fk_hints: List[Dict[str, Any]],
        table_columns: Dict[str, List[str]],
    ) -> List[Tuple[str, str]]:
        ta = self._resolve_table_name(str(table_a).strip(), table_columns)
        tb = self._resolve_table_name(str(table_b).strip(), table_columns)
        if len(ta) == 0 or len(tb) == 0:
            return []

        hits: List[Tuple[str, str]] = []
        for fk in fk_hints or []:
            if not isinstance(fk, dict):
                continue
            lt = self._resolve_table_name(str(fk.get("left_table", "")).strip(), table_columns)
            rt = self._resolve_table_name(str(fk.get("right_table", "")).strip(), table_columns)
            lc = str(fk.get("left_column", "")).strip()
            rc = str(fk.get("right_column", "")).strip()
            if len(lt) == 0 or len(rt) == 0 or len(lc) == 0 or len(rc) == 0:
                continue
            if lt.lower() == ta.lower() and rt.lower() == tb.lower():
                hits.append((lc, rc))
            elif lt.lower() == tb.lower() and rt.lower() == ta.lower():
                hits.append((rc, lc))
        if len(hits) > 0:
            return hits

        return self._infer_join_edges_between_tables(ta, tb, table_columns)

    def _infer_join_edges_between_tables(
        self,
        table_a: str,
        table_b: str,
        table_columns: Dict[str, List[str]],
    ) -> List[Tuple[str, str]]:
        if not isinstance(table_columns, dict):
            return []
        ta = self._resolve_table_name(str(table_a).strip(), table_columns)
        tb = self._resolve_table_name(str(table_b).strip(), table_columns)
        cols_a = table_columns.get(ta, [])
        cols_b = table_columns.get(tb, [])
        if not isinstance(cols_a, list) or not isinstance(cols_b, list):
            return []

        def _norm(x: Any) -> str:
            return re.sub(r"[^0-9a-zA-Z]+", "", str(x).strip()).lower()

        def _singular(x: str) -> str:
            x = _norm(x)
            if x.endswith("ies") and len(x) > 3:
                return x[:-3] + "y"
            if x.endswith("s") and len(x) > 3:
                return x[:-1]
            return x

        def _id_names(table: str) -> Set[str]:
            t = _norm(table)
            s = _singular(table)
            names = {"id", f"{t}id", f"{s}id"}
            if t.endswith("station"):
                names.add(f"{t}id")
            return names

        def _key_like(col: str) -> bool:
            c = _norm(col)
            return c == "id" or c.endswith("id") or c.endswith("code") or c.endswith("apiid")

        names_a = _id_names(ta)
        names_b = _id_names(tb)
        hits: List[Tuple[str, str]] = []
        for ca in cols_a:
            if not isinstance(ca, str):
                continue
            na = _norm(ca)
            if not _key_like(ca):
                continue
            for cb in cols_b:
                if not isinstance(cb, str):
                    continue
                nb = _norm(cb)
                if not _key_like(cb):
                    continue
                if na == "id" and nb == "id":
                    continue
                if na == nb and (na in names_a or na in names_b):
                    hits.append((ca, cb))
                    continue
                if na in names_b and nb in names_b:
                    hits.append((ca, cb))
                    continue
                if na in names_a and nb in names_a:
                    hits.append((ca, cb))
                    continue
                if nb == "id" and na in names_b:
                    hits.append((ca, cb))
                    continue
                if na == "id" and nb in names_a:
                    hits.append((ca, cb))
                    continue
                # Business keys such as setCode commonly appear on several
                # related tables without being declared as formal FK metadata.
                # Accept a shared non-generic key-like name as an inferred edge.
                if na == nb and na not in {"id", "code"}:
                    hits.append((ca, cb))
                    continue
                if nb not in {"id", "code"} and na == f"{_singular(tb)}{nb}":
                    hits.append((ca, cb))
                    continue
                if na not in {"id", "code"} and nb == f"{_singular(ta)}{na}":
                    hits.append((ca, cb))
                    continue

        uniq: List[Tuple[str, str]] = []
        seen = set()
        for ca, cb in hits:
            key = (str(ca).lower(), str(cb).lower())
            if key in seen:
                continue
            seen.add(key)
            uniq.append((ca, cb))
        return uniq

    def _find_unique_fk_path_between_tables(
        self,
        table_a: str,
        table_b: str,
        fk_hints: List[Dict[str, Any]],
        table_columns: Dict[str, List[str]],
    ) -> Any:
        start = self._resolve_table_name(str(table_a).strip(), table_columns)
        target = self._resolve_table_name(str(table_b).strip(), table_columns)
        if len(start) == 0 or len(target) == 0:
            return None
        if start.lower() == target.lower():
            return []
        if not isinstance(fk_hints, list):
            fk_hints = []

        graph: Dict[str, List[Tuple[str, str, str, str]]] = defaultdict(list)
        seen_edges: Set[Tuple[str, str, str, str]] = set()
        tables = list(table_columns.keys()) if isinstance(table_columns, dict) else []
        for i, left_table in enumerate(tables):
            for right_table in tables[i + 1 :]:
                for left_col, right_col in self._candidate_join_edges_between_tables(
                    left_table,
                    right_table,
                    fk_hints,
                    table_columns,
                ):
                    lt = self._resolve_table_name(left_table, table_columns)
                    rt = self._resolve_table_name(right_table, table_columns)
                    lc = str(left_col).strip()
                    rc = str(right_col).strip()
                    if len(lt) == 0 or len(rt) == 0 or len(lc) == 0 or len(rc) == 0:
                        continue
                    forward_key = (lt.lower(), lc.lower(), rt.lower(), rc.lower())
                    reverse_key = (rt.lower(), rc.lower(), lt.lower(), lc.lower())
                    if forward_key not in seen_edges:
                        graph[lt.lower()].append((lt, lc, rt, rc))
                        seen_edges.add(forward_key)
                    if reverse_key not in seen_edges:
                        graph[rt.lower()].append((rt, rc, lt, lc))
                        seen_edges.add(reverse_key)

        queue = deque([(start, [])])
        visited_depth: Dict[str, int] = {start.lower(): 0}
        shortest_paths: List[List[Tuple[str, str, str, str]]] = []
        shortest_len = None
        while len(queue) > 0:
            cur_table, path = queue.popleft()
            cur_key = cur_table.lower()
            if shortest_len is not None and len(path) >= shortest_len:
                continue
            for edge in graph.get(cur_key, []):
                _lt, _lc, next_table, _rc = edge
                next_key = next_table.lower()
                if any(step[2].lower() == next_key or step[0].lower() == next_key for step in path):
                    continue
                next_path = path + [edge]
                if next_key == target.lower():
                    if shortest_len is None:
                        shortest_len = len(next_path)
                    if len(next_path) == shortest_len:
                        shortest_paths.append(next_path)
                    continue
                prev_depth = visited_depth.get(next_key)
                if prev_depth is not None and prev_depth < len(next_path):
                    continue
                visited_depth[next_key] = len(next_path)
                queue.append((next_table, next_path))

        if len(shortest_paths) != 1:
            return None
        return shortest_paths[0]

    def _dependency_order(self, blueprints: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        n = len(blueprints)
        if n <= 1:
            return blueprints

        edges: Dict[int, Set[int]] = defaultdict(set)
        indeg = [0] * n
        ref_cols: List[Set[str]] = [set([str(c) for c in b.get("columns", []) if isinstance(c, str)]) for b in blueprints]

        for i in range(n):
            bi = blueprints[i]
            ti = bi.get("type", "")
            if ti == "Normalize":
                ncol = bi.get("columns", [None])[0]
                if isinstance(ncol, str):
                    for j in range(n):
                        if i != j and ncol in ref_cols[j]:
                            edges[i].add(j)

            if ti == "Augment":
                new_col = bi.get("new_column", "")
                if isinstance(new_col, str) and len(new_col.strip()) > 0:
                    for j in range(n):
                        if i != j and new_col in ref_cols[j]:
                            edges[i].add(j)

            if ti == "Join":
                # Join should happen before non-join operators that consume joined attributes.
                for j in range(n):
                    if i == j:
                        continue
                    tj = blueprints[j].get("type", "")
                    if tj != "Join":
                        edges[i].add(j)

        for i in range(n):
            if blueprints[i].get("type") == "Filter":
                for j in range(n):
                    if i == j:
                        continue
                    if blueprints[j].get("type") != "Filter":
                        edges[j].add(i)

        for u in edges:
            for v in edges[u]:
                indeg[v] += 1

        q = deque([i for i in range(n) if indeg[i] == 0])
        order = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in sorted(list(edges.get(u, []))):
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)

        if len(order) != n:
            return blueprints
        return [blueprints[i] for i in order]

    def _blueprints_to_ops(self, blueprints: List[Dict[str, Any]]) -> List[LogicalOperator]:
        ops: List[LogicalOperator] = []
        for b in blueprints:
            typ = b.get("type", "")
            req = str(b.get("requirement", "")).strip()
            cols = b.get("columns", [])
            if not isinstance(cols, list):
                cols = []

            if typ == "Normalize":
                if len(cols) == 0:
                    continue
                ops.append(NormalizeOp(req=req, col=cols[0]))
                continue

            if typ == "Augment":
                if len(cols) == 0:
                    continue
                op = AugmentOp(req=req, cols=cols)
                new_col = b.get("new_column", "")
                if isinstance(new_col, str) and len(new_col.strip()) > 0:
                    setattr(op, "new_column", new_col.strip())
                ops.append(op)
                continue

            if typ == "Filter":
                ops.append(FilterOp(req=req, cols=cols))
                continue

            if typ == "Join":
                ops.append(
                    JoinOp(
                        req=req,
                        join_columns=b.get("join_columns", cols),
                    )
                )
        return ops

    def _collect_related_cols_from_ops(self, ops: List[LogicalOperator], all_cols: List[str]) -> List[str]:
        rel: Set[str] = set()
        all_col_set = set(all_cols)
        for op in ops:
            for c in op.cols:
                if c in all_col_set:
                    rel.add(c)
        if len(rel) == 0:
            return all_cols
        return list(rel)

    def _plan_to_summary(self, ops: List[LogicalOperator]) -> str:
        if len(ops) == 0:
            return "LOGIC_PLAN[]"
        names = [str(op.type) for op in ops]
        return "LOGIC_PLAN[" + " -> ".join(names) + "]"
