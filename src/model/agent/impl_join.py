import ast
import sqlite3
from pathlib import Path
from typing import Tuple

from .joiner import Joiner
from .op2coder import Op2Coder
from .simple_agent import *


def _connect_readonly_sqlite(db_path: str):
    try:
        uri = Path(str(db_path)).resolve().as_uri() + "?mode=ro&immutable=1"
        return sqlite3.connect(uri, uri=True, timeout=30)
    except Exception:
        return sqlite3.connect(str(db_path), timeout=30)


class JoinImplementationCatalog:
    def __init__(
        self,
        llm_name=LLM_NAME,
        logger_root="tmp/table_llm_log",
        logger_file=f"mula_tabpro_v{TABLELLM_VERSION}.log",
    ):
        self.joiner = Joiner(
            llm_name=llm_name, logger_root=logger_root, logger_file=logger_file
        )
        self.op2coder = Op2Coder(
            llm_name=llm_name, logger_root=logger_root, logger_file=logger_file
        )
        self.logger = Logger(
            name="JoinImplementationCatalog", root=logger_root, log_file=logger_file
        )

    def run(
        self,
        data: TQAData,
        logical_op: JoinOp,
        impl_id: str = JOIN_IMPL,
        model_name: str = None,
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        impl = str(impl_id).strip().lower()
        if impl == "param_generation":
            new_data, physical_op, trace = self._run_param_generation(
                data, logical_op, model_name=model_name
            )
        elif impl == "direct_codegen":
            new_data, physical_op, trace = self._run_direct_codegen(
                data, logical_op, model_name=model_name
            )
        elif impl == "codegen_self_correction":
            new_data, physical_op, trace = self._run_codegen_self_correction(
                data, logical_op, model_name=model_name
            )
        elif impl == "param_generation_self_correction":
            new_data, physical_op, trace = self._run_param_generation_self_correction(
                data, logical_op, model_name=model_name
            )
        else:
            raise ValueError(
                f"E: Unsupported join implementation: {impl_id}. "
                "Supported implementations: `direct_codegen`, `codegen_self_correction`, "
                "`param_generation`, `param_generation_self_correction`."
            )
        ok, reason = self._join_quality_ok(data, new_data, physical_op)
        if not ok:
            raise ValueError(reason)
        trace["quality_ok"] = True
        return new_data, physical_op, trace

    def _usage_snapshot(self, agent: Agent) -> Dict[str, int]:
        if hasattr(agent, "gpt") and hasattr(agent.gpt, "usage"):
            return copy.deepcopy(agent.gpt.usage)
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "num_calls": 0,
        }

    def _usage_delta(self, before: Dict[str, int], after: Dict[str, int]) -> Dict[str, int]:
        return {
            "prompt_tokens": max(
                0, after.get("prompt_tokens", 0) - before.get("prompt_tokens", 0)
            ),
            "completion_tokens": max(
                0, after.get("completion_tokens", 0) - before.get("completion_tokens", 0)
            ),
            "total_tokens": max(
                0, after.get("total_tokens", 0) - before.get("total_tokens", 0)
            ),
            "num_calls": max(0, after.get("num_calls", 0) - before.get("num_calls", 0)),
        }

    def _resolve_table_name(self, table_name: str, data: TQAData) -> str:
        table_columns = getattr(data, "table_columns", {}) or {}
        if not isinstance(table_columns, dict):
            return str(table_name).strip()
        key = str(table_name).strip().lower()
        for t in table_columns.keys():
            if str(t).strip().lower() == key:
                return str(t)
        return str(table_name).strip()

    def _resolve_col_name(self, table_name: str, col_name: str, data: TQAData) -> str:
        table_columns = getattr(data, "table_columns", {}) or {}
        cols = table_columns.get(table_name, [])
        if not isinstance(cols, list):
            return str(col_name).strip()
        key = str(col_name).strip().lower()
        for c in cols:
            if str(c).strip().lower() == key:
                return str(c)
        return str(col_name).strip()

    def _parse_join_columns(self, logical_op: JoinOp, data: TQAData) -> List[str]:
        out: List[str] = []
        raw = getattr(logical_op, "join_columns", [])
        if not isinstance(raw, list):
            raw = []
        for x in raw:
            if not isinstance(x, str):
                continue
            txt = x.strip()
            if len(txt) == 0 or "." not in txt:
                continue
            t, c = txt.split(".", 1)
            t = self._resolve_table_name(t.strip(), data)
            c = self._resolve_col_name(t, c.strip(), data)
            if len(t) == 0 or len(c) == 0:
                continue
            col_ref = f"{t}.{c}"
            if col_ref not in out:
                out.append(col_ref)
        return out

    def _join_alias_for_table(self, logical_op: JoinOp, table_name: str, side: str = "") -> str:
        side_key = f"{str(side).strip().lower()}_alias" if len(str(side).strip()) > 0 else ""
        if len(side_key) > 0:
            val = getattr(logical_op, side_key, "")
            if isinstance(val, str) and len(val.strip()) > 0:
                return val.strip()
        aliases = getattr(logical_op, "join_aliases", None)
        if isinstance(aliases, dict):
            val = aliases.get(str(table_name).strip(), aliases.get(str(table_name).strip().lower(), ""))
            if isinstance(val, str) and len(val.strip()) > 0:
                return val.strip()
        return ""

    def _prefixed_columns_for_table(self, df: pd.DataFrame, table_name: str, alias: str = "") -> pd.DataFrame:
        out = df.copy()
        prefix = str(alias).strip() if isinstance(alias, str) and len(alias.strip()) > 0 else str(table_name).strip()
        out.columns = [f"{prefix}.{str(c).split('.', 1)[-1]}" for c in out.columns]
        return out

    def _load_prefixed_table_subset(
        self, data: TQAData, table_name: str, cols: List[str], row_lim: int, alias: str = ""
    ) -> pd.DataFrame:
        t = str(table_name).strip()
        prefix_name = str(alias).strip() if isinstance(alias, str) and len(alias.strip()) > 0 else t
        keep_cols: List[str] = []
        for c in cols:
            if not isinstance(c, str):
                continue
            x = c.strip()
            if len(x) == 0:
                continue
            if x not in keep_cols:
                keep_cols.append(x)
        if len(keep_cols) == 0:
            return pd.DataFrame()

        pref_cols = [f"{t}.{c}" for c in keep_cols]
        alias_cols = [f"{prefix_name}.{c}" for c in keep_cols]
        cur_tbl = getattr(data, "tbl", None)
        if cur_tbl is not None and len(getattr(cur_tbl, "columns", [])) > 0:
            if all(pc in cur_tbl.columns for pc in alias_cols):
                out = cur_tbl[alias_cols].copy()
                if int(len(out)) > int(row_lim):
                    out = out.head(int(row_lim))
                return out
            if all(pc in cur_tbl.columns for pc in pref_cols):
                out = cur_tbl[pref_cols].copy()
                if int(len(out)) > int(row_lim):
                    out = out.head(int(row_lim))
                return out

        db_path = str(getattr(data, "db_path", "") or "").strip()
        if len(db_path) == 0:
            return pd.DataFrame(columns=pref_cols)

        safe_table = t.replace('"', '""')
        safe_cols = [f'"{str(c).replace(chr(34), chr(34)+chr(34))}"' for c in keep_cols]
        query = f'SELECT {", ".join(safe_cols)} FROM "{safe_table}" LIMIT {int(max(1, row_lim))}'
        conn = _connect_readonly_sqlite(db_path)
        try:
            df = pd.read_sql_query(query, conn)
        finally:
            conn.close()
        df.columns = [f"{prefix_name}.{str(c)}" for c in df.columns]
        return df

    def _load_prefixed_full_table(self, data: TQAData, table_name: str, alias: str = "") -> pd.DataFrame:
        t = str(table_name).strip()
        if len(t) == 0:
            return pd.DataFrame()
        prefix_name = str(alias).strip() if isinstance(alias, str) and len(alias.strip()) > 0 else t

        cur_tbl = getattr(data, "tbl", None)
        if cur_tbl is not None and len(getattr(cur_tbl, "columns", [])) > 0:
            pref = f"{prefix_name}."
            cols = [c for c in cur_tbl.columns if str(c).startswith(pref)]
            if len(cols) > 0:
                return cur_tbl[cols].copy()

        db_path = str(getattr(data, "db_path", "") or "").strip()
        if len(db_path) == 0:
            return pd.DataFrame()

        safe_table = t.replace('"', '""')
        query = f'SELECT * FROM "{safe_table}"'
        conn = _connect_readonly_sqlite(db_path)
        try:
            df = pd.read_sql_query(query, conn)
        finally:
            conn.close()
        df.columns = [f"{prefix_name}.{str(c)}" for c in df.columns]
        return df

    def _build_two_table_prompt(
        self, data: TQAData, join_columns: List[str], row_lim: int
    ) -> Tuple[str, Dict[str, Any]]:
        table_to_keys: Dict[str, List[str]] = {}
        table_order: List[str] = []
        for jc in join_columns:
            if not isinstance(jc, str) or "." not in jc:
                continue
            t, c = jc.split(".", 1)
            t = t.strip()
            c = c.strip()
            if len(t) == 0 or len(c) == 0:
                continue
            table_to_keys.setdefault(t, [])
            if c not in table_to_keys[t]:
                table_to_keys[t].append(c)
            if t not in table_order:
                table_order.append(t)

        chunks: List[str] = []
        table_meta: List[Dict[str, Any]] = []
        for t in table_order[:2]:
            key_cols = table_to_keys.get(t, [])
            df = self._load_prefixed_table_subset(data, t, key_cols, row_lim=row_lim)
            if len(df.columns) == 0:
                table_txt = f"table={t}, columns={key_cols}, preview_rows=0"
            else:
                table_txt = df_to_str_columns_add_quo(df=df, cut_line=min(len(df), int(row_lim)))
            chunks.append(f"Table `{t}`\n/*\n{table_txt}\n*/")
            table_meta.append(
                {
                    "table_name": t,
                    "key_columns": key_cols,
                    "shown_columns": list(df.columns),
                    "shown_rows": int(len(df)),
                }
            )

        return "\n\n".join(chunks), {"tables": table_meta, "row_lim": int(row_lim)}

    def _build_param_prompt(self, data: TQAData, logical_op: JoinOp) -> Tuple[str, Dict[str, Any]]:
        head = JOIN_PARAMETER_GENERATION["_head"]
        join_columns = self._parse_join_columns(logical_op, data)
        for row_lim in [int(DEFAULT_ROW_CUT), max(1, int(DEFAULT_ROW_CUT // 2)), 1]:
            table_text, context = self._build_two_table_prompt(
                data, join_columns, row_lim=row_lim
            )
            query = JOIN_PARAMETER_GENERATION["_query"].format(
                requirement=str(getattr(logical_op, "req", "")),
                table_info=table_text,
            )
            prompt = head + "\n\n" + query
            if cal_tokens(prompt) <= MAX_INPUT_LIMIT - MAX_OUTPUT_LIMIT:
                return prompt, context
        raise ValueError("E: join parameter-generation prompt exceeds token limit.")

    def _build_join_codegen_prompt(
        self,
        data: TQAData,
        logical_op: JoinOp,
        source_cols: List[str],
        other_df: pd.DataFrame,
        other_table: str,
        last_error: str = "",
    ) -> Tuple[str, Dict[str, Any]]:
        demo = str(globals().get("DEMO_BIRD_JOIN_CODEGEN", "") or "").strip()
        query_t = str(globals().get("QUERY_BIRD_JOIN_CODEGEN", "") or "").strip()
        self_correc_t = str(globals().get("SELF_CORREC_INS_BIRD_JOIN_CODEGEN", "") or "").strip()
        if len(demo) == 0 or len(query_t) == 0:
            # Fallback for non-bird tasks if prompt templates are unavailable.
            prompt = self.op2coder._ans_gen_prompt(data, source_cols, logical_op.req)
            if len(str(last_error).strip()) > 0:
                prompt += (
                    "\nLast Error: "
                    + str(last_error).strip()
                    + "\nRegenerate complete runnable Python code only."
                )
            return prompt, {"fallback": "op2coder._ans_gen_prompt"}

        join_columns = self._parse_join_columns(logical_op, data)
        join_tables: List[str] = []
        for jc in join_columns:
            if "." not in jc:
                continue
            t = jc.split(".", 1)[0]
            if t not in join_tables:
                join_tables.append(t)
        display_join_columns: List[str] = []
        for jc in join_columns:
            if "." not in jc:
                display_join_columns.append(jc)
                continue
            t, c = jc.split(".", 1)
            side = "left" if len(join_tables) > 0 and t == join_tables[0] else "right"
            alias = self._join_alias_for_table(logical_op, t, side=side)
            prefix = alias if len(alias) > 0 else t
            display_join_columns.append(f"{prefix}.{c}")
        cur_tbl = getattr(data, "tbl", None)
        if cur_tbl is None or len(getattr(cur_tbl, "columns", [])) == 0:
            raise ValueError("E: Join codegen prompt has empty current dataframe.")
        if other_df is None or len(getattr(other_df, "columns", [])) == 0:
            raise ValueError("E: Join codegen prompt has empty other dataframe.")

        max_row = min(int(len(cur_tbl)), int(DEFAULT_ROW_CUT))
        if max_row <= 0:
            max_row = 1
        prompt = ""
        prompt_context: Dict[str, Any] = {}
        for row_lim in range(max_row, 0, -2):
            cur_show_cols: List[str] = [c for c in source_cols if c in cur_tbl.columns]
            if len(cur_show_cols) == 0:
                cur_show_cols = list(cur_tbl.columns)[: min(8, int(len(cur_tbl.columns)))]
            cur_preview = df_to_str_columns_add_quo(
                df=cur_tbl,
                exclude_cols=[c for c in cur_tbl.columns if c not in cur_show_cols],
                cut_line=row_lim,
            )

            other_key_cols = [
                jc
                for jc in display_join_columns
                if isinstance(jc, str) and jc in other_df.columns
            ]
            other_show_cols: List[str] = []
            for c in other_key_cols:
                if c in other_df.columns and c not in other_show_cols:
                    other_show_cols.append(c)
            for c in list(other_df.columns):
                if len(other_show_cols) >= 10:
                    break
                if c not in other_show_cols:
                    other_show_cols.append(c)
            other_preview = df_to_str_columns_add_quo(
                df=other_df,
                exclude_cols=[c for c in other_df.columns if c not in other_show_cols],
                cut_line=max(1, int(row_lim)),
            )
            query = query_t.format(
                join_req=str(getattr(logical_op, "req", "")),
                join_columns=str(display_join_columns),
                current_df_preview=cur_preview,
                other_df_preview=other_preview,
            )
            prompt = demo + "\n\n" + query
            if len(str(last_error).strip()) > 0:
                prompt += (
                    "\nLast Error: "
                    + str(last_error).strip()
                    + "\nRegenerate complete runnable Python code only."
                )
            prompt_context = {
                "row_lim": int(row_lim),
                "current_preview_columns": cur_show_cols,
                "other_preview_columns": other_show_cols,
                "join_columns": copy.deepcopy(display_join_columns),
                "source_join_columns": copy.deepcopy(join_columns),
                "other_table": str(other_table).strip(),
                "other_df_shape": [int(len(other_df)), int(len(other_df.columns))],
            }
            if cal_tokens(prompt) <= MAX_INPUT_LIMIT - MAX_OUTPUT_LIMIT:
                break

        if len(str(last_error).strip()) > 0 and len(self_correc_t) > 0:
            prompt = self_correc_t.format(
                context=prompt,
                last_error=str(last_error).strip(),
                a="```",
            )

        if len(prompt.strip()) == 0:
            raise ValueError("E: Join codegen prompt is empty.")
        return prompt, prompt_context

    def _codegen_source_cols(self, data: TQAData, logical_op: JoinOp) -> List[str]:
        cols = self._parse_join_columns(logical_op, data)
        cur_cols = list(getattr(getattr(data, "tbl", None), "columns", []))
        in_tbl = [c for c in cols if c in cur_cols]
        if len(in_tbl) > 0:
            return in_tbl
        if len(cur_cols) > 0:
            return cur_cols
        if len(cols) > 0:
            return cols
        raise ValueError("E: Join codegen has no available source columns.")

    def _infer_codegen_right_table(self, data: TQAData, logical_op: JoinOp) -> str:
        join_columns = self._parse_join_columns(logical_op, data)
        cur_cols = set(list(getattr(getattr(data, "tbl", None), "columns", [])))
        for jc in join_columns:
            if jc not in cur_cols and "." in jc:
                return jc.split(".", 1)[0]

        tables: List[str] = []
        for jc in join_columns:
            if "." not in jc:
                continue
            t = jc.split(".", 1)[0]
            if t not in tables:
                tables.append(t)
        if len(tables) >= 2:
            return tables[1]
        if len(tables) == 1:
            return tables[0]
        return ""

    def _prepare_codegen_other_df(
        self, data: TQAData, logical_op: JoinOp
    ) -> Tuple[pd.DataFrame, str]:
        right_table = self._infer_codegen_right_table(data, logical_op)
        if len(right_table.strip()) == 0:
            raise ValueError("E: cannot infer the other table for join codegen.")
        tables = []
        for jc in self._parse_join_columns(logical_op, data):
            if "." not in jc:
                continue
            t = jc.split(".", 1)[0]
            if t not in tables:
                tables.append(t)
        side = "right"
        if len(tables) > 0 and right_table == tables[0]:
            side = "left"
        other_alias = self._join_alias_for_table(logical_op, right_table, side=side)
        other_df = self._load_prefixed_full_table(data, right_table, alias=other_alias)
        if other_df is None or len(getattr(other_df, "columns", [])) == 0:
            raise ValueError(f"E: failed to load other_df for table `{right_table}`.")
        return other_df, right_table

    def _sanitize_operator_output(self, out: str) -> str:
        text = parse_any_string(out).strip().strip("`").strip()
        if text.lower().startswith("operator:"):
            text = text.split(":", 1)[1].strip()
        lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 0]
        for ln in lines:
            if "(" in ln and ")" in ln:
                return ln
        m = re.search(r"[A-Za-z_][A-Za-z0-9_]*\s*\(.*\)", text)
        if m is not None:
            return m.group(0).strip()
        return text

    def _validate_join_codegen_code(self, code: str, logical_op: JoinOp):
        if not isinstance(code, str) or len(code.strip()) == 0:
            raise ValueError("E: Empty generated code for Join.")

        try:
            tree = ast.parse(code)
        except Exception as e:
            raise ValueError(f"E: Invalid Python code for Join: {e}")

        lower_code = code.lower()
        if "sqlite3" in lower_code or "read_sql" in lower_code or "connect(" in lower_code:
            raise ValueError(
                "E: Join codegen must not load data from sqlite/filesystem. Use preloaded `other_df`."
            )

        join_columns = []
        raw = getattr(logical_op, "join_columns", [])
        if isinstance(raw, list):
            join_columns = [x for x in raw if isinstance(x, str)]
        table_names: List[str] = []
        for jc in join_columns:
            if "." not in jc:
                continue
            t = jc.split(".", 1)[0].strip()
            if len(t) > 0 and t not in table_names:
                table_names.append(t)

        loaded_names = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
                loaded_names.append(str(n.id))
        bad_table_vars = sorted({n for n in loaded_names if n in set(table_names)})
        if len(bad_table_vars) > 0:
            raise ValueError(
                f"E: Code references table name(s) as python variables: {bad_table_vars}. "
                "Use `df` and `other_df` only."
            )

        has_merge = False
        for n in ast.walk(tree):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                if str(n.func.attr) == "merge":
                    has_merge = True
                    break
        if not has_merge:
            raise ValueError("E: Join code must include a dataframe merge call.")

        writes_df = False
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign):
                for tgt in n.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "df":
                        writes_df = True
                        break
            if writes_df:
                break
        if not writes_df:
            raise ValueError("E: Join code must assign final dataframe back to variable `df`.")

    def _build_logical_inner_join_op(self, logical_op: JoinOp) -> Any:
        refs = getattr(logical_op, "join_columns", []) or []
        if not isinstance(refs, list) or len(refs) != 2:
            raise ValueError(f"E: cannot build deterministic Join from invalid join columns: {refs}")
        if not isinstance(refs[0], str) or not isinstance(refs[1], str) or "." not in refs[0] or "." not in refs[1]:
            raise ValueError(f"E: cannot build deterministic Join from invalid join columns: {refs}")
        left_table, left_col = refs[0].split(".", 1)
        right_table, right_col = refs[1].split(".", 1)
        op = InnerEquiJoin(
            llm_model=self.joiner.gpt.model,
            log_root=self.joiner.logger.root,
            log_file=self.joiner.logger.log_file,
        )
        op.args = {
            "left_table": left_table.strip(),
            "right_table": right_table.strip(),
            "left_on": refs[0].strip(),
            "right_on": refs[1].strip(),
            "complete_func_str": (
                f'inner_equi_join(df, left_table="{left_table.strip()}", '
                f'right_table="{right_table.strip()}", left_on="{left_col.strip()}", '
                f'right_on="{right_col.strip()}")'
            ),
        }
        left_alias = getattr(logical_op, "left_alias", "")
        right_alias = getattr(logical_op, "right_alias", "")
        if isinstance(left_alias, str) and len(left_alias.strip()) > 0:
            op.args["left_alias"] = left_alias.strip()
        if isinstance(right_alias, str) and len(right_alias.strip()) > 0:
            op.args["right_alias"] = right_alias.strip()
        return op

    def _join_quality_ok(
        self, before_data: TQAData, after_data: TQAData, physical_op: Any
    ) -> Tuple[bool, str]:
        if getattr(after_data, "tbl", None) is None:
            return False, "E: Join produced no table."
        if int(len(after_data.tbl)) <= 0:
            return False, "E: Join produced empty table."
        if int(len(after_data.tbl.columns)) < int(len(before_data.tbl.columns)):
            return False, "E: Join unexpectedly reduced schema width."

        right_table = ""
        try:
            right_table = str(getattr(physical_op, "args", {}).get("right_table", "")).strip()
        except Exception:
            right_table = ""
        if len(right_table) > 0:
            right_alias = ""
            try:
                right_alias = str(getattr(physical_op, "args", {}).get("right_alias", "")).strip()
            except Exception:
                right_alias = ""
            right_prefix_name = right_alias if len(right_alias) > 0 else right_table
            right_prefix = f"{right_prefix_name}."
            right_cols = [c for c in after_data.tbl.columns if str(c).startswith(right_prefix)]
            if len(right_cols) == 0:
                return (
                    False,
                    f"E: Join output does not include right-table columns with prefix `{right_prefix}`.",
                )
        return True, ""

    def _run_param_generation_core(
        self,
        data: TQAData,
        logical_op: JoinOp,
        model_name: str = None,
        impl_id: str = "param_generation",
        min_successful_attempts: int = 1,
        max_attempts: int = 2,
        temperature: float = None,
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.joiner)
        old_model = self.joiner.gpt.model
        old_temp = self.joiner.gpt.temp
        used_model = old_model
        prompt = ""
        raw_out = ""
        op_call = ""
        prompt_context: Dict[str, Any] = {}
        raw_outputs: List[str] = []
        attempts = 0
        successful_attempts = 0
        min_successful_attempts = max(1, int(min_successful_attempts))
        max_attempts = max(int(max_attempts), int(min_successful_attempts))

        if isinstance(model_name, str) and len(model_name.strip()) > 0:
            used_model = model_name.strip()

        try:
            self.joiner.gpt.model = used_model
            if temperature is not None:
                self.joiner.gpt.temp = float(temperature)
            last_feedback = ""
            op = None
            new_data = None
            while attempts < max_attempts:
                attempts += 1
                prompt, prompt_context = self._build_param_prompt(data, logical_op)
                if len(last_feedback) > 0:
                    prompt = (
                        prompt
                        + "\nLast Error: "
                        + last_feedback
                        + "\nRegenerate exactly one corrected operator call."
                    )
                raw_out = self.joiner.gpt.query(prompt)
                raw_outputs.append(raw_out)
                op_call = self._sanitize_operator_output(raw_out)

                try:
                    OpClass = AutoOP.deduce_op(op_call, type=logical_op.type)
                    op = OpClass(
                        llm_model=self.joiner.gpt.model,
                        log_root=self.joiner.logger.root,
                        log_file=self.joiner.logger.log_file,
                    )
                    candidate_new_data = copy.deepcopy(data)
                    op.complete_args_with_output(candidate_new_data, op_call)
                    left_alias = getattr(logical_op, "left_alias", "")
                    right_alias = getattr(logical_op, "right_alias", "")
                    if isinstance(left_alias, str) and len(left_alias.strip()) > 0:
                        op.args["left_alias"] = left_alias.strip()
                    if isinstance(right_alias, str) and len(right_alias.strip()) > 0:
                        op.args["right_alias"] = right_alias.strip()
                    candidate_new_data = op.execute(candidate_new_data)
                    ok, reason = self._join_quality_ok(data, candidate_new_data, op)
                    if not ok:
                        last_feedback = reason
                        continue
                    new_data = candidate_new_data
                    successful_attempts += 1
                    if successful_attempts < min_successful_attempts:
                        last_feedback = "E: Need one more improved candidate for self-correction."
                        continue
                    break
                except Exception as e:
                    last_feedback = str(e)
                    if attempts >= max_attempts:
                        try:
                            op = self._build_logical_inner_join_op(logical_op)
                            op_call = str(op.args.get("complete_func_str", ""))
                            candidate_new_data = copy.deepcopy(data)
                            candidate_new_data = op.execute(candidate_new_data)
                            ok, reason = self._join_quality_ok(data, candidate_new_data, op)
                            if not ok:
                                raise ValueError(reason)
                            new_data = candidate_new_data
                            successful_attempts = max(1, int(successful_attempts))
                            break
                        except Exception as fallback_e:
                            raise ValueError(
                                f"{last_feedback}; deterministic logical join fallback failed: {fallback_e}"
                            )
            if new_data is None or op is None:
                raise ValueError(last_feedback or "E: join param generation failed.")
        finally:
            self.joiner.gpt.model = old_model
            self.joiner.gpt.temp = old_temp

        after = self._usage_snapshot(self.joiner)
        token_delta = self._usage_delta(before, after)

        trace = {
            "impl_id": str(impl_id),
            "model": used_model,
            "llm_calls": token_delta["num_calls"],
            "token_cost": token_delta,
            "valid_samples": max(1, int(successful_attempts)),
            "attempts": attempts,
            "successful_attempts": int(successful_attempts),
            "operator_class": str(type(op).__name__),
            "operator_call": op_call,
            "operator_args": copy.deepcopy(getattr(op, "args", {})),
            "logical_join_columns": copy.deepcopy(getattr(logical_op, "join_columns", [])),
            "prompt_context": prompt_context,
            "prompt_token_estimate": int(cal_tokens(prompt)),
            "prompt": prompt,
            "raw_output": raw_out,
            "raw_outputs": raw_outputs,
        }
        return new_data, op, trace

    def _run_param_generation(
        self, data: TQAData, logical_op: JoinOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        return self._run_param_generation_core(
            data=data,
            logical_op=logical_op,
            model_name=model_name,
            impl_id="param_generation",
            min_successful_attempts=1,
            max_attempts=1,
            temperature=None,
        )

    def _run_direct_codegen(
        self, data: TQAData, logical_op: JoinOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.op2coder)
        old_model = self.op2coder.gpt.model
        used_model = (
            model_name.strip()
            if isinstance(model_name, str) and len(model_name.strip()) > 0
            else JOIN_DIRECT_CODEGEN_MODEL
        )
        if used_model not in CODEGEN_MODEL_CANDIDATES:
            raise ValueError(
                f"E: JOIN_DIRECT_CODEGEN_MODEL {used_model} not in CODEGEN_MODEL_CANDIDATES"
            )
        source_cols = self._codegen_source_cols(data, logical_op)
        prompt = ""
        raw_out = ""
        prompt_context: Dict[str, Any] = {}
        other_df, right_table_hint = self._prepare_codegen_other_df(data, logical_op)
        try:
            self.op2coder.gpt.model = used_model
            prompt, prompt_context = self._build_join_codegen_prompt(
                data=data,
                logical_op=logical_op,
                source_cols=source_cols,
                other_df=other_df,
                other_table=right_table_hint,
                last_error="",
            )
            raw_out = self.op2coder.gpt.query(prompt)
            op = LLMCodePhysicalOp(
                llm_model=self.op2coder.gpt.model,
                log_root=self.op2coder.logger.root,
                log_file=self.op2coder.logger.log_file,
            )
            new_data = copy.deepcopy(data)
            op.complete_args(new_data, raw_out, allowed_source_cols=source_cols)
            self._validate_join_codegen_code(op.args.get("code", ""), logical_op)
            op.args["extra_locals"] = {"other_df": other_df}
            if len(right_table_hint) > 0:
                op.args["right_table"] = right_table_hint
            right_alias = getattr(logical_op, "right_alias", "")
            if isinstance(right_alias, str) and len(right_alias.strip()) > 0:
                op.args["right_alias"] = right_alias.strip()
            op.execute(new_data)
        finally:
            self.op2coder.gpt.model = old_model
        after = self._usage_snapshot(self.op2coder)
        token_delta = self._usage_delta(before, after)
        trace = {
            "impl_id": "direct_codegen",
            "model": used_model,
            "llm_calls": token_delta["num_calls"],
            "token_cost": token_delta,
            "valid_samples": 1,
            "logical_join_columns": copy.deepcopy(getattr(logical_op, "join_columns", [])),
            "codegen_source_cols": source_cols,
            "prompt_context": prompt_context,
            "prompt_token_estimate": int(cal_tokens(prompt)) if len(prompt) > 0 else 0,
            "prompt": prompt,
            "raw_output": raw_out,
        }
        return new_data, op, trace

    def _run_codegen_self_correction(
        self, data: TQAData, logical_op: JoinOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        before = self._usage_snapshot(self.op2coder)
        old_model = self.op2coder.gpt.model
        old_temp = self.op2coder.gpt.temp
        used_model = (
            model_name.strip()
            if isinstance(model_name, str) and len(model_name.strip()) > 0
            else JOIN_CODEGEN_SELF_CORRECTION_MODEL
        )
        if used_model not in CODEGEN_MODEL_CANDIDATES:
            raise ValueError(
                f"E: JOIN_CODEGEN_SELF_CORRECTION_MODEL {used_model} not in CODEGEN_MODEL_CANDIDATES"
            )

        max_attempts = CODEGEN_SELF_CORRECTION_MAX_ATTEMPTS
        min_attempts = 2
        attempts = 0
        last_err = None
        new_data, op = None, None
        source_cols = self._codegen_source_cols(data, logical_op)
        other_df, right_table_hint = self._prepare_codegen_other_df(data, logical_op)
        prompt = ""
        raw_out = ""
        prompt_context: Dict[str, Any] = {}
        raw_outputs: List[str] = []

        try:
            self.op2coder.gpt.model = used_model
            self.op2coder.gpt.temp = JOIN_CODEGEN_SC_TEMPERATURE
            self.op2coder.last_log = None
            while attempts < max_attempts:
                attempts += 1
                work_data = copy.deepcopy(data)
                prompt, prompt_context = self._build_join_codegen_prompt(
                    data=work_data,
                    logical_op=logical_op,
                    source_cols=source_cols,
                    other_df=other_df,
                    other_table=right_table_hint,
                    last_error=(last_err or ""),
                )
                raw_out = self.op2coder.gpt.query(prompt)
                raw_outputs.append(raw_out)
                try:
                    op = LLMCodePhysicalOp(
                        llm_model=self.op2coder.gpt.model,
                        log_root=self.op2coder.logger.root,
                        log_file=self.op2coder.logger.log_file,
                    )
                    op.complete_args(work_data, raw_out, allowed_source_cols=source_cols)
                    self._validate_join_codegen_code(op.args.get("code", ""), logical_op)
                    op.args["extra_locals"] = {"other_df": other_df}
                    if len(right_table_hint) > 0:
                        op.args["right_table"] = right_table_hint
                    right_alias = getattr(logical_op, "right_alias", "")
                    if isinstance(right_alias, str) and len(right_alias.strip()) > 0:
                        op.args["right_alias"] = right_alias.strip()
                    op.execute(work_data)
                    ok, reason = self._join_quality_ok(data, work_data, op)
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
            "model": used_model,
            "llm_calls": token_delta["num_calls"],
            "token_cost": token_delta,
            "valid_samples": 1,
            "attempts": attempts,
            "logical_join_columns": copy.deepcopy(getattr(logical_op, "join_columns", [])),
            "codegen_source_cols": source_cols,
            "prompt_context": prompt_context,
            "prompt_token_estimate": int(cal_tokens(prompt)) if len(prompt) > 0 else 0,
            "prompt": prompt,
            "raw_output": raw_out,
            "raw_outputs": raw_outputs,
        }
        return new_data, op, trace

    def _run_param_generation_self_correction(
        self, data: TQAData, logical_op: JoinOp, model_name: str = None
    ) -> Tuple[TQAData, Any, Dict[str, Any]]:
        return self._run_param_generation_core(
            data=data,
            logical_op=logical_op,
            model_name=model_name,
            impl_id="param_generation_self_correction",
            min_successful_attempts=2,
            max_attempts=max(2, int(MAX_ERR_RAISE_CNT)),
            temperature=JOIN_PARAM_SC_TEMPERATURE,
        )
