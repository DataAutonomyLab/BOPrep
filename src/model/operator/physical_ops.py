from .simple_operator import *
from src.model.prompt import AUGMENTATION
import ast
import math
import re
import sqlite3
from typing import Any, Dict

import numpy as np

class GenNewCol(SimpleOperator):
    def __init__(self, llm_model='gpt-3.5-turbo', op_type=NAMES['GEN_NEW_COL'], log_root='tmp/table_llm_log', log_file=f'mula_tabpro_v{TABLELLM_VERSION}.log', PROMPT=AUGMENTATION):
        super().__init__(llm_model, op_type, log_root, log_file, PROMPT)

    def _get_related_cols(self, func:str):
        var = re.findall(r'lambda (.*?):', func)[0]
        finds = re.findall(rf'{var}\[\'(.*?)\'\]', func) + re.findall(rf'{var}\[\"(.*?)\"\]', func)
        return finds
    
    def execute(self, data:TQAData):
        df = copy.deepcopy(data.tbl)
        table = eval(self.complete_func_str)

        if table is None or len(table) == 0:
            raise ValueError(f'E({self.type}): Empty table returned')
        if type(table) != type(pd.DataFrame()):
            raise ValueError(f'E({self.type}): Not pd.Dataframe')
        data.tbl = table

        new_col = self.args['new_column']
        # if the col value if boolean, convert it to string
        data.tbl[new_col] = data.tbl[new_col].apply(lambda x: x if type(x)==int or type(x)==float else str(x))
        # replace nan into '[n.a.]'
        data.tbl[new_col] = data.tbl[new_col].apply(lambda x: '[n.a.]' if pd.isna(x) else x)

        return data
 
    def _check_func_name(self, op_str:str):
        if not op_str.startswith(self.type):
            raise ValueError(f'E({self.type}): Please output follow the required format: Function name not found in the output. The function name should be {self.type}')

    def _parse_args(self, data: TQAData, output: str):
        op_str = parse_any_string(output).strip()
        op_str = op_str.replace('MAX_VALUE', '9999999').replace('MIN_VALUE', '-9999999')
        self._check_func_name(op_str)
        
        try:
            new_column, func = parse_two_args(op_str, 'new_column', 'func', data.tbl)
        except:
            raise ValueError(f'E(GEN_NEW_COL): Error in parsing function: {op_str}') if PRE_CHECK_GRAMMAR else None
        
        source_cols = self._get_related_cols(func)
        source_cols = list(set(source_cols))
        for col in source_cols:
            if col not in data.tbl.columns:
                raise ValueError(f'E(GEN_NEW_COL): The column {col} is not in the table')
        
        try:
            eval(func)
        except:
            raise ValueError(f'E({self.type}): Error in parsing the lambda function: {func}. The lambda function is not valid') if PRE_CHECK_GRAMMAR else None
        
        if PRE_CHECK_GRAMMAR and new_column in data.tbl.columns:
            raise ValueError(f'E({self.type}): The target column {new_column} already exists in the table')
        
        return {'new_column': new_column, 'func': func, 'source_cols': source_cols}, op_str

class ExtractColumn(GenNewCol):
    def __init__(self, llm_model='gpt-3.5-turbo', op_type=NAMES['EXT_COL'], log_root='tmp/table_llm_log', log_file=f'mula_tabpro_v{TABLELLM_VERSION}.log', PROMPT={'demo': '', 'query': '', 'head': ''}):
        super().__init__(llm_model, op_type, log_root, log_file, PROMPT)

class CalculateColumn(GenNewCol):
    def __init__(self, llm_model='gpt-3.5-turbo', op_type=NAMES['CAL_COL'], log_root='tmp/table_llm_log', log_file=f'mula_tabpro_v{TABLELLM_VERSION}.log', PROMPT={'demo': '', 'query': '', 'head': ''}):
        super().__init__(llm_model, op_type, log_root, log_file, PROMPT)

class BooleanColumn(GenNewCol):
    def __init__(self, llm_model='gpt-3.5-turbo', op_type=NAMES['BOOL_COL'], log_root='tmp/table_llm_log', log_file=f'mula_tabpro_v{TABLELLM_VERSION}.log', PROMPT={'demo': '', 'query': '', 'head': ''}):
        super().__init__(llm_model, op_type, log_root, log_file, PROMPT)

class CombineColumn(GenNewCol):
    def __init__(self, llm_model='gpt-3.5-turbo', op_type=NAMES['COMB_COL'], log_root='tmp/table_llm_log', log_file=f'mula_tabpro_v{TABLELLM_VERSION}.log', PROMPT={'demo': '', 'query': '', 'head': ''}):
        super().__init__(llm_model, op_type, log_root, log_file, PROMPT)



class _BaseEquiJoin(SimpleOperator):
    join_type = "inner"

    def __init__(
        self,
        llm_model='gpt-3.5-turbo',
        op_type=NAMES['INNER_EQUI_JOIN'],
        log_root='tmp/table_llm_log',
        log_file=f'mula_tabpro_v{TABLELLM_VERSION}.log',
        PROMPT={'demo': '', 'query': '', 'head': ''},
    ):
        super().__init__(llm_model, op_type, log_root, log_file, PROMPT)

    def _normalize_key_list(self, raw: Any, arg_name: str):
        if isinstance(raw, str):
            v = raw.strip()
            if len(v) == 0:
                raise ValueError(f"E({self.type}): `{arg_name}` cannot be empty.")
            return [v]
        if isinstance(raw, (list, tuple)):
            vals = [str(x).strip() for x in raw]
            vals = [v for v in vals if len(v) > 0]
            if len(vals) == 0:
                raise ValueError(f"E({self.type}): `{arg_name}` cannot be empty.")
            return vals
        raise ValueError(f"E({self.type}): `{arg_name}` must be a string or a list of strings.")

    def _resolve_table_name(self, raw: str, data: TQAData) -> str:
        table_columns = getattr(data, "table_columns", {}) or {}
        key = str(raw).strip().lower()
        if isinstance(table_columns, dict):
            for t in table_columns.keys():
                if str(t).strip().lower() == key:
                    return str(t)
        return str(raw).strip()

    def _load_table_from_db(self, data: TQAData, table_name: str) -> pd.DataFrame:
        db_path = str(getattr(data, "db_path", "") or "").strip()
        if len(db_path) == 0:
            raise ValueError(f"E({self.type}): Join requires `data.db_path`.")
        if len(str(table_name).strip()) == 0:
            raise ValueError(f"E({self.type}): Join requires non-empty table name.")
        safe_table = str(table_name).replace('"', '""')
        conn = sqlite3.connect(db_path)
        try:
            return pd.read_sql_query(f'SELECT * FROM "{safe_table}"', conn)
        finally:
            conn.close()

    def _prefixed(self, df: pd.DataFrame, table_name: str, alias: str = "") -> pd.DataFrame:
        out = copy.deepcopy(df)
        prefix = str(alias).strip() if isinstance(alias, str) and len(alias.strip()) > 0 else str(table_name).strip()
        out.columns = [f"{prefix}.{str(c)}" for c in out.columns]
        return out

    def _source_map_for_prefixed(self, df: pd.DataFrame, table_name: str, alias: str = "") -> Dict[str, str]:
        prefix = str(alias).strip() if isinstance(alias, str) and len(alias.strip()) > 0 else str(table_name).strip()
        return {f"{prefix}.{str(c)}": f"{str(table_name).strip()}.{str(c)}" for c in df.columns}

    def _resolve_col(self, raw_col: str, cols, table_name: str = "") -> str:
        if not isinstance(raw_col, str) or len(raw_col.strip()) == 0:
            raise ValueError(f"E({self.type}): Join key column is empty.")
        key = raw_col.strip().lower()
        lc_to_org = {str(c).strip().lower(): str(c) for c in cols}
        if key in lc_to_org:
            return lc_to_org[key]

        suffix_hits = [str(c) for c in cols if str(c).strip().lower().endswith(f".{key}")]
        if len(suffix_hits) == 1:
            return suffix_hits[0]

        if len(str(table_name).strip()) > 0:
            key_unqualified = key.split(".", 1)[1] if "." in key else key
            pref = f"{str(table_name).strip()}.{raw_col.strip()}".lower()
            for c in cols:
                c_low = str(c).strip().lower()
                if c_low == pref:
                    return str(c)
                if c_low == f"{str(table_name).strip().lower()}.{key_unqualified}":
                    return str(c)
        raise ValueError(
            f"E({self.type}): Join key column `{raw_col}` cannot be resolved from current table columns."
        )

    def _parse_args(self, data: TQAData, output: str):
        op_str = parse_any_string(output).strip().strip("`").strip()
        if op_str.lower().startswith("operator:"):
            op_str = op_str.split(":", 1)[1].strip()
        m = re.search(r"[A-Za-z_][A-Za-z0-9_]*\s*\(.*\)", op_str)
        if m is not None:
            op_str = m.group(0).strip()

        if PRE_CHECK_GRAMMAR and not op_str.startswith(self.type):
            raise ValueError(
                f"E({self.type}): Function name not found in the output. The function name should be {self.type}"
            )

        try:
            expr = ast.parse(op_str, mode="eval")
        except Exception:
            raise ValueError(f"E({self.type}): Error in parsing operator call: {op_str}")
        node = expr.body
        if not isinstance(node, ast.Call):
            raise ValueError(f"E({self.type}): Output is not a function call.")
        if not isinstance(node.func, ast.Name) or node.func.id != self.type:
            raise ValueError(f"E({self.type}): Function name should be {self.type}.")

        kw_map: Dict[str, Any] = {}
        for kw in node.keywords:
            if kw.arg is None:
                continue
            try:
                kw_map[str(kw.arg)] = ast.literal_eval(kw.value)
            except Exception:
                raise ValueError(f"E({self.type}): Invalid literal for argument `{kw.arg}`.")

        required = ["left_table", "right_table", "left_on", "right_on"]
        for arg in required:
            if arg not in kw_map:
                raise ValueError(f"E({self.type}): Missing required argument `{arg}`.")

        left_table = str(kw_map["left_table"]).strip()
        right_table = str(kw_map["right_table"]).strip()
        if len(left_table) == 0 or len(right_table) == 0:
            raise ValueError(f"E({self.type}): `left_table` and `right_table` cannot be empty.")

        left_on = self._normalize_key_list(kw_map["left_on"], "left_on")
        right_on = self._normalize_key_list(kw_map["right_on"], "right_on")
        if len(left_on) != len(right_on):
            raise ValueError(f"E({self.type}): `left_on` and `right_on` must have the same number of keys.")

        args = {
            "left_table": left_table,
            "right_table": right_table,
            "left_on": left_on if len(left_on) > 1 else left_on[0],
            "right_on": right_on if len(right_on) > 1 else right_on[0],
        }
        for alias_key in ["left_alias", "right_alias"]:
            alias_val = str(kw_map.get(alias_key, "")).strip()
            if len(alias_val) > 0:
                args[alias_key] = alias_val
        return args, op_str

    def execute(self, data: TQAData):
        left_table = self._resolve_table_name(self.args.get("left_table", ""), data)
        right_table = self._resolve_table_name(self.args.get("right_table", ""), data)
        left_alias = str(self.args.get("left_alias", "") or "").strip()
        right_alias = str(self.args.get("right_alias", "") or "").strip()
        left_prefix_name = left_alias if len(left_alias) > 0 else left_table
        right_prefix_name = right_alias if len(right_alias) > 0 else right_table
        left_keys = self._normalize_key_list(self.args.get("left_on"), "left_on")
        right_keys = self._normalize_key_list(self.args.get("right_on"), "right_on")
        if len(left_keys) != len(right_keys):
            raise ValueError(f"E({self.type}): `left_on` and `right_on` must have the same number of keys.")

        current_df = getattr(data, "tbl", None)
        current_cols = list(getattr(current_df, "columns", [])) if current_df is not None else []
        use_current_as_left = False
        use_current_as_right = False

        if current_df is not None and len(current_cols) > 0:
            left_prefix = f"{left_prefix_name}."
            right_prefix = f"{right_prefix_name}."
            has_left_cols = any(str(c).startswith(left_prefix) for c in current_cols)
            has_right_cols = any(str(c).startswith(right_prefix) for c in current_cols)

            if has_left_cols:
                try:
                    _ = [self._resolve_col(k, current_cols, table_name=left_prefix_name) for k in left_keys]
                    use_current_as_left = True
                except Exception:
                    use_current_as_left = False

            if (not use_current_as_left) and has_right_cols:
                try:
                    _ = [self._resolve_col(k, current_cols, table_name=right_prefix_name) for k in right_keys]
                    use_current_as_right = True
                except Exception:
                    use_current_as_right = False

        source_map = copy.deepcopy(getattr(data, "_column_source_map", {}) or {})
        if use_current_as_left:
            left_df = current_df
        else:
            left_raw = self._load_table_from_db(data, left_table)
            left_df = self._prefixed(left_raw, left_table, alias=left_alias)
            source_map.update(self._source_map_for_prefixed(left_raw, left_table, alias=left_alias))

        if use_current_as_right:
            right_df = current_df
        else:
            right_raw = self._load_table_from_db(data, right_table)
            right_df = self._prefixed(right_raw, right_table, alias=right_alias)
            source_map.update(self._source_map_for_prefixed(right_raw, right_table, alias=right_alias))

        left_on = [self._resolve_col(k, list(left_df.columns), table_name=left_prefix_name) for k in left_keys]
        right_on = [self._resolve_col(k, list(right_df.columns), table_name=right_prefix_name) for k in right_keys]

        joined = pd.merge(
            left_df,
            right_df,
            how=self.join_type,
            left_on=left_on,
            right_on=right_on,
        )
        data.tbl = joined
        data._column_source_map = {c: source_map.get(c, c) for c in data.tbl.columns}
        self.args["left_table"] = left_table
        self.args["right_table"] = right_table
        if len(left_alias) > 0:
            self.args["left_alias"] = left_alias
        if len(right_alias) > 0:
            self.args["right_alias"] = right_alias
        self.args["left_on"] = left_on if len(left_on) > 1 else left_on[0]
        self.args["right_on"] = right_on if len(right_on) > 1 else right_on[0]
        return data


class InnerEquiJoin(_BaseEquiJoin):
    join_type = "inner"

    def __init__(self, llm_model='gpt-3.5-turbo', op_type=NAMES['INNER_EQUI_JOIN'], log_root='tmp/table_llm_log', log_file=f'mula_tabpro_v{TABLELLM_VERSION}.log', PROMPT={'demo': '', 'query': '', 'head': ''}):
        super().__init__(llm_model, op_type, log_root, log_file, PROMPT)


class LeftEquiJoin(_BaseEquiJoin):
    join_type = "left"

    def __init__(self, llm_model='gpt-3.5-turbo', op_type=NAMES['LEFT_EQUI_JOIN'], log_root='tmp/table_llm_log', log_file=f'mula_tabpro_v{TABLELLM_VERSION}.log', PROMPT={'demo': '', 'query': '', 'head': ''}):
        super().__init__(llm_model, op_type, log_root, log_file, PROMPT)


class RightEquiJoin(_BaseEquiJoin):
    join_type = "right"

    def __init__(self, llm_model='gpt-3.5-turbo', op_type=NAMES['RIGHT_EQUI_JOIN'], log_root='tmp/table_llm_log', log_file=f'mula_tabpro_v{TABLELLM_VERSION}.log', PROMPT={'demo': '', 'query': '', 'head': ''}):
        super().__init__(llm_model, op_type, log_root, log_file, PROMPT)


class FilterColumn(SimpleOperator):
    def __init__(self, llm_model='gpt-3.5-turbo', op_type=NAMES['FILTER_COL'], log_root='tmp/table_llm_log', log_file=f'mula_tabpro_v{TABLELLM_VERSION}.log', PROMPT=AUGMENTATION):
        super().__init__(llm_model, op_type, log_root, log_file, PROMPT)

    def give_arg_val(self, columns):
        self.complete_func_str = f'{self.type}(df, columns={columns})'
        self.update_arg('columns', columns)
        self.update_arg('complete_func_str', self.complete_func_str)


class LLMCodePhysicalOp(SimpleOperator):
    def __init__(self, llm_model='gpt-3.5-turbo', op_type=NAMES['LLM_CODE_OP'], log_root='tmp/table_llm_log', log_file=f'mula_tabpro_v{TABLELLM_VERSION}.log', PROMPT=None):
        super().__init__(llm_model, op_type, log_root, log_file, PROMPT)

    def _execute_code_from_string(self, code_string, df, ret_variable='result', extra_locals=None):
        try:
            exec_globals = {
                "__builtins__": __builtins__,
                "pd": pd,
                "np": np,
                "re": re,
                "math": math,
            }
            exec_locals = {"df": df}
            if isinstance(extra_locals, dict):
                for k, v in extra_locals.items():
                    if isinstance(k, str) and len(k.strip()) > 0:
                        exec_locals[k] = copy.deepcopy(v)
            exec(code_string, exec_globals, exec_locals)
            if ret_variable in exec_locals:
                return exec_locals[ret_variable]
            if ret_variable in exec_globals:
                return exec_globals[ret_variable]
            raise ValueError(f"Variable `{ret_variable}` not found after execution.")
        except Exception as e:
            raise ValueError(f"Error executing code: {e}")
    
    def execute(self, data:TQAData):
        code = self.args['code']
        df = copy.deepcopy(data.tbl)
        extra_locals = self.args.get("extra_locals", None)
        ret_df = self._execute_code_from_string(
            code, df, ret_variable='df', extra_locals=extra_locals
        )
        # get generated cols
        new_cols = [col for col in ret_df.columns if col not in data.tbl.columns]
        if len(new_cols) > 0:
            self.args['new_column_lis'] = new_cols
        data.tbl = ret_df

        return data

    def _extract_df_read_columns(self, code: str):
        # Reads like df['col'] or df["col"].
        all_df_refs = re.findall(r"df\[['\"]([^'\"]+)['\"]\]", code)
        # Writes like df['new_col'] = ...
        df_write_refs = re.findall(r"df\[['\"]([^'\"]+)['\"]\]\s*=", code)
        read_cols = set(all_df_refs) - set(df_write_refs)
        return sorted(read_cols)

    def complete_args(self, data: TQAData, out: str, allowed_source_cols: List[str] = None):
        code = parse_any_string(out, hard_replace='Code:')
        code_op_src_cols = self._extract_df_read_columns(code)
        invalid_refs = [c for c in code_op_src_cols if c not in data.tbl.columns]
        if len(invalid_refs) > 0:
            raise ValueError(f"E: Code references unknown table columns: {invalid_refs}")

        if allowed_source_cols is not None:
            allowed = set([str(c) for c in allowed_source_cols])
            out_of_scope = [c for c in code_op_src_cols if c not in allowed]
            if len(out_of_scope) > 0:
                raise ValueError(
                    f"E: Code references column(s) outside allowed source columns: {out_of_scope}. Allowed: {sorted(list(allowed))}"
                )
        
        self.args = {'code_op_src_cols': code_op_src_cols, 'code': code}
