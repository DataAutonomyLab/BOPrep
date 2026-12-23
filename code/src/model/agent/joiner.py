import copy
import sqlite3
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .simple_agent import *


def _connect_readonly_sqlite(db_path: str):
    try:
        uri = Path(str(db_path)).resolve().as_uri() + "?mode=ro&immutable=1"
        return sqlite3.connect(uri, uri=True, timeout=30)
    except Exception:
        return sqlite3.connect(str(db_path), timeout=30)


class DeterministicJoinPhysicalOp:
    def __init__(self, args: Dict):
        self.type = "Join"
        self.args = args

    def op_string(self):
        return f"deterministic_join({self.args})"


class Joiner(SimpleAgent):
    def __init__(
        self,
        llm_name=LLM_NAME,
        chains: List = [InitOP()],
        PROMPT=AUGMENTATION,
        agent_name="joiner",
        logger_root="tmp/table_llm_log",
        logger_file=f"mula_tabpro_v{TABLELLM_VERSION}.log",
    ):
        super().__init__(
            llm_name=llm_name,
            chains=chains,
            agent_name=agent_name,
            PROMPT=PROMPT,
            logger_root=logger_root,
            logger_file=logger_file,
        )

    def _load_table_from_db(self, db_path: str, table_name: str) -> pd.DataFrame:
        if not isinstance(db_path, str) or len(db_path.strip()) == 0:
            raise ValueError("E: Join requires data.db_path for loading source tables.")
        if not isinstance(table_name, str) or len(table_name.strip()) == 0:
            raise ValueError("E: Join requires a non-empty table name.")

        safe_table = table_name.replace('"', '""')
        conn = _connect_readonly_sqlite(db_path)
        try:
            df = pd.read_sql_query(f'SELECT * FROM "{safe_table}"', conn)
        finally:
            conn.close()
        return df

    def _prefixed(self, df: pd.DataFrame, table_name: str, alias: str = "") -> pd.DataFrame:
        out = copy.deepcopy(df)
        prefix = str(alias).strip() if isinstance(alias, str) and len(alias.strip()) > 0 else str(table_name).strip()
        out.columns = [f"{prefix}.{str(c)}" for c in out.columns]
        return out

    def _source_map_for_prefixed(self, df: pd.DataFrame, table_name: str, alias: str = "") -> Dict[str, str]:
        prefix = str(alias).strip() if isinstance(alias, str) and len(alias.strip()) > 0 else str(table_name).strip()
        return {f"{prefix}.{str(c)}": f"{str(table_name).strip()}.{str(c)}" for c in df.columns}

    def _resolve_table_name(self, raw: str, data) -> str:
        table_columns = getattr(data, "table_columns", {}) or {}
        if not isinstance(table_columns, dict) or len(table_columns) == 0:
            return str(raw).strip()
        key = str(raw).strip().lower()
        for t in table_columns.keys():
            if str(t).strip().lower() == key:
                return str(t)
        return str(raw).strip()

    def _resolve_col(self, raw_col: str, cols: List[str], table_name: str = "") -> str:
        if not isinstance(raw_col, str) or len(raw_col.strip()) == 0:
            raise ValueError("E: Join key column is empty.")
        key = raw_col.strip().lower()
        lc_to_org = {str(c).strip().lower(): str(c) for c in cols}
        if key in lc_to_org:
            return lc_to_org[key]

        # Allow unqualified key match against prefixed columns like "table.col".
        suffix_hits = [c for c in cols if str(c).strip().lower().endswith(f".{key}")]
        if len(suffix_hits) == 1:
            return suffix_hits[0]

        if len(str(table_name).strip()) > 0:
            pref = f"{str(table_name).strip()}.{raw_col.strip()}".lower()
            for c in cols:
                if str(c).strip().lower() == pref:
                    return str(c)
        raise ValueError(f"E: Join key column `{raw_col}` cannot be resolved from current table columns.")

    def implement_join(self, data: TQAData, joinop: JoinOp):
        self.last_log = None
        self.err_raise_cnt = 0

        left_table = self._resolve_table_name(getattr(joinop, "left_table", ""), data)
        right_table = self._resolve_table_name(getattr(joinop, "right_table", ""), data)
        left_alias = str(getattr(joinop, "left_alias", "") or "").strip()
        right_alias = str(getattr(joinop, "right_alias", "") or "").strip()
        left_prefix_name = left_alias if len(left_alias) > 0 else left_table
        right_prefix_name = right_alias if len(right_alias) > 0 else right_table
        join_type = str(getattr(joinop, "join_type", "inner")).strip().lower()
        if join_type not in {"inner", "left", "right", "outer"}:
            join_type = "inner"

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
                    _ = self._resolve_col(
                        getattr(joinop, "left_on", ""),
                        current_cols,
                        table_name=left_prefix_name,
                    )
                    use_current_as_left = True
                except Exception:
                    use_current_as_left = False

            if (not use_current_as_left) and has_right_cols:
                try:
                    _ = self._resolve_col(
                        getattr(joinop, "right_on", ""),
                        current_cols,
                        table_name=right_prefix_name,
                    )
                    use_current_as_right = True
                except Exception:
                    use_current_as_right = False

        source_map = copy.deepcopy(getattr(data, "_column_source_map", {}) or {})
        if use_current_as_left:
            left_df = current_df
        else:
            left_raw = self._load_table_from_db(getattr(data, "db_path", ""), left_table)
            left_df = self._prefixed(left_raw, left_table, alias=left_alias)
            source_map.update(self._source_map_for_prefixed(left_raw, left_table, alias=left_alias))

        if use_current_as_right:
            right_df = current_df
        else:
            right_raw = self._load_table_from_db(getattr(data, "db_path", ""), right_table)
            right_df = self._prefixed(right_raw, right_table, alias=right_alias)
            source_map.update(self._source_map_for_prefixed(right_raw, right_table, alias=right_alias))

        left_on = self._resolve_col(getattr(joinop, "left_on", ""), list(left_df.columns), table_name=left_prefix_name)
        right_on = self._resolve_col(getattr(joinop, "right_on", ""), list(right_df.columns), table_name=right_prefix_name)

        joined = pd.merge(left_df, right_df, how=join_type, left_on=left_on, right_on=right_on)
        data.tbl = joined
        data._column_source_map = {c: source_map.get(c, c) for c in data.tbl.columns}

        op = DeterministicJoinPhysicalOp(
            args={
                "left_table": left_table,
                "right_table": right_table,
                "left_on": left_on,
                "right_on": right_on,
                "join_type": join_type,
                "left_alias": left_alias,
                "right_alias": right_alias,
            }
        )
        self.logger.log_message(msg=f"Join produced table shape={joined.shape}")
        return data, op
