import argparse
import copy
import importlib.util
import json
import os
import pickle
import random
import re
import sqlite3
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from langchain_core.prompts import (
    ChatPromptTemplate,
    HumanMessagePromptTemplate,
)
from langchain_openai import OpenAIEmbeddings


DEFAULT_DEV_DB_PATH = "dev/dev_databases"
DEFAULT_DEV_JSON_PATH = "dev/dev.json"
DEFAULT_EMBEDDING_MODEL = "text-embedding-ada-002"
DEFAULT_MASK_CACHE_DIR = "tmp/mcs_sql_cache"


TABLE_LINKING_PROMPT_TEMPLATE = """
### Given a database schema, question, and knowledge evidence, extract a list of
tables that should be referenced to convert the question into SQL.
### SQLite SQL tables, with their properties:
{schema_text}
### Question: {question}
### Knowledge Evidence: {hint}
You need to not only select the required tables, but also explain in detail why each
table is needed.
Your answer should strictly follow the following json format.
{{
"reasoning": "", // The reason for choosing each table.
"tables": [], // List of selected tables.
}}
### Your Answer:
"""


COLUMN_LINKING_PROMPT_TEMPLATE = """
### Given a database schema, question, and knowledge evidence, extract a list of
columns that should be referenced to convert the question into SQL.
### SQLite SQL tables, with their properties:
{schema_text}
### Question: {question}
### Knowledge Evidence: {hint}
You need to not only select the required columns, but also explain in detail why
each column is needed.
Your answer should strictly follow the following json format.
{{
"reasoning": "", // The reason for choosing each column.
"columns": ["table_name_i.column_name_j", ...], // List of selected columns
}}
### Your Answer:
"""


QUESTION_MASKING_PROMPT_TEMPLATE = """
### Given a DB schema and a question, mask the table name, column name, and values
in the question.
<example1>
### SQLite SQL tables, with their properties:
# customers ( CustomerID: integer, Segment: text, Currency: text )
# gasstations ( GasStationID: integer, ChainID: integer, Country: text, Segment: text )
# products ( ProductID: integer, Description: text )
# transactions_1k ( TransactionID: integer, Date: date, Time: text, CustomerID: integer, CardID: integer, GasStationID: integer, ProductID: integer, Amount: integer, Price: real )
# yearmonth ( CustomerID: integer, Date: text, Consumption: real )
### Question: For all the people who paid more than 29.00 per unit of product id No .5. Give their consumption status in the August of 2012.
### Masked Question: For all the [TABLE] who paid more than [VALUE] per unit of [COLUMN] [VALUE]. Give their consumption status in the [VALUE].
</example1>
<example2>
### SQLite SQL tables, with their properties:
# customers ( CustomerID: integer, Segment: text, Currency: text )
# gasstations ( GasStationID: integer, ChainID: integer, Country: text, Segment: text )
# products ( ProductID: integer, Description: text )
# transactions_1k ( TransactionID: integer, Date: date, Time: text, CustomerID: integer, CardID: integer, GasStationID: integer, ProductID: integer, Amount: integer, Price: real )
# yearmonth ( CustomerID: integer, Date: text, Consumption: real )
### Question: How much did customer 6 consume in total between August and November 2013?
### Masked Question: How much did [TABLE] [VALUE] consume in total between [VALUE] and [VALUE]?
</example2>
<example3>
### SQLite SQL tables, with their properties:
# drivers ( driverId: integer, driverRef: text, number: integer, code: text, forename: text, surname: text, dob: date, nationality: text, url: text )
### Question: How many Australian drivers who were born in 1980?
### Masked Question: How many [VALUE] [TABLE] who were born in [VALUE]?
</example3>

### SQLite SQL tables, with their properties:
{schema_text}
### Question: {question}
### Knowledge Evidence: {hint}
### Masked Question:
"""


SQL_GENERATION_PROMPT_TEMPLATE = """
### Given a database schema, question, and knowledge evidence, generate the correct
sqlite SQL query for the question.
<examples>
{fewshot_examples}
</examples>

### SQLite SQL tables, with their properties:
{schema_text}
### The type and description of each column:
{column_info_text}
### Sample rows of each table in csv format:
{sample_rows_text}
### Question: {question}
### Knowledge Evidence: {hint}
You need to not only create the SQL, but also provide the detailed reasoning steps
required to create the SQL. Your answer should strictly follow the following
json format:
{{
"reasoning": "", // The reasoning steps for generating SQL.
"sql": "", // The final generated SQL.
}}
### Your Answer:
"""


SQL_SELECTION_PROMPT_TEMPLATE = """
### When a DB schema, a question, and a knowledge evidence are given, and up to
three SQLite queries expressing the question are given, please choose the most
accurate SQL based on the Checklist.
<examples>
{fewshot_examples}
</examples>

### SQLite SQL tables, with their properties:
{schema_text}
### The type and description of each column:
{column_info_text}
### Sample rows of each table in csv format:
{sample_rows_text}
### Question: {question}
### Knowledge Evidence: {hint}
### Candidate SQLs:
{candidate_sqls_text}
### Checklist:
1. The SQL should accurately represent the question.
2. The SQL should accurately use the given knowledge evidence.
3. The SELECT clause should not include any additional columns that are not included in the question.
4. The order of columns in the SELECT clause must be the same as the order in the question.
5. Check if the operations are being performed correctly according to the column type.
### Instruction:
- If the first SQL satisfies all the conditions of the checklist, please choose the first SQL. If not, move on to the next SQL.
- If there's no SQL that satisfies all the requirements on the checklist, just choose the first SQL.
- Provide a detailed step-by-step explanation following the order of the checklist when checking whether each SQL satisfies the checklist.
- Your answer should strictly follow the following json format.
{{
"reasoning": "", // The reasoning steps for choosing the best SQL.
"sql": "", // The final chosen SQL.
}}
### Your Answer:
"""


_DIN_SQL_MOD = None
_EMBEDDER = None
_TRAIN_CORPUS_CACHE: Dict[str, List[Dict[str, Any]]] = {}
_TRAIN_EMBED_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}


def _load_din_sql_module():
    global _DIN_SQL_MOD
    if _DIN_SQL_MOD is not None:
        return _DIN_SQL_MOD

    mod_path = os.path.join(os.path.dirname(__file__), "DIN-SQL_BIRD.py")
    spec = importlib.util.spec_from_file_location("src.model.qamodel._din_sql_bird_for_mcs", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load DIN-SQL module from: {mod_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _DIN_SQL_MOD = module
    return _DIN_SQL_MOD


def _safe_json_dict(text: str) -> Dict[str, Any]:
    if not isinstance(text, str):
        return {}
    txt = text.strip()
    if len(txt) == 0:
        return {}
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    for m in re.finditer(r"\{[\s\S]*?\}", txt):
        chunk = m.group(0)
        try:
            obj = json.loads(chunk)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return {}


def _quote_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _normalize_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", str(sql).strip()).strip("; ").lower()


def _extract_sql_from_text(text: str) -> str:
    din_mod = _load_din_sql_module()
    obj = _safe_json_dict(text)
    if isinstance(obj, dict):
        sql = str(obj.get("sql", "")).strip()
        if len(sql) > 0:
            return sql
    m = re.search(r"```sql\s*([\s\S]*?)```", str(text), flags=re.IGNORECASE)
    if m is not None:
        s = str(m.group(1)).strip()
        if len(s) > 0:
            return s
    try:
        sql = din_mod.extract_sql_query(str(text))
        if sql is not None and len(str(sql).strip()) > 0:
            return str(sql).strip()
    except Exception:
        pass
    return ""


def _extract_masked_question(mask_output: str) -> str:
    txt = str(mask_output)
    m = re.search(r"Masked Question\s*:\s*(.*)", txt, flags=re.IGNORECASE)
    if m is not None:
        return str(m.group(1)).strip()
    lines = [str(x).strip() for x in txt.splitlines() if len(str(x).strip()) > 0]
    if len(lines) == 0:
        return ""
    return lines[-1]


def _schema_meta_from_sqlite(db_uri: str) -> Dict[str, Any]:
    conn = sqlite3.connect(db_uri)
    try:
        tables = []
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        for row in cur.fetchall():
            t = str(row[0])
            cols = []
            col_cur = conn.execute(f"PRAGMA table_info({_quote_ident(t)})")
            for c in col_cur.fetchall():
                cols.append({"name": str(c[1]), "type": str(c[2] or "")})
            tables.append({"name": t, "columns": cols})

        fks = []
        for t in tables:
            fk_cur = conn.execute(f"PRAGMA foreign_key_list({_quote_ident(t['name'])})")
            for fk in fk_cur.fetchall():
                fks.append(
                    {
                        "from_table": str(t["name"]),
                        "from_col": str(fk[3]),
                        "to_table": str(fk[2]),
                        "to_col": str(fk[4]),
                    }
                )
    finally:
        conn.close()
    return {"tables": tables, "foreign_keys": fks}


def _schema_text_for_prompt(
    schema_meta: Dict[str, Any],
    table_order: Optional[List[str]] = None,
    col_order_map: Optional[Dict[str, List[str]]] = None,
    allowed_tables: Optional[set] = None,
) -> str:
    table_map = {str(t["name"]): t for t in schema_meta.get("tables", [])}
    names = table_order if isinstance(table_order, list) else list(table_map.keys())
    lines: List[str] = []
    for t in names:
        if t not in table_map:
            continue
        if isinstance(allowed_tables, set) and t not in allowed_tables:
            continue
        cols = [str(c.get("name", "")) for c in table_map[t].get("columns", [])]
        if isinstance(col_order_map, dict) and t in col_order_map:
            order = [x for x in col_order_map[t] if x in cols]
            seen = set(order)
            order.extend([x for x in cols if x not in seen])
            cols = order
        lines.append(f"# {t} ( {', '.join(cols)} )")
    lines.append("#")
    for fk in schema_meta.get("foreign_keys", []):
        ft = str(fk.get("from_table", ""))
        tt = str(fk.get("to_table", ""))
        if isinstance(allowed_tables, set) and (ft not in allowed_tables or tt not in allowed_tables):
            continue
        lines.append(f"# {ft}.{fk.get('from_col', '')} = {tt}.{fk.get('to_col', '')}")
    return "\n".join(lines).strip()


def _randomized_schema_text(schema_meta: Dict[str, Any], allowed_tables: Optional[set], rnd: random.Random) -> str:
    tables = [str(t["name"]) for t in schema_meta.get("tables", []) if not isinstance(allowed_tables, set) or str(t["name"]) in allowed_tables]
    rnd.shuffle(tables)
    col_order_map = {}
    for t in schema_meta.get("tables", []):
        name = str(t["name"])
        if name not in tables:
            continue
        cols = [str(c.get("name", "")) for c in t.get("columns", [])]
        rnd.shuffle(cols)
        col_order_map[name] = cols
    return _schema_text_for_prompt(schema_meta, table_order=tables, col_order_map=col_order_map, allowed_tables=allowed_tables)


def _load_column_descriptions(db_descriptions_dir: str) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    if not isinstance(db_descriptions_dir, str) or len(db_descriptions_dir.strip()) == 0:
        return out
    if not os.path.isdir(db_descriptions_dir):
        return out
    try:
        files = [x for x in os.listdir(db_descriptions_dir) if str(x).lower().endswith(".csv")]
    except Exception:
        return out
    for fn in files:
        table = str(fn).rsplit(".", 1)[0]
        path = os.path.join(db_descriptions_dir, fn)
        try:
            df = pd.read_csv(path, encoding="latin-1")
        except Exception:
            continue
        out.setdefault(table, {})
        for _, row in df.iterrows():
            try:
                col = str(row.iloc[0]).strip()
                if len(col) == 0:
                    continue
                desc = str(row.iloc[2]).strip() if len(row) > 2 else ""
                val_desc = str(row.iloc[4]).strip() if len(row) > 4 else ""
                txt = desc if len(val_desc) == 0 else f"{desc}; value description -> {val_desc}"
                out[table][col] = txt.strip()
            except Exception:
                continue
    return out


def _column_info_text(schema_meta: Dict[str, Any], desc_map: Dict[str, Dict[str, str]], selected_columns: set, selected_tables: set) -> str:
    lines: List[str] = []
    for t in schema_meta.get("tables", []):
        table = str(t.get("name", ""))
        if table not in selected_tables:
            continue
        lines.append(f"# [{table}]")
        for c in t.get("columns", []):
            col = str(c.get("name", ""))
            dotted = f"{table}.{col}"
            if dotted not in selected_columns:
                continue
            ctype = str(c.get("type", "")).strip().lower() or "text"
            desc = str(desc_map.get(table, {}).get(col, "")).strip()
            if len(desc) > 0:
                lines.append(f"- {col} ({ctype}): {desc}")
            else:
                lines.append(f"- {col} ({ctype})")
    return "\n".join(lines).strip()


def _sample_rows_text(db_uri: str, selected_tables: List[str], selected_columns: set, limit: int = 3) -> str:
    conn = sqlite3.connect(db_uri)
    try:
        blocks: List[str] = []
        for table in selected_tables:
            cols_cur = conn.execute(f"PRAGMA table_info({_quote_ident(table)})")
            table_cols = [str(x[1]) for x in cols_cur.fetchall()]
            keep_cols = [c for c in table_cols if f"{table}.{c}" in selected_columns]
            if len(keep_cols) == 0:
                keep_cols = table_cols
            if len(keep_cols) == 0:
                continue
            select_cols = ", ".join([_quote_ident(c) for c in keep_cols])
            q = f"SELECT {select_cols} FROM {_quote_ident(table)} LIMIT {int(limit)}"
            try:
                df = pd.read_sql_query(q, conn)
            except Exception:
                continue
            blocks.append(f"# [{table}]")
            blocks.append(df.to_csv(index=False).strip())
    finally:
        conn.close()
    return "\n".join(blocks).strip()


def _parse_table_list(text: str, valid_tables: set) -> List[str]:
    obj = _safe_json_dict(text)
    vals = []
    if isinstance(obj, dict):
        v = obj.get("tables", obj.get("answer", []))
        if isinstance(v, list):
            vals = [str(x).strip() for x in v]
    out = []
    for x in vals:
        if x in valid_tables and x not in out:
            out.append(x)
    return out


def _parse_column_list(text: str, valid_dotted: set) -> List[str]:
    obj = _safe_json_dict(text)
    vals = []
    if isinstance(obj, dict):
        v = obj.get("columns", obj.get("answer", []))
        if isinstance(v, list):
            vals = [str(x).strip().strip("`").strip('"').strip("'") for x in v]
    out = []
    for x in vals:
        if x in valid_dotted and x not in out:
            out.append(x)
    return out


def _read_key_file() -> str:
    din_mod = _load_din_sql_module()
    key_file = str(getattr(din_mod, "_KEY_FILE", "openai_keys.txt")).strip()
    if not os.path.exists(key_file):
        raise ValueError(f"E: key file not found: {key_file}")
    with open(key_file, "r", encoding="utf-8") as f:
        for line in f:
            s = str(line).strip()
            if len(s) == 0 or s.startswith("#"):
                continue
            return s
    raise ValueError(f"E: no API key found in key file: {key_file}")


def _get_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL):
    global _EMBEDDER
    if _EMBEDDER is not None:
        return _EMBEDDER
    api_key = _read_key_file()
    _EMBEDDER = OpenAIEmbeddings(model=model_name, api_key=api_key)
    return _EMBEDDER


def _cosine_scores(query_vec: List[float], matrix: List[List[float]]) -> List[float]:
    import math
    qn = math.sqrt(sum([float(x) * float(x) for x in query_vec])) + 1e-12
    out = []
    for v in matrix:
        vn = math.sqrt(sum([float(x) * float(x) for x in v])) + 1e-12
        dot = sum([float(a) * float(b) for a, b in zip(query_vec, v)])
        out.append(dot / (qn * vn))
    return out


def _infer_bird_root(data: Any) -> str:
    try:
        import global_values as gv
        cand = str(getattr(gv, "BIRD_DATA_PATH", "")).strip()
        if len(cand) > 0 and os.path.isdir(cand):
            return cand
    except Exception:
        pass
    db_path = str(getattr(data, "db_path", "")).strip()
    if len(db_path) == 0:
        return ""
    norm = os.path.normpath(db_path)
    parts = norm.split(os.sep)
    low = [p.lower() for p in parts]
    if "bird" in low:
        idx = low.index("bird")
        return os.sep.join(parts[: idx + 1])
    return ""


def _load_bird_train_corpus(bird_root: str) -> List[Dict[str, Any]]:
    key = os.path.normpath(str(bird_root))
    if key in _TRAIN_CORPUS_CACHE:
        return _TRAIN_CORPUS_CACHE[key]

    if len(key.strip()) == 0:
        _TRAIN_CORPUS_CACHE[key] = []
        return []
    q_path = os.path.join(key, "train", "train.json")
    if not os.path.exists(q_path):
        _TRAIN_CORPUS_CACHE[key] = []
        return []
    with open(q_path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    out: List[Dict[str, Any]] = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            continue
        db_id = str(r.get("db_id", "")).strip()
        if len(db_id) == 0:
            continue
        out.append(
            {
                "id": str(r.get("question_id", i)),
                "question": str(r.get("question", "")),
                "hint": str(r.get("evidence", "")),
                "sql": str(r.get("SQL", "")),
                "db_id": db_id,
                "db_path": os.path.join(key, "train", "train_databases", db_id, f"{db_id}.sqlite"),
            }
        )
    _TRAIN_CORPUS_CACHE[key] = out
    return out


def _ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)


def _embedding_cache_key(bird_root: str, embedding_model: str) -> Tuple[str, str]:
    return (os.path.normpath(str(bird_root)), str(embedding_model))


def _load_or_build_train_embeddings(
    bird_root: str,
    corpus: List[Dict[str, Any]],
    llm_name: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> Dict[str, Any]:
    key = _embedding_cache_key(bird_root, embedding_model)
    if key in _TRAIN_EMBED_CACHE:
        return _TRAIN_EMBED_CACHE[key]

    _ensure_dir(DEFAULT_MASK_CACHE_DIR)
    cache_slug = re.sub(r"[^0-9a-zA-Z]+", "_", os.path.normpath(bird_root)).strip("_")
    emb_path = os.path.join(DEFAULT_MASK_CACHE_DIR, f"emb_{cache_slug}_{embedding_model.replace('-', '_')}.pkl")
    mask_path = os.path.join(DEFAULT_MASK_CACHE_DIR, f"masked_{cache_slug}.json")

    masked_map: Dict[str, str] = {}
    if os.path.exists(mask_path):
        try:
            with open(mask_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if isinstance(payload, dict):
                masked_map = {str(k): str(v) for k, v in payload.items()}
        except Exception:
            masked_map = {}

    if os.path.exists(emb_path):
        try:
            with open(emb_path, "rb") as f:
                payload = pickle.load(f)
            if isinstance(payload, dict):
                _TRAIN_EMBED_CACHE[key] = payload
                return payload
        except Exception:
            pass

    din_mod = _load_din_sql_module()
    mask_prompt = ChatPromptTemplate.from_messages([HumanMessagePromptTemplate.from_template(QUESTION_MASKING_PROMPT_TEMPLATE)])
    chat = din_mod._build_chat(llm_name=llm_name, temperature=0.0, max_tokens=256)
    usage_dummy = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_calls": 0}
    schema_text_cache: Dict[str, str] = {}

    updated = False
    for rec in corpus:
        rid = str(rec.get("id", ""))
        if rid in masked_map and len(masked_map[rid].strip()) > 0:
            continue
        db_path = str(rec.get("db_path", ""))
        if db_path in schema_text_cache:
            schema_text = schema_text_cache[db_path]
        else:
            try:
                schema_meta = _schema_meta_from_sqlite(db_path)
                schema_text = _schema_text_for_prompt(schema_meta)
            except Exception:
                schema_text = ""
            schema_text_cache[db_path] = schema_text
        raw = din_mod._run_prompt(
            chat,
            mask_prompt,
            usage_acc=usage_dummy,
            schema_text=schema_text,
            question=str(rec.get("question", "")),
            hint=str(rec.get("hint", "")),
        )
        masked = _extract_masked_question(raw)
        if len(masked.strip()) == 0:
            masked = str(rec.get("question", ""))
        masked_map[rid] = masked
        updated = True
    if updated:
        with open(mask_path, "w", encoding="utf-8") as f:
            json.dump(masked_map, f, ensure_ascii=False)

    embedder = _get_embedder(model_name=embedding_model)
    questions = [str(x.get("question", "")) for x in corpus]
    masked_questions = [str(masked_map.get(str(x.get("id", "")), str(x.get("question", "")))) for x in corpus]
    q_emb = embedder.embed_documents(questions) if len(questions) > 0 else []
    m_emb = embedder.embed_documents(masked_questions) if len(masked_questions) > 0 else []
    payload = {
        "questions": questions,
        "masked_questions": masked_questions,
        "question_embeddings": q_emb,
        "masked_embeddings": m_emb,
    }
    with open(emb_path, "wb") as f:
        pickle.dump(payload, f)
    _TRAIN_EMBED_CACHE[key] = payload
    return payload


def _pick_fewshot_prompt_sets(
    question: str,
    masked_question: str,
    corpus: List[Dict[str, Any]],
    emb_payload: Dict[str, Any],
    k: int = 20,
) -> List[List[Dict[str, Any]]]:
    embedder = _get_embedder()
    qv = embedder.embed_query(str(question))
    mv = embedder.embed_query(str(masked_question))
    q_scores = _cosine_scores(qv, emb_payload.get("question_embeddings", []))
    m_scores = _cosine_scores(mv, emb_payload.get("masked_embeddings", []))

    q_idx = sorted(list(range(len(q_scores))), key=lambda i: q_scores[i], reverse=True)[: max(1, int(k))]
    m_idx = sorted(list(range(len(m_scores))), key=lambda i: m_scores[i], reverse=True)[: max(1, int(k))]

    def _idx_to_examples(indices: List[int]) -> List[Dict[str, Any]]:
        out = []
        seen = set()
        for i in indices:
            if i < 0 or i >= len(corpus):
                continue
            rid = str(corpus[i].get("id", ""))
            if rid in seen:
                continue
            seen.add(rid)
            out.append(corpus[i])
            if len(out) >= int(k):
                break
        return out

    q_only = _idx_to_examples(q_idx)
    m_only = _idx_to_examples(m_idx)
    half = max(1, int(k) // 2)
    q_half = q_idx[:half]
    m_half = m_idx[:half]
    mix_concat = _idx_to_examples(q_half + m_half)
    mix_alt = _idx_to_examples([x for pair in zip(q_idx, m_idx) for x in pair])
    mix_alt_rev = _idx_to_examples([x for pair in zip(m_idx, q_idx) for x in pair])
    return [q_only, m_only, mix_concat, mix_alt, mix_alt_rev]


def _format_fewshot_examples(examples: List[Dict[str, Any]]) -> str:
    blocks = []
    for ex in examples:
        q = str(ex.get("question", "")).replace("\n", " ").strip()
        h = str(ex.get("hint", "")).replace("\n", " ").strip()
        s = str(ex.get("sql", "")).replace("\n", " ").strip()
        blocks.append(f"# Question: {q}\n# Knowledge Evidence: {h}\n# Gold SQL: {s}")
    return "\n\n".join(blocks).strip()


def _schema_linking_pipeline(
    chat,
    token_cost: Dict[str, int],
    schema_meta: Dict[str, Any],
    question: str,
    hint: str,
    table_prompt: ChatPromptTemplate,
    column_prompt: ChatPromptTemplate,
    pt: int,
    pc: int,
    n: int,
) -> Dict[str, Any]:
    din_mod = _load_din_sql_module()
    valid_tables = {str(t.get("name", "")) for t in schema_meta.get("tables", [])}
    table_outputs = []
    selected_tables = set()
    rnd = random.Random(42)

    for i in range(max(1, int(pt))):
        schema_text = _randomized_schema_text(schema_meta, allowed_tables=None, rnd=random.Random(rnd.randint(0, 10_000_000)))
        for _ in range(max(1, int(n))):
            out = din_mod._run_prompt(
                chat,
                table_prompt,
                usage_acc=token_cost,
                schema_text=schema_text,
                question=str(question),
                hint=str(hint),
            )
            parsed = _parse_table_list(out, valid_tables=valid_tables)
            table_outputs.append({"prompt_idx": i + 1, "raw_output": str(out), "tables": parsed})
            for t in parsed:
                selected_tables.add(t)

    if len(selected_tables) == 0:
        selected_tables = set(valid_tables)

    valid_dotted = set()
    for t in schema_meta.get("tables", []):
        name = str(t.get("name", ""))
        if name not in selected_tables:
            continue
        for c in t.get("columns", []):
            valid_dotted.add(f"{name}.{c.get('name', '')}")

    column_outputs = []
    selected_columns = set()
    for i in range(max(1, int(pc))):
        schema_text = _randomized_schema_text(
            schema_meta,
            allowed_tables=selected_tables,
            rnd=random.Random(rnd.randint(0, 10_000_000)),
        )
        for _ in range(max(1, int(n))):
            out = din_mod._run_prompt(
                chat,
                column_prompt,
                usage_acc=token_cost,
                schema_text=schema_text,
                question=str(question),
                hint=str(hint),
            )
            parsed = _parse_column_list(out, valid_dotted=valid_dotted)
            column_outputs.append({"prompt_idx": i + 1, "raw_output": str(out), "columns": parsed})
            for c in parsed:
                selected_columns.add(c)

    if len(selected_columns) == 0:
        selected_columns = set(valid_dotted)

    return {
        "tables": sorted(list(selected_tables)),
        "columns": sorted(list(selected_columns)),
        "table_linking_outputs": table_outputs,
        "column_linking_outputs": column_outputs,
    }


def _execute_sql_with_runtime(db_uri: str, sql_query: str) -> Dict[str, Any]:
    din_mod = _load_din_sql_module()
    t0 = time.perf_counter()
    try:
        pred_err, pred_answer, executed_sql = din_mod._execute_sql_for_answer(db_uri, sql_query)
        return {
            "ok": len(str(pred_err).strip()) == 0,
            "error": str(pred_err),
            "pred_answer": str(pred_answer),
            "executed_sql": str(executed_sql),
            "runtime": float(time.perf_counter() - t0),
        }
    except Exception as e:
        return {
            "ok": False,
            "error": str(e),
            "pred_answer": "",
            "executed_sql": str(sql_query),
            "runtime": float(time.perf_counter() - t0),
        }


def mcs_sql_predict_one(
    question: str,
    db_uri: str,
    hint: str = "",
    db_descriptions_dir: str = "",
    llm_name: str = "gpt-4o-mini",
    temperature: float = 1.0,
    max_tokens: int = 1024,
    pt: int = 3,
    pc: int = 3,
    n_schema: int = 20,
    pq: int = 5,
    n_generation: int = 20,
    fewshot_k: int = 20,
    confidence_threshold: float = 0.2,
    n_selection: int = 20,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    chat=None,
) -> Dict[str, Any]:
    din_mod = _load_din_sql_module()
    t0 = time.time()
    token_cost = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "num_calls": 0}

    if not isinstance(db_uri, str) or len(db_uri.strip()) == 0:
        raise ValueError("db_uri is required")
    if not os.path.exists(db_uri):
        raise FileNotFoundError(f"E: sqlite db not found: {db_uri}")

    table_prompt = ChatPromptTemplate.from_messages([HumanMessagePromptTemplate.from_template(TABLE_LINKING_PROMPT_TEMPLATE)])
    column_prompt = ChatPromptTemplate.from_messages([HumanMessagePromptTemplate.from_template(COLUMN_LINKING_PROMPT_TEMPLATE)])
    mask_prompt = ChatPromptTemplate.from_messages([HumanMessagePromptTemplate.from_template(QUESTION_MASKING_PROMPT_TEMPLATE)])
    generation_prompt = ChatPromptTemplate.from_messages([HumanMessagePromptTemplate.from_template(SQL_GENERATION_PROMPT_TEMPLATE)])
    selection_prompt = ChatPromptTemplate.from_messages([HumanMessagePromptTemplate.from_template(SQL_SELECTION_PROMPT_TEMPLATE)])

    schema_meta = _schema_meta_from_sqlite(db_uri)
    desc_map = _load_column_descriptions(db_descriptions_dir)

    main_chat = chat if chat is not None else din_mod._build_chat(
        llm_name=llm_name,
        temperature=float(temperature),
        max_tokens=int(max_tokens),
    )

    linking = _schema_linking_pipeline(
        chat=main_chat,
        token_cost=token_cost,
        schema_meta=schema_meta,
        question=str(question),
        hint=str(hint),
        table_prompt=table_prompt,
        column_prompt=column_prompt,
        pt=int(pt),
        pc=int(pc),
        n=int(n_schema),
    )
    selected_tables = linking["tables"]
    selected_columns = set(linking["columns"])
    selected_table_set = set(selected_tables)

    schema_text = _schema_text_for_prompt(schema_meta, table_order=selected_tables, allowed_tables=selected_table_set)
    column_info_text = _column_info_text(schema_meta, desc_map, selected_columns=selected_columns, selected_tables=selected_table_set)
    sample_rows_text = _sample_rows_text(db_uri, selected_tables=selected_tables, selected_columns=selected_columns, limit=3)

    # Question masking and few-shot retrieval (paper B.2 + Section 3.2.1).
    masked_question_raw = din_mod._run_prompt(
        main_chat,
        mask_prompt,
        usage_acc=token_cost,
        schema_text=schema_text,
        question=str(question),
        hint=str(hint),
    )
    masked_question = _extract_masked_question(masked_question_raw)
    if len(masked_question.strip()) == 0:
        masked_question = str(question)

    bird_root = _infer_bird_root(type("TmpObj", (), {"db_path": db_uri})())
    train_corpus = _load_bird_train_corpus(bird_root)
    if len(train_corpus) > 0:
        emb_payload = _load_or_build_train_embeddings(
            bird_root=bird_root,
            corpus=train_corpus,
            llm_name=llm_name,
            embedding_model=embedding_model,
        )
        prompt_sets = _pick_fewshot_prompt_sets(
            question=str(question),
            masked_question=str(masked_question),
            corpus=train_corpus,
            emb_payload=emb_payload,
            k=int(fewshot_k),
        )
    else:
        prompt_sets = [[] for _ in range(max(1, int(pq)))]

    if len(prompt_sets) < int(pq):
        while len(prompt_sets) < int(pq):
            prompt_sets.append(copy.deepcopy(prompt_sets[-1] if len(prompt_sets) > 0 else []))
    prompt_sets = prompt_sets[: max(1, int(pq))]

    candidate_raw_outputs: List[Dict[str, Any]] = []
    for prompt_idx, examples in enumerate(prompt_sets, start=1):
        fewshot_examples = _format_fewshot_examples(examples)
        for _ in range(max(1, int(n_generation))):
            out = din_mod._run_prompt(
                main_chat,
                generation_prompt,
                usage_acc=token_cost,
                fewshot_examples=fewshot_examples,
                schema_text=schema_text,
                column_info_text=column_info_text,
                sample_rows_text=sample_rows_text,
                question=str(question),
                hint=str(hint),
            )
            sql = _extract_sql_from_text(out)
            if len(sql.strip()) == 0:
                continue
            sql = re.sub(r"\s+", " ", sql).strip()
            candidate_raw_outputs.append(
                {"prompt_idx": prompt_idx, "raw_output": str(out), "sql": sql, "fewshot_count": len(examples)}
            )

    deduped_sql_map: Dict[str, Dict[str, Any]] = {}
    for rec in candidate_raw_outputs:
        k = _normalize_sql(rec["sql"])
        if len(k) == 0 or k in deduped_sql_map:
            continue
        deduped_sql_map[k] = rec

    candidates_exec = []
    valid_candidates = []
    for rec in deduped_sql_map.values():
        info = _execute_sql_with_runtime(db_uri=db_uri, sql_query=rec["sql"])
        item = {
            "sql": rec["sql"],
            "prompt_idx": rec["prompt_idx"],
            "ok": bool(info["ok"]),
            "error": str(info["error"]),
            "pred_answer": str(info["pred_answer"]),
            "runtime": float(info["runtime"]),
            "executed_sql": str(info["executed_sql"]),
        }
        candidates_exec.append(item)
        if bool(item["ok"]):
            valid_candidates.append(item)

    grouped_best: Dict[str, Dict[str, Any]] = {}
    answer_counts = Counter([str(x["pred_answer"]) for x in valid_candidates])
    total_valid = float(len(valid_candidates))
    for c in valid_candidates:
        ans = str(c["pred_answer"])
        cur = grouped_best.get(ans, None)
        if cur is None or float(c["runtime"]) < float(cur["runtime"]):
            grouped_best[ans] = c

    filtered_candidates = []
    for ans, c in grouped_best.items():
        conf = (float(answer_counts.get(ans, 0)) / total_valid) if total_valid > 0 else 0.0
        cc = dict(c)
        cc["confidence"] = conf
        cc["confidence_count"] = int(answer_counts.get(ans, 0))
        filtered_candidates.append(cc)

    filtered_candidates.sort(key=lambda x: (-float(x["confidence"]), float(x["runtime"])))
    refined = [x for x in filtered_candidates if float(x["confidence"]) >= float(confidence_threshold)]
    if len(refined) == 0:
        refined = filtered_candidates[:]
    refined = refined[:3]

    selection_outputs = []
    final_sql = ""
    final_pred_answer = ""
    final_error = ""
    final_executed_sql = ""
    votes: Counter = Counter()

    if len(refined) == 0:
        if len(candidates_exec) > 0:
            pick = candidates_exec[0]
            final_sql = str(pick["sql"])
            final_pred_answer = str(pick["pred_answer"])
            final_error = str(pick["error"])
            final_executed_sql = str(pick.get("executed_sql", final_sql))
        else:
            final_sql = "SELECT 1"
            final_pred_answer = ""
            final_error = "E: no valid candidate generated."
            final_executed_sql = final_sql
    elif len(refined) == 1:
        pick = refined[0]
        final_sql = str(pick["sql"])
        final_pred_answer = str(pick["pred_answer"])
        final_error = str(pick["error"])
        final_executed_sql = str(pick.get("executed_sql", final_sql))
    else:
        fewshot_examples_for_selection = _format_fewshot_examples(prompt_sets[0] if len(prompt_sets) > 0 else [])
        candidate_sqls_text = "\n".join([f"{i + 1}. {x['sql']}" for i, x in enumerate(refined)])
        sql_to_idx = {_normalize_sql(x["sql"]): i for i, x in enumerate(refined)}
        for _ in range(max(1, int(n_selection))):
            out = din_mod._run_prompt(
                main_chat,
                selection_prompt,
                usage_acc=token_cost,
                fewshot_examples=fewshot_examples_for_selection,
                schema_text=schema_text,
                column_info_text=column_info_text,
                sample_rows_text=sample_rows_text,
                question=str(question),
                hint=str(hint),
                candidate_sqls_text=candidate_sqls_text,
            )
            chosen_sql = _extract_sql_from_text(out)
            idx = sql_to_idx.get(_normalize_sql(chosen_sql), None)
            if idx is None:
                obj = _safe_json_dict(out)
                sql_f = str(obj.get("sql", "")).strip()
                idx = sql_to_idx.get(_normalize_sql(sql_f), None)
            if idx is not None:
                votes[int(idx)] += 1
            selection_outputs.append({"raw_output": str(out), "selected_index": (None if idx is None else int(idx) + 1)})

        best_idx = 0
        if len(votes) > 0:
            best_idx = sorted(votes.items(), key=lambda x: (-x[1], x[0]))[0][0]
        pick = refined[int(best_idx)]
        final_sql = str(pick["sql"])
        final_pred_answer = str(pick["pred_answer"])
        final_error = str(pick["error"])
        final_executed_sql = str(pick.get("executed_sql", final_sql))

    out = {
        "final_sql": str(final_sql),
        "executed_sql": str(final_executed_sql),
        "pred_answer": str(final_pred_answer),
        "pred_error": str(final_error),
        "schema_linking": json.dumps(
            {"tables": linking["tables"], "columns": linking["columns"]},
            ensure_ascii=False,
        ),
        "classification": json.dumps(
            {"masked_question": masked_question, "prompt_set_count": len(prompt_sets)},
            ensure_ascii=False,
        ),
        "sql_generation": json.dumps(
            [{"prompt_idx": x["prompt_idx"], "sql": x["sql"]} for x in candidate_raw_outputs],
            ensure_ascii=False,
        ),
        "self_correction": json.dumps(
            {"selection_votes": {str(k + 1): int(v) for k, v in votes.items()}},
            ensure_ascii=False,
        ),
        "schema_links": linking["columns"],
        "db_uri": db_uri,
        "runtime": float(time.time() - t0),
        "token_cost": token_cost,
        "raw_artifacts": {
            "table_linking_outputs": linking["table_linking_outputs"],
            "column_linking_outputs": linking["column_linking_outputs"],
            "masked_question_raw": masked_question_raw,
            "masked_question": masked_question,
            "fewshot_sets": [[str(x.get("id", "")) for x in s] for s in prompt_sets],
            "candidate_raw_outputs": candidate_raw_outputs,
            "executed_candidates": candidates_exec,
            "filtered_candidates": refined,
            "selection_outputs": selection_outputs,
        },
        "selection_outputs": selection_outputs,
    }
    return out


def run_mcs_sql_for_data(
    data: Any,
    llm_name: str = "gpt-4o-mini",
    mode: str = "raw",
    prepared_sqlite_dir: str = "tmp/mcs_sql_prepared",
    temperature: float = 1.0,
    max_tokens: int = 1024,
) -> Dict[str, Any]:
    din_mod = _load_din_sql_module()
    run_mode = str(mode).strip().lower()
    if run_mode not in {"raw", "prepared"}:
        raise ValueError("mode must be one of: raw, prepared")

    question = str(getattr(data, "question", ""))
    hint = str(getattr(data, "caption", getattr(data, "evidence", "")))
    db_id = str(getattr(data, "db_id", getattr(data, "title", "")))
    question_id = str(getattr(data, "id", getattr(data, "question_id", "")))

    source_db_uri = str(getattr(data, "db_path", getattr(data, "db_uri", "")))
    db_desc = str(getattr(data, "db_descriptions", ""))
    if len(db_desc.strip()) == 0 and len(source_db_uri.strip()) > 0:
        db_dir = os.path.dirname(source_db_uri)
        maybe_desc = os.path.join(db_dir, "database_description")
        if os.path.isdir(maybe_desc):
            db_desc = maybe_desc

    db_uri = source_db_uri
    if run_mode == "prepared":
        tbl = getattr(data, "tbl", None)
        cache_key = question_id if len(question_id.strip()) > 0 else question
        db_uri = din_mod._ensure_prepared_sqlite_from_df(
            df=tbl,
            out_dir=str(prepared_sqlite_dir),
            cache_key=cache_key,
            table_name="prepared_table",
        )
        db_desc = ""

    result = mcs_sql_predict_one(
        question=question,
        db_uri=db_uri,
        hint=hint,
        db_descriptions_dir=db_desc,
        llm_name=llm_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return {
        "sql": str(result.get("final_sql", "")),
        "pred_answer": str(result.get("pred_answer", "")),
        "error": str(result.get("pred_error", "")),
        "token_cost": result.get("token_cost", {}),
        "runtime": float(result.get("runtime", 0.0)),
        "db_id": db_id,
        "question_id": question_id,
        "db_uri": str(result.get("db_uri", "")),
        "raw_result": result,
    }


def run_mcs_sql_on_dataframe(
    records_df: pd.DataFrame,
    llm_name: str = "gpt-4o-mini",
    temperature: float = 1.0,
    max_tokens: int = 1024,
    start_index: int = 0,
    end_index: int = -1,
    predict_json: str = "predict_dev.json",
    logs_csv: str = "logs.csv",
) -> pd.DataFrame:
    din_mod = _load_din_sql_module()
    if not isinstance(records_df, pd.DataFrame):
        raise ValueError("records_df must be pandas DataFrame")

    rows: List[List[str]] = []
    for index, row in records_df.iterrows():
        if int(index) < int(start_index):
            continue
        if int(end_index) >= 0 and int(index) > int(end_index):
            continue

        db_uri = str(row.get("db_uri", ""))
        db_descriptions = str(row.get("db_descriptions", ""))
        question = str(row.get("question", ""))
        hint = str(row.get("evidence", ""))
        question_key = str(row.get("question_id", index))
        db_id = str(row.get("db_id", ""))
        gold_query = str(row.get("SQL", ""))

        result = mcs_sql_predict_one(
            question=question,
            db_uri=db_uri,
            hint=hint,
            db_descriptions_dir=db_descriptions,
            llm_name=llm_name,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        final_sql = str(result.get("final_sql", ""))
        rows.append(
            [
                question,
                gold_query,
                db_id,
                final_sql,
                str(result.get("schema_linking", "")),
                str(result.get("classification", "")),
                str(result.get("sql_generation", "")),
                str(result.get("self_correction", "")),
            ]
        )
        if isinstance(logs_csv, str) and len(logs_csv.strip()) > 0:
            pd.DataFrame(
                rows,
                columns=[
                    "question",
                    "gold_query",
                    "db_id",
                    "final_query",
                    "schema_linking",
                    "classification",
                    "sql_generation",
                    "self_correction",
                ],
            ).to_csv(logs_csv, index=False)
        if isinstance(predict_json, str) and len(predict_json.strip()) > 0:
            din_mod.update_json_file(predict_json, question_key, final_sql, db_id)

    return pd.DataFrame(
        rows,
        columns=[
            "question",
            "gold_query",
            "db_id",
            "final_query",
            "schema_linking",
            "classification",
            "sql_generation",
            "self_correction",
        ],
    )


def load_eval_records(*args, **kwargs):
    din_mod = _load_din_sql_module()
    return din_mod.load_eval_records(*args, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_mode", type=str, default="raw", choices=["raw", "prepared"])
    parser.add_argument("--questions_path", type=str, default=DEFAULT_DEV_JSON_PATH)
    parser.add_argument("--db_root", type=str, default=DEFAULT_DEV_DB_PATH)
    parser.add_argument("--input_json", type=str, default="")
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int, default=-1)
    parser.add_argument("--predict_json", type=str, default="predict_dev.json")
    parser.add_argument("--logs_csv", type=str, default="logs.csv")
    args = parser.parse_args()

    records_df = load_eval_records(
        data_mode=str(args.data_mode).strip(),
        questions_path=str(args.questions_path).strip(),
        db_root=str(args.db_root).strip(),
        input_json=str(args.input_json).strip(),
    )
    if len(records_df) == 0:
        print("E: no valid records loaded.")
        return
    run_mcs_sql_on_dataframe(
        records_df=records_df,
        llm_name=str(args.model).strip(),
        temperature=float(args.temperature),
        max_tokens=int(args.max_tokens),
        start_index=int(args.start_index),
        end_index=int(args.end_index),
        predict_json=str(args.predict_json).strip(),
        logs_csv=str(args.logs_csv).strip(),
    )
    print(f"MCS-SQL done. logs={args.logs_csv}, preds={args.predict_json}, rows={len(records_df)}")


if __name__ == "__main__":
    main()
