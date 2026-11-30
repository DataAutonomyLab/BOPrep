from .BaseDataset import *
from src.data import TQAData
import copy
import json
import os
import random
import re
import sqlite3
from pathlib import Path


def _connect_readonly_sqlite(db_path: str):
    try:
        uri = Path(str(db_path)).resolve().as_uri() + "?mode=ro&immutable=1"
        return sqlite3.connect(uri, uri=True, timeout=30)
    except Exception:
        return sqlite3.connect(str(db_path), timeout=30)

class TQADataset(BaseDataset):
    def __init__(self, dataset_name:str, max_row=-1, max_col=-1):
        super(TQADataset, self).__init__(dataset_name)
        
        self.max_row = max_row
        self.max_col = max_col
        self.tol_data, self.train_data, self.test_data, self.valid_data = [], [], [], []
        self.test_seen_data, self.test_unseen_data = [], []

    def load_data(self, data_path=None, split='dev', sample_num=-1, seed=42, require_sql_join=False, include_data_ids=None):
        if self.dataset_name == 'wiki_qa':
            self.load_wikitq_data(data_path)
        elif self.dataset_name == 'feta_qa':
            self.load_fetaqa_data(data_path)
        elif self.dataset_name == 'fin_qa':
            self.load_finqa_data(data_path)
        elif self.dataset_name == 'bird_qa':
            self.load_birdqa_data(
                data_path,
                split=split,
                sample_num=sample_num,
                seed=seed,
                require_sql_join=require_sql_join,
                include_data_ids=include_data_ids,
            )
        elif self.dataset_name == 'tablebench_nr':
            self.load_tablebench_data(data_path, tgt_qtype='NumericalReasoning')
        elif self.dataset_name == 'tablebench_fc':
            self.load_tablebench_data(data_path, tgt_qtype='FactChecking')
        elif self.dataset_name == 'tablebench':
            self.load_tablebench_data(data_path, tgt_qtype='all')
        else:
            raise ValueError(f"Dataset name {self.dataset_name} is not valid.")

    
    def load_tablebench_data(self, data_path=None, tgt_qtype='NumericalReasoning'):
        if data_path == None:
            data_path = f'{DATA_PATH}/TQA/{self.dataset_name}/'
        print(data_path)
        
        datas = load_jsonl(data_path+'TableBench_DP.jsonl')

        inses = []
        for d in tqdm(datas):
            id = d["id"]
            qtype = d["qtype"]
            if tgt_qtype != 'all' and  qtype != tgt_qtype:
                continue

            qsubtype = d["qsubtype"]
            #table = json.loads((d["table"]))
            table = d["table"]
            question = d["question"]
            answer = d["answer"]
            if ', ' in answer:
                answer = answer.replace(', ', '|')
            
            id = f'{id}-{qtype}-{qsubtype}'

            data = {}
            cols = table['columns']
            for col in cols:
                if cols.count(col) > 1:
                    idx = 1
                    for j in range(len(cols)):
                        if cols[j] == col:
                            cols[j] = f'{col}_{idx}'
                            idx += 1

            for col in cols:
                data[col] = []

            for row in table['data']:
                for j in range(len(row)):
                    cell = row[j]
                    data[cols[j]].append(cell)

            # print(data)
            # print(cols)
            # print()

            tbl = pd.DataFrame(data)

            ins = TQAData(dataset_name=self.dataset_name, tbl=tbl, question=question, label=answer, id=id)
            inses.append(ins)

        self.test_data = inses
        self.test_unseen_data = self.test_data
        self.test_seen_data = self.test_data

        self.tol_data = self.train_data + self.valid_data + self.test_data
                    

    def load_birdqa_data(self, data_path=None, split='dev', sample_num=-1, seed=42, require_sql_join=False, include_data_ids=None):
        if data_path is None:
            data_path = os.getenv("BIRD_DATA_PATH", os.path.join(os.getcwd(), "data", "BIRD"))
        print(data_path)

        split = str(split).strip().lower()
        if split in {'test', 'dev', 'valid'}:
            split = 'dev'
        elif split in {'train'}:
            split = 'train'
        else:
            split = 'dev'

        q_path = os.path.join(data_path, split, f'{split}.json')
        t_path = os.path.join(data_path, split, f'{split}_tables.json')
        if not os.path.exists(q_path):
            raise FileNotFoundError(f"E: BIRD split file not found: {q_path}")
        if not os.path.exists(t_path):
            raise FileNotFoundError(f"E: BIRD tables file not found: {t_path}")

        all_questions = open_json(q_path)
        tables_meta = open_json(t_path)

        include_ids = set()
        if isinstance(include_data_ids, (set, list, tuple)):
            include_ids = {str(x).strip() for x in include_data_ids if len(str(x).strip()) > 0}

        if bool(require_sql_join):
            all_questions = [
                q for q in all_questions
                if re.search(r'\bjoin\b', str(q.get('SQL', '')).lower()) is not None
            ]

        if len(include_ids) > 0:
            kept_questions = []
            for q in all_questions:
                if not isinstance(q, dict):
                    continue
                db_id = str(q.get('db_id', '')).strip()
                qid = str(q.get('question_id', '')).strip()
                if len(db_id) == 0 or len(qid) == 0:
                    continue
                data_id = f"bird-{split}-{db_id}-{qid}"
                if data_id in include_ids:
                    kept_questions.append(q)
            all_questions = kept_questions

        if sample_num != -1 and sample_num < len(all_questions):
            random.seed(int(seed))
            all_questions = random.sample(all_questions, int(sample_num))

        db_schema = self._build_bird_schema_map(tables_meta)
        # Cache per-db previews in-memory and on disk. If a db_id is cached, reuse it;
        # otherwise build and append to cache.
        db_preview_cache = {}
        schema_cache_path = self._bird_schema_cache_path(data_path)
        disk_schema_cache = self._load_bird_schema_cache(schema_cache_path)
        cache_dirty = False

        inses = []
        for d in tqdm(all_questions):
            db_id = str(d.get('db_id', '')).strip()
            if len(db_id) == 0:
                continue
            db_path = os.path.join(data_path, split, f'{split}_databases', db_id, f'{db_id}.sqlite')
            if not os.path.exists(db_path):
                continue

            question = str(d.get('question', ''))
            evidence = str(d.get('evidence', ''))
            gold_sql = str(d.get('SQL', ''))
            question_id = str(d.get('question_id', len(inses)))
            difficulty = str(d.get('difficulty', split))

            schema = db_schema.get(db_id, {})
            table_columns = schema.get('table_columns', {})
            foreign_keys = schema.get('foreign_keys', [])
            base_table = self._pick_base_table(question, evidence, table_columns, gold_sql)
            if not isinstance(base_table, str) or len(base_table.strip()) == 0:
                continue
            if base_table not in table_columns:
                continue

            if db_id in db_preview_cache:
                preview = copy.deepcopy(db_preview_cache[db_id])
            elif db_id in disk_schema_cache and isinstance(disk_schema_cache.get(db_id), dict):
                preview = copy.deepcopy(disk_schema_cache[db_id])
                db_preview_cache[db_id] = copy.deepcopy(preview)
            else:
                preview = self._build_bird_table_preview_map(db_path, table_columns, extra_sample_k=20)
                db_preview_cache[db_id] = copy.deepcopy(preview)
                disk_schema_cache[db_id] = copy.deepcopy(preview)
                cache_dirty = True

            try:
                base_df = self._load_bird_table(db_path, base_table)
            except Exception:
                continue
            base_df = self._prefix_columns(base_df, base_table)

            data_id = f"bird-{split}-{db_id}-{question_id}"
            ins = TQAData(
                dataset_name=self.dataset_name,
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
            inses.append(ins)

        if split == 'train':
            self.train_data = inses
        else:
            self.test_unseen_data = inses
            self.test_data = self.test_unseen_data

        if cache_dirty:
            self._save_bird_schema_cache(schema_cache_path, disk_schema_cache)

    def _bird_schema_cache_path(self, data_path: str) -> str:
        root = str(data_path).strip() if isinstance(data_path, str) else ""
        if len(root) == 0:
            root = "."
        return os.path.join(root, "schema_sketch_cache.json")

    def _load_bird_schema_cache(self, cache_path: str):
        if not isinstance(cache_path, str) or len(cache_path.strip()) == 0:
            return {}
        if not os.path.exists(cache_path):
            return {}
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                obj = json.load(f)
            if isinstance(obj, dict):
                return obj
        except Exception:
            return {}
        return {}

    def _save_bird_schema_cache(self, cache_path: str, payload: dict):
        if not isinstance(cache_path, str) or len(cache_path.strip()) == 0:
            return
        if not isinstance(payload, dict):
            return
        out_dir = os.path.dirname(cache_path)
        if len(out_dir) > 0:
            os.makedirs(out_dir, exist_ok=True)
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _prefix_columns(self, df: pd.DataFrame, table_name: str) -> pd.DataFrame:
        out = copy.deepcopy(df)
        out.columns = [f'{table_name}.{str(c)}' for c in out.columns]
        return out

    def _load_bird_table(self, db_path: str, table_name: str) -> pd.DataFrame:
        safe_table = str(table_name).replace('"', '""')
        conn = _connect_readonly_sqlite(db_path)
        try:
            df = pd.read_sql_query(f'SELECT * FROM "{safe_table}"', conn)
        finally:
            conn.close()
        return df

    def _build_bird_table_preview_map(self, db_path: str, table_columns: dict, extra_sample_k: int = 20):
        previews = {}
        if not isinstance(table_columns, dict):
            return previews

        for table_name, cols in table_columns.items():
            tname = str(table_name).strip()
            col_count = len(cols) if isinstance(cols, list) else 0
            try:
                pv = self._load_bird_table_preview(
                    db_path,
                    tname,
                    cols if isinstance(cols, list) else [],
                    extra_sample_k=extra_sample_k,
                )
            except Exception:
                pv = {'first_row': {}, 'last_row': {}, 'row_count': 0, 'sampled_values': {}}
            pv['column_count'] = int(col_count)
            previews[tname] = pv
        return previews

    def _is_empty_preview_value(self, v):
        if v is None:
            return True
        txt = str(v).strip()
        if len(txt) == 0:
            return True
        if txt.lower() in {'none', 'null', 'nan', '[n.a.]', 'n/a', 'na'}:
            return True
        return False

    def _to_preview_text(self, v):
        if v is None:
            return ""
        return str(v)

    def _sample_extra_values_for_column(self, conn, table_name: str, col_name: str, extra_sample_k: int = 20):
        safe_table = str(table_name).replace('"', '""')
        safe_col = str(col_name).replace('"', '""')
        k = max(0, int(extra_sample_k))
        if k == 0:
            return []

        empty_flag = (
            f'"{safe_col}" IS NULL OR '
            f'TRIM(CAST("{safe_col}" AS TEXT)) = \'\' OR '
            f'LOWER(TRIM(CAST("{safe_col}" AS TEXT))) IN (\'none\', \'null\', \'nan\', \'[n.a.]\', \'n/a\', \'na\')'
        )
        non_empty_flag = f'NOT ({empty_flag})'

        extras = []
        try:
            non_empty_df = pd.read_sql_query(
                f'SELECT "{safe_col}" AS v FROM "{safe_table}" WHERE {non_empty_flag} ORDER BY RANDOM() LIMIT {k}',
                conn,
            )
            for v in non_empty_df['v'].tolist():
                extras.append(self._to_preview_text(v))
        except Exception:
            pass

        if len(extras) < k:
            need = k - len(extras)
            try:
                empty_df = pd.read_sql_query(
                    f'SELECT "{safe_col}" AS v FROM "{safe_table}" WHERE {empty_flag} ORDER BY RANDOM() LIMIT {need}',
                    conn,
                )
                for v in empty_df['v'].tolist():
                    extras.append(self._to_preview_text(v))
            except Exception:
                pass

        if len(extras) < k:
            extras.extend([""] * (k - len(extras)))
        return extras[:k]

    def _load_bird_table_preview(self, db_path: str, table_name: str, cols: list, extra_sample_k: int = 20):
        safe_table = str(table_name).replace('"', '""')
        conn = _connect_readonly_sqlite(db_path)
        try:
            cnt_df = pd.read_sql_query(f'SELECT COUNT(*) AS cnt FROM "{safe_table}"', conn)
            row_count = int(cnt_df.iloc[0]['cnt']) if len(cnt_df) > 0 else 0

            if row_count > 0:
                first_df = pd.read_sql_query(f'SELECT * FROM "{safe_table}" LIMIT 1', conn)
                try:
                    last_df = pd.read_sql_query(
                        f'SELECT * FROM "{safe_table}" ORDER BY rowid DESC LIMIT 1', conn
                    )
                except Exception:
                    last_df = pd.read_sql_query(
                        f'SELECT * FROM "{safe_table}" LIMIT 1 OFFSET {max(0, row_count - 1)}', conn
                    )
            else:
                first_df = pd.DataFrame()
                last_df = pd.DataFrame()

            sampled_values = {}
            col_list = [str(c) for c in (cols if isinstance(cols, list) else [])]
            for c in col_list:
                qcol = f'{table_name}.{c}'
                seq = []
                if len(first_df) > 0 and c in first_df.columns:
                    seq.append(self._to_preview_text(first_df.iloc[0][c]))
                else:
                    seq.append("")
                if len(last_df) > 0 and c in last_df.columns:
                    seq.append(self._to_preview_text(last_df.iloc[0][c]))
                else:
                    seq.append("")
                seq.extend(self._sample_extra_values_for_column(conn, table_name, c, extra_sample_k=extra_sample_k))
                sampled_values[qcol] = seq
        finally:
            conn.close()

        def _to_prefixed_row(df: pd.DataFrame):
            if len(df) == 0:
                return {}
            row = df.iloc[0].to_dict()
            return {f'{table_name}.{str(k)}': str(v) for k, v in row.items()}

        return {
            'first_row': _to_prefixed_row(first_df),
            'last_row': _to_prefixed_row(last_df),
            'row_count': int(row_count),
            'sampled_values': sampled_values if isinstance(sampled_values, dict) else {},
        }

    def _build_bird_schema_map(self, tables_meta):
        schema_map = {}
        for rec in tables_meta:
            db_id = str(rec.get('db_id', '')).strip()
            if len(db_id) == 0:
                continue

            table_names = [str(x) for x in rec.get('table_names_original', [])]
            col_pairs = rec.get('column_names_original', [])
            table_columns = {t: [] for t in table_names}

            for pair in col_pairs:
                if not isinstance(pair, list) or len(pair) != 2:
                    continue
                tidx, cname = pair
                if int(tidx) < 0:
                    continue
                if int(tidx) >= len(table_names):
                    continue
                tname = table_names[int(tidx)]
                table_columns[tname].append(str(cname))

            foreign_keys = []
            for fk in rec.get('foreign_keys', []):
                if not isinstance(fk, list) or len(fk) != 2:
                    continue
                i, j = int(fk[0]), int(fk[1])
                if i < 0 or j < 0 or i >= len(col_pairs) or j >= len(col_pairs):
                    continue
                l_tid, l_col = col_pairs[i]
                r_tid, r_col = col_pairs[j]
                if l_tid < 0 or r_tid < 0 or l_tid >= len(table_names) or r_tid >= len(table_names):
                    continue
                foreign_keys.append(
                    {
                        'left_table': str(table_names[l_tid]),
                        'left_column': str(l_col),
                        'right_table': str(table_names[r_tid]),
                        'right_column': str(r_col),
                    }
                )

            schema_map[db_id] = {
                'table_columns': table_columns,
                'foreign_keys': foreign_keys,
            }
        return schema_map

    def _pick_base_table(self, question: str, evidence: str, table_columns: dict, sql: str = "") -> str:
        # Prefer first FROM table if SQL is available.
        if isinstance(sql, str) and len(sql.strip()) > 0:
            m = re.search(r'from\s+([`"\[]?[\w\.\- ]+[`"\]]?)', sql, flags=re.IGNORECASE)
            if m is not None:
                raw = m.group(1).strip().strip('`"[]')
                for t in table_columns.keys():
                    if str(t).strip().lower() == raw.lower():
                        return str(t)

        txt = f"{question} {evidence}".lower()
        best = None
        best_score = -1
        for t, cols in table_columns.items():
            t_score = 0
            tname = str(t).lower().replace('_', ' ')
            if tname in txt:
                t_score += 3
            for c in cols:
                cname = str(c).lower().replace('_', ' ')
                if len(cname) > 0 and cname in txt:
                    t_score += 1
            if t_score > best_score:
                best_score = t_score
                best = str(t)
        if isinstance(best, str) and len(best) > 0:
            return best
        return str(next(iter(table_columns.keys()), ''))

    def load_finqa_data(self, data_path=None):
        if data_path == None:
            data_path = f'{DATA_PATH}/TQA/{self.dataset_name}/'
        print(data_path)

        def tbl_arr_to_df(tbl_arr):
            headers = tbl_arr[0]
            # if headers have duplicates, rename them
            for i in range(len(headers)):
                h = headers[i]
                if headers.count(h) > 1:
                    idx = 1
                    for j in range(len(headers)):
                        if headers[j] == h:
                            headers[j] = f'{h}_{idx}'
                            idx += 1
            
            data = {}
            for i in range(len(headers)):
                data[headers[i]] = []

            for i in range(1, len(tbl_arr)):
                for j in range(len(headers)):
                    data[headers[j]].append(tbl_arr[i][j])
            # print(tbl_arr)
            # print([len(v) for v in tbl_arr])
            # print(data)
            # print()
            tbl = pd.DataFrame(data)
            return tbl
        
        def load_TQAData_from_split(path):
            json_data = open_json(path)
            instances = []
            for d in json_data:
                tbl = d['table']
                qa = d['qa']
                question = qa['question']
                # answer = qa['answer']
                answer = qa['exe_ans']
                gold_inds = qa['gold_inds']

                skip = False
                for evi in gold_inds:
                    if 'table' not in evi:
                        skip = True
                        break
                if skip:
                    continue

                title = 'No title'
                id = d['id']
                df = tbl_arr_to_df(tbl)
                ins = TQAData(dataset_name=self.dataset_name, tbl=df, question=question, label=answer, id=id, title=title)
                instances.append(ins)
            return instances
        
        train = load_TQAData_from_split(data_path + 'train.json')
        valid = load_TQAData_from_split(data_path + 'dev.json')
        test = load_TQAData_from_split(data_path + 'test.json')

        self.train_data = train
        self.valid_data = valid
        self.test_data = test

        self.test_seen_data = valid
        self.test_unseen_data = test

        self.tol_data = self.train_data + self.valid_data + self.test_data

    def load_fetaqa_data(self, data_path=None):
        if data_path == None:
            data_path = f'{DATA_PATH}/TQA/{self.dataset_name}/'
        print(data_path)

        def tbl_arr_to_df(tbl_arr):
            headers = tbl_arr[0]
            count = {}
            for h in headers:
                if h not in count:
                    count[h] = 0
                count[h] += 1
            
            start_from_2_row = False
            # rename the headers
            for i in range(len(headers)):
                h = headers[i]
                if h in count and count[h] > 1:
                    headers[i] = f'{h}_{tbl_arr[1][i]}'
                    start_from_2_row = True

                    # idx = 1  # start from 1
                    # for j in range(len(headers)):
                    #     if headers[j] == h:
                    #         headers[j] = f'{h}_sub_column{idx}'
                    #         idx += 1
            for i in range(len(headers)):
                h = headers[i]
                if headers.count(h) > 1:
                    idx = 1
                    for j in range(len(headers)):
                        if headers[j] == h:
                            headers[j] = f'{h}_{idx}'
                            idx += 1

            assert len(set(headers)) == len(headers), f"Duplicate headers: {headers}"

            data = {}
            for i in range(1 if start_from_2_row else 1, len(tbl_arr)):
                for j in range(len(headers)):
                    if headers[j] not in data:
                        data[headers[j]] = []
                    data[headers[j]].append(tbl_arr[i][j])
            tbl = pd.DataFrame(data)
            return tbl

        def load_TQAData_from_split(path):
            json_data = load_jsonl(path)
            instances = []
            for d in json_data:
                tbl_arr = d['table_array']
                id = d['feta_id']

                page_title = d['table_page_title']
                table_title = d['table_section_title']
                title = f'{table_title} of {page_title}'

                question = d['question']
                answer = d['answer']

                tbl = tbl_arr_to_df(tbl_arr)

                ins = TQAData(dataset_name=self.dataset_name, tbl=tbl, question=question, label=answer, id=id, title=title)
                instances.append(ins)
            return instances
        
        train = load_TQAData_from_split(data_path + f'fetaQA-v1_train.jsonl')
        valid = load_TQAData_from_split(data_path + 'fetaQA-v1_dev.jsonl')
        test = load_TQAData_from_split(data_path + 'fetaQA-v1_test.jsonl')

        self.train_data = train
        self.valid_data = valid
        self.test_data = test

        self.test_seen_data = valid
        self.test_unseen_data = test

        self.tol_data = self.train_data + self.valid_data + self.test_data

    def load_wikitq_data(self, data_path=None):
        
        def load_TQAData_from_split(split:pd.DataFrame, dn:str):

            instances = []

            for i, row in split.iterrows():
                # id,table_id,table,answer
                tbl_path = row['table']
                question = row['question']
                answer = row['answer']
                id = row['id']
                try:
                    tbl=pd.read_csv(os.path.join(data_path, tbl_path), sep=',')
                except:
                    tbl=pd.read_csv(os.path.join(data_path, tbl_path).replace('.csv', '.tsv'), sep='\t')

                # Truncate the table
                if self.max_row > 0:
                    tbl = tbl.head(self.max_row)
                if self.max_col > 0:
                    tbl = tbl.iloc[:, :self.max_col]
                
                # search metadata based on tbl_path
                meta_data_row = meta_data.loc[tbl_path]
                tbl_title = meta_data_row['title']
                tbl_caption = meta_data_row['caption']

                instance = TQAData(dataset_name=dn, tbl=tbl, question=question, label=answer, id=id, title=tbl_title, caption=tbl_caption)
                instances.append(instance)
                
            return instances
            
        if data_path == None:
            data_path = f'{DATA_PATH}/TQA/{self.dataset_name}/'
        print(data_path)
        
        train = pd.read_csv(data_path + 'train.csv')
        test_seen = pd.read_csv(data_path + 'test_seen.csv')
        test_unseen = pd.read_csv(data_path + 'test_unseen.csv')
        meta_data = pd.read_csv(data_path + 'table-metadata.tsv', sep='\t')
        # index column: contextId
        meta_data.set_index('contextId', inplace=True)

        self.train_data = load_TQAData_from_split(train, self.dataset_name)
        self.test_seen_data = load_TQAData_from_split(test_seen, self.dataset_name)
        self.test_unseen_data = load_TQAData_from_split(test_unseen, self.dataset_name)
        self.test_data = self.test_seen_data + self.test_unseen_data
        
        self.tol_data = self.train_data + self.valid_data + self.test_data
