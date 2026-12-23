from .simple_agent import *
import re
import copy
import pandas as pd

class Programmer(SimpleAgent):
    def __init__(self, llm_name=LLM_NAME, chains: List = [InitOP()], PROMPT = None, agent_name='programmer', logger_root='tmp/table_llm_log', logger_file=f'mula_tabpro_v{TABLELLM_VERSION}.log'):
        if PROMPT is None:
            raise ValueError(f'E: PROMPT is None!')
        super().__init__(llm_name=llm_name, chains=chains, agent_name=agent_name, PROMPT=PROMPT, logger_root=logger_root, logger_file=logger_file)

        self.MAX_ERR_RAISE_CNT = 4
    
    def _get_physical_op_prompt(self, op_type):
        return self.PROMPT[f"desc_{op_type}"] + '\n' + self.PROMPT[f"demo_{op_type}"]
    
    def _generate_prompt(self, data:TQAData, cols:str, require:str):
        catalog = self.PROMPT['_catalog']
        head = self.PROMPT['_head']
        query_temp = self.PROMPT[f"_query"]

        prompt = ''
        row_len = min(len(data.tbl), DEFAULT_ROW_CUT)
        for row_lim in range(row_len, 0, -2):
            fewshot_demos = '\n\n'.join([self._get_physical_op_prompt(op_type) for op_type in catalog])
            
            table = df_to_str_columns_add_quo(df=data.tbl, exclude_cols=[c for c in data.tbl.columns if c not in cols], cut_line=row_lim)
            col_str = ', '.join([f'`{col}`' for col in cols])
            query = query_temp.format(table=table, col=col_str, question=require)

            if self.self_correction and self.last_log != None:
                query = query.replace('Operator:', 'Last Error: ' + self.last_log + '\n' + 'Operator:')                
            
            prompt = head + '\n\n' + fewshot_demos + '\n\n' + query
            if cal_tokens(prompt) <= MAX_INPUT_LIMIT-MAX_OUTPUT_LIMIT:
                break

        if cal_tokens(prompt) > MAX_INPUT_LIMIT-MAX_OUTPUT_LIMIT:
            raise ValueError(f'E: The prompt is too long, the first row is too long!')

        return prompt
    
    def _is_na_like(self, v) -> bool:
        try:
            if pd.isna(v):
                return True
        except Exception:
            pass
        s = str(v).strip().lower()
        return s in {'', '[n.a.]', 'n/a', 'na', 'none', 'null', 'nan'}

    def _canon(self, v) -> str:
        if self._is_na_like(v):
            return '[n.a.]'
        return str(v).strip()

    def _semantic_quality_check(self, before_data: TQAData, after_data: TQAData, logical_op: LogicalOperator):
        before_df = before_data.tbl
        after_df = after_data.tbl

        if logical_op.type == 'Augment':
            added_cols = [c for c in after_df.columns if c not in before_df.columns]
            if len(added_cols) != 1:
                return False, f"E: Augment should add exactly one new column, got {added_cols}"
            new_col = added_cols[0]
            vals = [self._canon(v) for v in after_df[new_col].tolist()]
            non_na = [v for v in vals if v != '[n.a.]']
            if len(non_na) == 0:
                return False, "E: Augment output is uninformative (all values are [n.a.])."
            return True, ""

        if logical_op.type == 'Normalize':
            norm_cols = [c for c in logical_op.cols if c in before_df.columns and c in after_df.columns]
            if len(norm_cols) == 0:
                return False, "E: Normalize has no valid target column in table."
            for col in norm_cols:
                after_vals = [self._canon(v) for v in after_df[col].tolist()]
                non_na_after = [v for v in after_vals if v != '[n.a.]']
                if len(non_na_after) == 0:
                    return False, f"E: Normalize output for column `{col}` is all [n.a.]."
            return True, ""

        return True, ""

    def implement_logical_operator(
        self,
        data:TQAData,
        logical_op:LogicalOperator,
        min_attempts: int = 1,
        enable_quality_check: bool = False,
    ):
        self.last_log = None
        self.err_raise_cnt = 0
        min_attempts = max(1, int(min_attempts))

        cols, require = logical_op.cols, logical_op.req
        base_data = copy.deepcopy(data)
        attempts = 0
        
        for col in cols:
            if col not in base_data.tbl.columns:
                raise ValueError(f'E: The column {col} does not exist in the table!')
        while True:
            prompt = self._generate_prompt(base_data, cols, require)
            out = self.gpt.query(prompt)
            attempts += 1

            self.logger.log_message(msg='Prompt: ' + prompt)
            self.logger.log_message(msg=f'Output: {out}')
            out = self._sanitize_operator_output(out)

            try:
                OpClass = AutoOP.deduce_op(out, type=logical_op.type)
                op = OpClass(llm_model=self.gpt.model, log_root=self.logger.root, log_file=self.logger.log_file)
                working_data = copy.deepcopy(base_data)
                op.complete_args_with_output(working_data, out)
                new_data = op.execute(working_data)
                if enable_quality_check:
                    ok, reason = self._semantic_quality_check(base_data, new_data, logical_op)
                    if not ok:
                        self._record_error_raise(base_data.id + '(ID)' + reason)
                        continue
                self.logger.log_message(msg=f'New Table is:\n{new_data.tbl}')
                if attempts < min_attempts:
                    self.last_log = (
                        f"Need another improved candidate. Keep constraints strict and avoid uninformative output. "
                        f"Current attempt={attempts}, required_min_attempts={min_attempts}."
                    )
                    continue
                data = new_data
                break
            except Exception as e:
                if "E-19:" in str(e):
                    raise
                self._record_error_raise(base_data.id + '(ID)' + str(e))
        
        if self.last_log is not None:
            self.last_log = None
            
            self.logger.log_message(msg=f'[DEBUG_CORRECT_FLAG]---- ID: {data.id}, SUCCESSFULLY DEBUG IN {self.err_raise_cnt} times! ----')
        else:
            self.logger.log_message(msg=f'[NO_BUG_FLAG]---- ID: {data.id}, NO BUGS! ----')

        return data, op

    def _sanitize_operator_output(self, out: str) -> str:
        text = parse_any_string(out).strip().strip("`").strip()
        # Drop common label prefix.
        if text.lower().startswith("operator:"):
            text = text.split(":", 1)[1].strip()
        # Keep first line that looks like a function call.
        lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 0]
        for ln in lines:
            if "(" in ln and ")" in ln:
                return ln
        # Fallback: extract first token that looks like name(...)
        m = re.search(r"[A-Za-z_][A-Za-z0-9_]*\s*\(.*\)", text)
        if m is not None:
            return m.group(0).strip()
        return text


class Augmenter(Programmer):
    def __init__(self, llm_name=LLM_NAME, chains: List = [InitOP()], PROMPT = AUGMENTATION, agent_name='augmenter', logger_root='tmp/table_llm_log', logger_file=f'mula_tabpro_v{TABLELLM_VERSION}.log'):
        super().__init__(llm_name=llm_name, chains=chains, PROMPT=PROMPT, agent_name=agent_name, logger_root=logger_root, logger_file=logger_file)

    def implement_augment(self, data:TQAData, augmentop:AugmentOp, min_attempts: int = 1, enable_quality_check: bool = False):
        return self.implement_logical_operator(data, augmentop, min_attempts=min_attempts, enable_quality_check=enable_quality_check)

class Normalizer(Programmer):
    def __init__(self, llm_name=LLM_NAME, chains: List = [InitOP()], PROMPT = NORMALIZATION, agent_name='normalizer', logger_root='tmp/table_llm_log', logger_file=f'mula_tabpro_v{TABLELLM_VERSION}.log'):
        super().__init__(llm_name=llm_name, chains=chains, PROMPT=PROMPT, agent_name=agent_name, logger_root=logger_root, logger_file=logger_file)

    def implement_normalize(self, data:TQAData, normalizeop:NormalizeOp, min_attempts: int = 1, enable_quality_check: bool = False):
        return self.implement_logical_operator(data, normalizeop, min_attempts=min_attempts, enable_quality_check=enable_quality_check)
