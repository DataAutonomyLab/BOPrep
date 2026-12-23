from .simple_operator import *

class StandNumerical(SimpleOperator):
    def __init__(self, llm_model='gpt-3.5-turbo', op_type=NAMES['STAND_NUMERICAL'], log_root='tmp/table_llm_log', log_file=f'mula_tabpro_v{TABLELLM_VERSION}.log', PROMPT={'demo': '', 'query': '', 'head': ''}):
        super().__init__(llm_model, op_type, log_root, log_file, PROMPT)

    def _is_constant_na_lambda(self, func_src) -> bool:
        if not isinstance(func_src, str):
            return False
        txt = func_src.strip()
        if not txt.startswith("lambda") or ":" not in txt:
            return False
        body = txt.split(":", 1)[1].strip()
        return body in {"'[n.a.]'", '"[n.a.]"'}

    def execute(self, data:TQAData):
        df = copy.deepcopy(data.tbl)
        col = self.args.get('column')
        # numerical_rat = numerical_ratio(df, col)

        # Guard rail: if LLM returns a degenerate lambda that always outputs [n.a.],
        # skip normalization and keep the original column unchanged.
        if self._is_constant_na_lambda(self.args.get('func')):
            self.logger.log_message(
                level='warning',
                msg=f'W({self.type}): Degenerate func for `{col}` returns [n.a.] for all rows; skip normalize.'
            )
            return data

        table = eval(self.complete_func_str)

        if type(table) != type(pd.DataFrame()):
            raise ValueError(f'E({self.type}): Not pd.Dataframe')
        
        # replace nan into '[n.a.]'
        table[col] = table[col].apply(lambda x: '[n.a.]' if pd.isna(x) else x)
        
        data.tbl = table

        data = update_TData_col_type(data, {col: 'numerical'})
        
        return data

    def _parse_args(self, data: TQAData, output: str):
        op_str = parse_any_string(output, code_type='operator_with_args').strip()
        if PRE_CHECK_GRAMMAR and not op_str.startswith(self.type):
            raise ValueError(f'E({self.type}): Function name not found in the output')
        
        try:
            column, func = parse_two_args(op_str, 'column', 'func', data.tbl)
        except:
            raise ValueError(f'E({self.type}): Error in parsing the operator: {op_str}') if PRE_CHECK_GRAMMAR else None
        
        try:
            eval(func)
        except:
            raise ValueError(f'E({self.type}): Error in parsing the lambda function: {func}. The lambda function is not valid') if PRE_CHECK_GRAMMAR else None
        
        return {'column': column, 'func': func}, op_str
