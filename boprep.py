import pickle as pkl

from typing import List, Tuple
from src.tools.utils import *
from global_values import *
from src.tools.logger import Logger
from src.data import TQAData
from src.model.agent import ViewGenerator, Imputater, ColTypeDeducer, Cleaner, Coder, Planner, Normalizer, Augmenter, Filter, Joiner
from src.model.agent import Op2Coder
from src.model.agent import DirectLLMExecutor
from src.model.agent import AugmentImplementationCatalog
from src.model.agent import JoinImplementationCatalog
from src.model.agent import NormalizeImplementationCatalog


class _DirectLLMOpWrapper:
    def __init__(self, op_type: str, args: dict):
        self.type = op_type
        self.args = args

    def op_string(self):
        return f'direct_llm_{self.type}({self.args})'

class MultiAgentDataPrep:
    def __init__(self, llm_name:str, logger_root='tmp/table_llm_log', logger_file=f'mula_tabpro_v{TABLELLM_VERSION}.log', temp_data_path = MULTIA_TEMP_DATA_PATH):
        self.llm_name = llm_name
        self.view_gen = ViewGenerator(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.imputater = Imputater(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.coltype_deducer = ColTypeDeducer(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.cleaner = Cleaner(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.logger = Logger(name='MultiAgentDataPrep', root=logger_root, log_file=logger_file)
        self.coder = Coder(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.planner = Planner(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.normalizer = Normalizer(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.augmenter = Augmenter(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.filter = Filter(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.joiner = Joiner(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.op2coder = Op2Coder(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.direct_llm_executor = DirectLLMExecutor(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.augment_impl_catalog = AugmentImplementationCatalog(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.normalize_impl_catalog = NormalizeImplementationCatalog(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.join_impl_catalog = JoinImplementationCatalog(llm_name=LLM_NAME, logger_root=logger_root, logger_file=logger_file)
        self.use_direct_llm_executor = USE_DIRECT_LLM_EXECUTOR

        self.temp_data_path = temp_data_path
        self.self_corr_inses = []
        self.icl_inses = []

        self.temp_relcol_mapreq_analysissketchsql = {}
        if os.path.exists(self.temp_data_path):
            try:
                self.temp_relcol_mapreq_analysissketchsql = pkl.load(open(self.temp_data_path, 'rb'))
                self.logger.log_message(msg=f'I: Load temp data from {self.temp_data_path}, {len(self.temp_relcol_mapreq_analysissketchsql)} records loaded.')
            except Exception as e:
                self.temp_relcol_mapreq_analysissketchsql = {}
                self.logger.log_message(level='error', msg=f'E: Error raised in loading temp data: {e}')

    def _generate_related_cols_and_mapping_requirements(self, data:TQAData, instance_pool=None, GEN_COL_FLAG=True, analysissketch_vote_cnt=QASKETCH_VOTE, load_from_temp=True):
        #? Generate multiple analysissketch_sql, then select the union for related_column, and update the mapping requirements
        #? Update rules: select the mapping requirements with shorter length.
        #* add function that allow to load temp data from disk
        if load_from_temp and data.id in self.temp_relcol_mapreq_analysissketchsql:
            tar_dic = self.temp_relcol_mapreq_analysissketchsql[data.id]
            self.logger.log_message(msg=f'/*************** Return temp data for {data.id} ***************/')
            return tar_dic['related_columns'], tar_dic['mapping_requirements'], tar_dic['analysissketch_sqls']

        related_columns = []
        mapping_requirements = None
        sql_with_mp = None
        analysissketch_sqls = []
        for _ in range(analysissketch_vote_cnt):
            post_sql, rel_cols, map_requires = self.analysissketch.process(data, instance_pool)
            if len(rel_cols) == 0:
                rel_cols = list(data.tbl.columns)

            analysissketch_sqls.append(post_sql)
            related_columns = list(set(related_columns + rel_cols))

            if mapping_requirements is None:
                mapping_requirements = map_requires
                sql_with_mp = post_sql
            if len(map_requires) < len(mapping_requirements):
                mapping_requirements = map_requires
                sql_with_mp = post_sql
                
        if GEN_COL_FLAG:
            related_columns = self._update_related_cols(related_columns, mapping_requirements, sql_with_mp)

        return related_columns, mapping_requirements, analysissketch_sqls

    def _get_coltype_dict(self, data:TQAData, related_columns:List[str], analysissketch_sql:str, coltype_vote=3, instance_pool=None):
        coltype_dict = {}
        for _ in range(coltype_vote):
            try:
                colty_dic = self.coltype_deducer.process(data, related_columns, analysissketch_sql, instance_pool)
            except:
                continue
            for col, ctype in colty_dic.items():
                if col not in coltype_dict:
                    coltype_dict[col] = []
                coltype_dict[col].append(ctype)
        for col in coltype_dict:
            coltype_dict[col] = max(coltype_dict[col], key=coltype_dict[col].count)
        return coltype_dict

    def _usage_snapshot(self, agents):
        snap = {}
        for agent in agents:
            if hasattr(agent, 'gpt') and hasattr(agent.gpt, 'usage'):
                snap[agent.name] = copy.deepcopy(agent.gpt.usage)
        return snap

    def _usage_diff(self, before, after):
        keys = ['prompt_tokens', 'completion_tokens', 'total_tokens']
        diff = {k: 0 for k in keys}
        for name, after_usage in after.items():
            before_usage = before.get(name, {k: 0 for k in keys})
            for k in keys:
                diff[k] += max(0, after_usage.get(k, 0) - before_usage.get(k, 0))
        return diff

    def _align_tbl_for_first_operator(self, data: TQAData, chains: List):
        # Multi-table QA only: align working table to the first operator's source table.
        if TASK_TYPE != 'birdqa':
            return data
        if not isinstance(chains, list) or len(chains) == 0:
            return data

        table_columns = getattr(data, 'table_columns', {}) or {}
        if not isinstance(table_columns, dict) or len(table_columns) == 0:
            return data
        db_path = str(getattr(data, 'db_path', '') or '').strip()
        if len(db_path) == 0:
            return data

        first_op = chains[0]
        op_type = str(getattr(first_op, 'type', ''))
        target_table = ''
        if op_type == 'Join':
            join_cols = getattr(first_op, 'join_columns', []) or []
            for jc in join_cols:
                if not isinstance(jc, str):
                    continue
                txt = jc.strip()
                if len(txt) == 0 or '.' not in txt:
                    continue
                target_table = txt.split('.', 1)[0].strip()
                if len(target_table) > 0:
                    break
        elif op_type in {'Filter', 'Normalize', 'Augment'}:
            cols = getattr(first_op, 'cols', []) or []
            for c in cols:
                if not isinstance(c, str):
                    continue
                cc = c.strip()
                if len(cc) == 0 or '.' not in cc:
                    continue
                target_table = cc.split('.', 1)[0].strip()
                if len(target_table) > 0:
                    break

        if len(target_table) == 0:
            return data

        resolved_table = target_table
        key = target_table.lower()
        for t in table_columns.keys():
            if str(t).strip().lower() == key:
                resolved_table = str(t)
                break
        if resolved_table not in table_columns:
            return data

        try:
            base_df = self.joiner._load_table_from_db(db_path, resolved_table)
            data.tbl = self.joiner._prefixed(base_df, resolved_table)
            data.base_table = resolved_table
        except Exception as e:
            self.logger.log_message(level='warning', msg=f'W: failed to align first-op table `{resolved_table}`: {e}')

        return data

    def process(self, data:TQAData):
        self.data = data
        original_data = copy.deepcopy(data)
        self.log_info = {}
        self.self_corr_inses = []
        original_cols = list(self.data.tbl.columns)
        self.log_info['original_table_schema'] = original_cols
        self.log_info['title'] = data.title
        self.log_info['question'] = data.question

        # 0. base_cleaning
        self.data.tbl,_ = base_clean_dataframe(self.data.tbl, colname_cleaning=True, value_cleaning=not (TASK_TYPE=='birdqa'), 
                                               column_differ_keyword=True, value_standardization=True, numeralize=True, dataformat=False)

        # 1. generate logical ops
        planner_token_before = self._usage_snapshot([self.planner]).get(self.planner.name, {'prompt_tokens': 0, 'completion_tokens': 0})
        planner_start_time = time.time()
        candidate_plans = self.planner.process(self.data)
        planner_end_time = time.time()
        planner_token_after = self._usage_snapshot([self.planner]).get(self.planner.name, {'prompt_tokens': 0, 'completion_tokens': 0})

        if len(candidate_plans) > 0:
            selected_plan = candidate_plans[0]
            rel_cols = selected_plan.get('related_columns', list(self.data.tbl.columns))
            chains = selected_plan.get('logical_ops', [])
            selected_sketch = selected_plan.get('sketch', {})
            post_sql = selected_plan.get('plan_summary', 'LOGIC_PLAN[]')
        else:
            selected_plan = {}
            rel_cols = list(self.data.tbl.columns)
            chains = []
            selected_sketch = {}
            post_sql = 'LOGIC_PLAN[]'

        self.log_info['qa_sketch'] = post_sql
        self.log_info['selected_sketch'] = selected_sketch
        self.log_info['planner_candidates'] = [
            {
                'sketch_idx': p.get('sketch_idx', -1),
                'plan_summary': p.get('plan_summary', 'LOGIC_PLAN[]'),
                'related_columns': p.get('related_columns', []),
                'logical_ops': [str(op) for op in p.get('logical_ops', [])],
            }
            for p in candidate_plans
        ]
        self.log_info['related_columns'] = rel_cols
        self.log_info['logical_ops'] = [str(op) for op in chains]
        self.log_info['planner_runtime'] = planner_end_time - planner_start_time
        self.log_info['planner_input_tokens'] = max(0, planner_token_after.get('prompt_tokens', 0) - planner_token_before.get('prompt_tokens', 0))
        self.log_info['planner_output_tokens'] = max(0, planner_token_after.get('completion_tokens', 0) - planner_token_before.get('completion_tokens', 0))

        # 1.5 align working table to the first operator's source table for multi-table QA.
        self.data = self._align_tbl_for_first_operator(self.data, chains)

        # 2. implement logical ops: generate physical ops and execute them
        exe_agents = [self.augmenter, self.normalizer, self.joiner, self.direct_llm_executor, self.op2coder]
        exe_token_before = self._usage_snapshot(exe_agents)
        exe_start_time = time.time()

        physical_chains = []
        for op in chains:
            physical_op = None
            if op.type == 'Augment':
                try:
                    in_data = copy.deepcopy(self.data)
                    self.data, physical_op, aug_trace = self.augment_impl_catalog.run(
                        self.data, op, impl_id=AUGMENT_IMPL
                    )
                    if 'augment_impl_trace' not in self.log_info:
                        self.log_info['augment_impl_trace'] = []
                    self.log_info['augment_impl_trace'].append(aug_trace)
                except Exception as e:
                    self.logger.log_message(level='error', msg=f'E: Error raised in implementing Augment with {AUGMENT_IMPL}: {e}')
                    if CODE_ASSIT_OP and AUGMENT_IMPL != 'codegen_self_correction':
                        try:
                            self.data, physical_op = self.op2coder.implement_logical_operator(copy.deepcopy(in_data), op)
                            physical_op.args['in_columns'] = df_to_cotable(in_data.tbl, cut_line=DEFAULT_ROW_CUT) if in_data.tbl is not None else ""
                            physical_op.args['out_columns'] = df_to_cotable(self.data.tbl, cut_line=DEFAULT_ROW_CUT) if self.data.tbl is not None else ""
                        except Exception as e:
                            self.logger.log_message(level='error', msg=f'E: Fallback Op2Coder failed for Augment: {e}')
                            physical_op = None

                if physical_op is not None:
                    physical_chains.append(physical_op)

            elif op.type == 'Normalize':
                try:
                    in_data = copy.deepcopy(self.data)
                    self.data, physical_op, nor_trace = self.normalize_impl_catalog.run(
                        self.data, op, impl_id=NORMALIZE_IMPL
                    )
                    if 'normalize_impl_trace' not in self.log_info:
                        self.log_info['normalize_impl_trace'] = []
                    self.log_info['normalize_impl_trace'].append(nor_trace)
                except Exception as e:
                    self.logger.log_message(level='error', msg=f'E: Error raised in implementing Normalize with {NORMALIZE_IMPL}: {e}')
                    if CODE_ASSIT_OP and NORMALIZE_IMPL != 'codegen_self_correction':
                        try:
                            self.data, physical_op = self.op2coder.implement_logical_operator(copy.deepcopy(in_data), op)
                            physical_op.args['in_columns'] = df_to_cotable(in_data.tbl, cut_line=DEFAULT_ROW_CUT) if in_data.tbl is not None else ""
                            physical_op.args['out_columns'] = df_to_cotable(self.data.tbl, cut_line=DEFAULT_ROW_CUT) if self.data.tbl is not None else ""
                        except Exception as e:
                            self.logger.log_message(level='error', msg=f'E: Fallback Op2Coder failed for Normalize: {e}')
                            physical_op = None
                
                if physical_op is not None:
                    physical_chains.append(physical_op)
            
            elif op.type == 'Filter':
                try:
                    self.data, physical_op = self.filter.implement_filter(self.data, op)
                except Exception as e:
                    self.logger.log_message(level='error', msg=f'E: Error raised in implementing Filter: {e}')
                    physical_op = None
                
                if physical_op is not None:
                    physical_chains.append(physical_op)

            elif op.type == 'Join':
                try:
                    self.data, physical_op, join_trace = self.join_impl_catalog.run(
                        self.data, op, impl_id=JOIN_IMPL
                    )
                    if 'join_impl_trace' not in self.log_info:
                        self.log_info['join_impl_trace'] = []
                    self.log_info['join_impl_trace'].append(join_trace)
                except Exception as e:
                    self.logger.log_message(level='error', msg=f'E: Error raised in implementing Join: {e}')
                    physical_op = None
                    try:
                        # Deterministic fallback to avoid blocking whole pipeline.
                        self.data, physical_op = self.joiner.implement_join(self.data, op)
                    except Exception as e2:
                        self.logger.log_message(level='error', msg=f'E: Fallback deterministic Join failed: {e2}')
                        physical_op = None
                if physical_op is not None:
                    physical_chains.append(physical_op)

        exe_end_time = time.time()
        exe_token_after = self._usage_snapshot(exe_agents)


        # update self.log_info
        self.log_info['logical_ops'] = [str(op) for op in chains]
        self.log_info['physical_ops'] = [op.op_string() for op in physical_chains]
        self.log_info['related_columns'] = list(self.data.tbl.columns)

        self.self_corr_inses = []
        self.icl_inses = []

        self.log_info['token_cost'] = self._usage_diff(exe_token_before, exe_token_after)
        self.log_info['physical_runtime'] = exe_end_time - exe_start_time
        self.log_info['physical_input_tokens'] = self.log_info['token_cost'].get('prompt_tokens', 0)
        self.log_info['physical_output_tokens'] = self.log_info['token_cost'].get('completion_tokens', 0)

        self.logger.log_message(msg='\n'.join(['/*************** After Data Prep for data ***************/',
                                               f'【title】{data.title}',
                                               f'【Question】{data.question}',
                                               f'【QA Sketch】{self.log_info["qa_sketch"]}',
                                               f'【Related Columns:】{self.log_info["related_columns"]}',
                                               f'【Logical Operators:】{self.log_info["logical_ops"]}']))
        
        self.logger.log_message(msg='\n'.join([f'******************** id: {data.id}, question: {data.question} ********************',
                                               f'【Original Table】\n{original_data.tbl}',
                                               f'【Processed Table】\n{self.data.tbl}']))

        self.log_info['time_cost'] = exe_end_time - exe_start_time

        return self.data, self.log_info

    def _update_related_cols(self, related_cols: List[str], mapping_requirements: List[Tuple[str, str]], sql:str):
        col_exists_cnt_map = {}

        for _, cols in mapping_requirements:
            for col in cols:
                if col not in col_exists_cnt_map:
                    col_exists_cnt_map[col] = 0
                col_exists_cnt_map[col] += 1

        for col in col_exists_cnt_map:
            # if the column only exists in the mapping requirements, then remove it from the related columns
            if col_exists_cnt_map[col] == sql.count(f'`{col}`'):
                if col in related_cols:
                    related_cols.remove(col)

        return related_cols
