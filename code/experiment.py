import threading
import pickle as pkl
from joblib import Parallel, delayed

from boprep import MultiAgentDataPrep
from src.model.agent.nl2sqler import NL2SQLer
from src.tools.binder_utils.evaluator import Evaluator
from src.dataset import TQADataset, TFVDataset
from src.tools.logger import Logger
from src.tools.utils import *
from global_values import *

class Experiment:
    def __init__(self, mulprocess_cnt, llm_name, VERSION=TABLELLM_VERSION):
        self.mulprocess_cnt = mulprocess_cnt
        self.llm_name = llm_name
        self.VERSION = VERSION

        if not os.path.exists(f'{TMP_DIR}/outputs'):
            os.makedirs(f'{TMP_DIR}/outputs')
        if not os.path.exists(f'{TMP_DIR}/outputs/analyze'):
            os.makedirs(f'{TMP_DIR}/outputs/analyze')
        if not os.path.exists(f'{TMP_DIR}/table_llm_log'):
            os.makedirs(f'{TMP_DIR}/table_llm_log')

    def run_nl2sql_baseline(self, sample_num):
        BASE_VERSION=TABLELLM_VERSION+f'_{sample_num}' + '_baseline_nl2sqler'
        print(f'BASE_VERSION: {BASE_VERSION}')
        datas = self.load_datas(sample_num)
        print(f'len(datas): {len(datas)}')
        self.nl2sql_baseline(datas, save=True, BASE_VERSION=BASE_VERSION)
        self.evaluate_result(BASE_VERSION, analyze=True)

    def evaluate_result(self, VERSION, analyze=True, data_dic=None, allow_semantic=True):
        binder_eval = Evaluator()
        result_path = f'{TMP_DIR}/outputs/result_v{VERSION}.json'
        reses = open_json(result_path)
        err_ids = []
        eval_results = {'correct': 0, 'total': 0, 'accuracy': 0.0}
        hit_dic = {}
        analyze_text = ''
        for id in tqdm(reses):
            eval_results['total'] += 1
            rec = reses[id]

            label = rec['label']
            pred = rec['answer']

            if type(pred) == list:
                pred = '|'.join([str(p) for p in pred])
            
            if binder_eval.evaluate(
                pred.split('|') if type(pred) == str else pred,
                label.split('|') if type(label) == str else label,
                'wikitq' if TASK_TYPE in {'tableqa', 'finqa', 'birdqa'} else 'tab_fact',
                allow_semantic=allow_semantic,
                question=rec['question']):

                eval_results['correct'] += 1
                eval_results
            else:
                err_ids.append(id)
                hit_dic[id] = False

                if analyze:
                    sql = rec['sql'] if 'sql' in rec else 'N/A'
                    table = rec['table'] if data_dic is None else df_to_cotable(data_dic[id].tbl)
                    analyze_text += '\n'.join([f"【Table】: {id}\n{table}", f"【Question】: {rec['question']}", f"【Label】: {label}", f"【Prediction】: {pred}", f"【SQL】\n{sql}", f"【Reason】:", '', ''])
                pass

        if analyze:
            if not os.path.exists(f'{TMP_DIR}/outputs/analyze'):
                os.makedirs(f'{TMP_DIR}/outputs/analyze')
            with open(f'{TMP_DIR}/outputs/analyze/analyze_v{VERSION}.txt', 'w', encoding='utf-8') as f:
                f.write(str(err_ids) + '\n\n' + analyze_text)

        if eval_results['total'] > 0:
            eval_results['accuracy'] = eval_results['correct'] / eval_results['total']
        print(VERSION, eval_results, sep='\t\t\t')
        save_json(eval_results, f'{TMP_DIR}/outputs/eval_results_v{VERSION}.json')
        return hit_dic
    
    def load_datas(self, sample_num=-1, split=SPLIT):

        if TASK_TYPE == 'tableqa':
            if not os.path.exists(rf'{TMP_DIR}/{TASK_TYPE}_{split}_{sample_num}.pkl'):
                wiki_path = os.path.join(TMP_DIR, 'wiki_qa.pkl')
                if os.path.isfile(wiki_path):
                    with open(wiki_path, 'rb') as handle:
                        ds = pkl.load(handle)
                else:
                    ds = TQADataset(dataset_name='wiki_qa')
                    ds.load_data()
                    with open(wiki_path, 'wb') as handle:
                        pkl.dump(ds, handle)
                datas = ds.train_data if split == 'train' else ds.test_unseen_data
                if sample_num != -1 and sample_num < len(datas):
                    datas = random.sample(datas, sample_num)
                # save as pkl
                pkl.dump(datas, open(rf'{TMP_DIR}/{TASK_TYPE}_{split}_{sample_num}.pkl', 'wb'))
            else:
                # read pkl
                print(f'load data from pkl')
                datas = pkl.load(open(rf'{TMP_DIR}/{TASK_TYPE}_{split}_{sample_num}.pkl', 'rb'))


        elif TASK_TYPE == 'tablebench_nr':
            if not os.path.exists(rf'{TMP_DIR}/{TASK_TYPE}_{split}_{sample_num}.pkl'):
                ds = TQADataset(dataset_name=TASK_TYPE)
                ds.load_data()
                datas = ds.train_data if split == 'train' else ds.test_unseen_data
                if sample_num != -1 and sample_num < len(datas):
                    datas = random.sample(datas, sample_num)
                # save as pkl
                pkl.dump(datas, open(rf'{TMP_DIR}/{TASK_TYPE}_{split}_{sample_num}.pkl', 'wb'))
            else:
                # read pkl
                print(f'load data from pkl')
                datas = pkl.load(open(rf'{TMP_DIR}/{TASK_TYPE}_{split}_{sample_num}.pkl', 'rb'))

        elif TASK_TYPE == 'birdqa':
            if not os.path.exists(rf'{TMP_DIR}/{TASK_TYPE}_{split}_{sample_num}.pkl'):
                ds = TQADataset(dataset_name='bird_qa')
                ds.load_data(
                    data_path=BIRD_DATA_PATH,
                    split=split,
                    sample_num=sample_num,
                    seed=42,
                )
                datas = ds.train_data if split == 'train' else ds.test_unseen_data
                pkl.dump(datas, open(rf'{TMP_DIR}/{TASK_TYPE}_{split}_{sample_num}.pkl', 'wb'))
            else:
                print(f'load data from pkl')
                datas = pkl.load(open(rf'{TMP_DIR}/{TASK_TYPE}_{split}_{sample_num}.pkl', 'rb'))

        elif TASK_TYPE == 'tablefact':
            if not os.path.exists(rf'{TMP_DIR}/{TASK_TYPE}_{split}_{sample_num}.pkl'):
                ds = TFVDataset(dataset_name='tabfact')
                # ds = pkl.load(open(rf'{TMP_DIR}/tab_fact.pkl', 'rb'))
                ds.load_data()
                datas = ds.train_data if split == 'train' else ds.test_data
                if sample_num != -1 and sample_num < len(datas):
                    datas = random.sample(datas, sample_num)
                # save as pkl
                pkl.dump(datas, open(rf'{TMP_DIR}/{TASK_TYPE}_{split}_{sample_num}.pkl', 'wb'))
            else:
                # read pkl
                print(f'load data from pkl')
                datas = pkl.load(open(rf'{TMP_DIR}/{TASK_TYPE}_{split}_{sample_num}.pkl', 'rb'))
        else:
            raise Exception(f'Unknown task type: {TASK_TYPE}')
        
        print(f'Total data: {len(datas)}')

        return datas

    def _nl2sql_one_data(self, data, llm_name, VERSION, mode='base'):
        nl2sqler = NL2SQLer(llm_name=llm_name, logger_file=f'mula_tabpro_v{VERSION}.log', mode=mode)

        try:
            sql, pro_tbl = nl2sqler.process(data=data)
            answer = extract_answers(pro_tbl)
        except Exception as e:
            sql = nl2sqler.sql
            answer = nl2sqler.ans
        
        self_corr_inses = nl2sqler.self_corr_inses
        icl_inses = nl2sqler.icl_inses

        return data.id, sql, answer, self_corr_inses, icl_inses

    def nl2sql_baseline(self, datas, save=True, BASE_VERSION=TABLELLM_VERSION, mode='base', llm_name=None):
        json_result = {}
        run_llm_name = llm_name if isinstance(llm_name, str) and len(llm_name.strip()) > 0 else self.llm_name
        
        if os.path.exists(f'{TMP_DIR}/outputs/result_v{BASE_VERSION}.json'):
            json_result = open_json(f'{TMP_DIR}/outputs/result_v{BASE_VERSION}.json')
            print(len(json_result))
        
        logger = Logger(name='EXPERIMENT', log_file=f'mula_tabpro_v{BASE_VERSION}.log', root=os.path.join(TMP_DIR, 'table_llm_log'))

        data_dic = {data.id: data for data in datas}

        for i in tqdm(range(0, len(datas), SAVE_STEP)):

            results = Parallel(n_jobs=self.mulprocess_cnt, require='sharedmem')(
                delayed(self._nl2sql_one_data)(data, run_llm_name, BASE_VERSION, mode) for data in datas[i:i+SAVE_STEP]\
                    if data.id not in json_result
            )

            for res in results:
                id, sql, answer, _, _ = res
                if answer == 'INIT':
                    answer = 0
                data = data_dic[id]
                
                json_result[id] = {
                    'table': df_to_cotable(data.tbl, cut_line=DEFAULT_ROW_CUT),
                    'question': data.question,
                    'label': data.label,
                    'sql': sql,
                    'answer': answer
                }

                logger.log_message(msg=f'******************** #num: {len(json_result)}, id: {id}, label: {data.label}, answer: {answer} ********************')

                if save:
                    save_json(json_result, f'{TMP_DIR}/outputs/result_v{BASE_VERSION}.json')

        return json_result
