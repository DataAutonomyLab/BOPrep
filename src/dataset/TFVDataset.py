from .BaseDataset import *
from src.data import TFVData

class TFVDataset(BaseDataset):
    def __init__(self, dataset_name:str, max_row=-1, max_col=-1):
        super(TFVDataset, self).__init__(dataset_name)

        self.max_row = max_row
        self.max_col = max_col
        self.tol_data, self.train_data, self.test_data, self.valid_data = [], [], [], []

    def load_data(self, data_path=None, include_table_ids=None):
        if data_path is None:
            data_path = f'{DATA_PATH}/TFV/{self.dataset_name}/chain_of_table'

        split_dir = str(data_path).strip()
        print(split_dir)

        include_ids = set()
        if isinstance(include_table_ids, (list, tuple, set)):
            include_ids = {str(x).strip() for x in include_table_ids if len(str(x).strip()) > 0}

        def load_TFVData_from_split(split: str, dn: str):
            instances = []
            split_path = os.path.join(split_dir, f'{split}.jsonl')
            if not os.path.exists(split_path):
                return instances

            with open(split_path, 'r', encoding='utf-8') as file:
                for i, line in enumerate(file):
                    line = str(line).strip()
                    if len(line) == 0:
                        continue

                    json_object = json.loads(line)
                    table_id = str(json_object.get("table_id", "")).strip()
                    if len(include_ids) > 0 and table_id not in include_ids:
                        continue

                    table_text = json_object.get("table_text", [])
                    if not isinstance(table_text, list) or len(table_text) == 0:
                        continue
                    cols = table_text[0]
                    rows = table_text[1:]
                    table = pd.DataFrame(columns=cols, data=rows)

                    table_caption = str(json_object.get("table_caption", ""))
                    statement = str(json_object.get("statement", ""))
                    label = str(json_object.get("label", ""))
                    id = f'{split}_{i}'

                    if self.max_row > 0 and len(table) > self.max_row:
                        table = table.iloc[:self.max_row, :]
                    if self.max_col > 0 and len(table.columns) > self.max_col:
                        table = table.iloc[:, :self.max_col]

                    instance = TFVData(
                        dataset_name=dn,
                        tbl=table,
                        question=statement,
                        label=label,
                        id=id,
                        caption=table_caption,
                    )
                    instances.append(instance)

            return instances

        self.train_data = load_TFVData_from_split("train", self.dataset_name)
        self.valid_data = load_TFVData_from_split("valid", self.dataset_name)
        self.test_data = load_TFVData_from_split("test", self.dataset_name)
        self.tol_data = self.train_data + self.valid_data + self.test_data

    def load_data_org(self, data_path=None):

        if data_path == None:
            data_path = f'{DATA_PATH}/TFV/{self.dataset_name}'

        def load_TFVData_from_split(split:str, dn:str):

            instances = []

            example_path = f'{DATA_PATH}/TFV/{dn}/origin/tokenized_data/{split}_examples.json'
            print(example_path)
            with open(example_path,"r") as f:
                data = json.load(f)
            for idx, table_name in enumerate(data):
                tbl = pd.read_csv(f'{DATA_PATH}/TFV/{dn}/origin/data/all_csv/'+table_name, delimiter="#")

                entry = data[table_name]
                # print(entry)
                caption = entry[2]
                if self.max_row > 0:
                    tbl = tbl.head(self.max_row)
                if self.max_col > 0:
                    tbl = tbl.iloc[:, :self.max_col]

                for sent, label, _ in zip(entry[0], entry[1], entry[2]):
                    instance = TFVData(dataset_name=dn, tbl=tbl, question=sent, label=label, id=table_name+str(idx),caption = caption)
                    instances.append(instance)

            return instances

        self.train_data = load_TFVData_from_split("train", self.dataset_name)
        self.test_data = load_TFVData_from_split("test", self.dataset_name)

        self.tol_data = self.train_data + self.test_data
