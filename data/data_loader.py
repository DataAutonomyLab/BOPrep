"""Sample raw data and build the objects used by BO-Prep."""
from pathlib import Path
import json
import random
import re
import shutil
import sqlite3
import tempfile
import zipfile

import pandas as pd
import src.tools.utils  # Initialize the original utility package before the data classes.
from src.data import TFVData
from src.data.TQAData import TQAData


def sample(rows, count, seed):
    if not rows:
        raise ValueError("No eligible questions")
    if count == -1:
        return rows
    if count > len(rows):
        raise ValueError(f"Requested {count} questions, only {len(rows)} eligible")
    indexes = sorted(random.Random(seed).sample(range(len(rows)), count))
    return [rows[i] for i in indexes]


def unpack_bird(folder, output, split="dev"):
    if split not in ("dev", "train"):
        raise ValueError("Expected dev or train")
    manifest = Path(split) / f"{split}.json"
    if (folder / manifest).is_file():
        return folder
    source = folder / f"{split}.zip"
    stamp = source.stat()
    cache = output / f"bird-{split}-{stamp.st_size}-{stamp.st_mtime_ns}"
    if (cache / manifest).is_file():
        return cache
    output.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {source.name} to {cache} ...", flush=True)
    with tempfile.TemporaryDirectory(dir=output) as tmp, zipfile.ZipFile(source) as archive:
        dest_root = Path(tmp) / split
        dest_root.mkdir()
        for name in (manifest.name, f"{split}_tables.json", f"{split}_databases.zip"):
            match, = [x for x in archive.namelist() if x.split("/")[-1] == name and "__MACOSX" not in x]
            with archive.open(match) as src, (dest_root / name).open("wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
        rows = json.loads((dest_root / manifest.name).read_bytes())
        with zipfile.ZipFile(dest_root / f"{split}_databases.zip") as databases:
            for db in sorted({r["db_id"] for r in rows}):
                if not re.fullmatch(r"\w+", db):
                    raise ValueError(f"Invalid database ID {db}")
                member = f"{split}_databases/{db}/{db}.sqlite"
                dest = dest_root / member
                dest.parent.mkdir(parents=True, exist_ok=True)
                # Some training archives include an extra top-level directory.
                if member not in databases.NameToInfo:
                    member, = [n for n in databases.namelist()
                               if n.endswith(f"/{db}/{db}.sqlite") and "__MACOSX" not in n]
                with databases.open(member) as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)
        (dest_root / f"{split}_databases.zip").unlink()
        cache.mkdir(exist_ok=True)
        dest_root.rename(cache / split)
    return cache


def load_wikitq(folder, split, count, seed):
    # Follow Experiment.load_datas for training and the evaluation order for test.
    filename = {"train": "train.csv", "test": "test_unseen.csv"}[split]
    rows = pd.read_csv(folder / filename)
    meta = pd.read_csv(folder / "table-metadata.tsv", sep="\t").set_index("contextId")
    indices = list(range(len(rows)))
    if count != -1 and count < len(rows):
        indices = random.Random(seed).sample(indices, count)
        if split == "test":
            indices.sort()
    elif count > len(rows) and split == "test":
        raise ValueError(f"Requested {count} questions, only {len(rows)} available")
    examples = []
    for i in indices:
        row = rows.iloc[i]
        path = folder / row["table"]
        try:
            table = pd.read_csv(path)
        except (pd.errors.ParserError, FileNotFoundError, UnicodeDecodeError):
            table = pd.read_csv(path.with_suffix(".tsv"), sep="\t")
        info = meta.loc[row["table"]]
        examples.append(TQAData("wiki_qa", table, row["question"], row["answer"],
                                id=row["id"], title=info["title"], caption=info["caption"]))
    return examples


def bird_ids(folder):
    # SQLite reports actual table references, including subqueries and aliases.
    rows = json.loads((folder / "dev/dev.json").read_bytes())
    eligible = set()
    for db in sorted({r["db_id"] for r in rows}):
        if not re.fullmatch(r"\w+", db):
            raise ValueError(f"Invalid database ID {db}")
        path = folder / "dev/dev_databases" / db / (db + ".sqlite")
        db_conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1",
                                  uri=True, cached_statements=0)
        try:
            names = {r[0].casefold() for r in db_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            tables = set()

            def track(event, table, column, schema, source):
                if event == sqlite3.SQLITE_READ and table and table.casefold() in names:
                    tables.add(table.casefold())
                return sqlite3.SQLITE_OK

            db_conn.set_authorizer(track)
            for row in rows:
                if row["db_id"] != db:
                    continue
                tables.clear()
                db_conn.execute("EXPLAIN QUERY PLAN " + row["SQL"]).fetchall()
                if len(tables) >= 2:
                    eligible.add((db, row["question_id"]))
        finally:
            db_conn.close()
    return [f"bird-dev-{r['db_id']}-{r['question_id']}" for r in rows if (r["db_id"], r["question_id"]) in eligible]


def load_examples(dataset, folder, output, count, seed):
    if dataset == "bird":
        import global_values as gv
        from src.dataset import TQADataset
        folder = unpack_bird(folder, output)
        gv.BIRD_DATA_PATH = str(folder)
        targets = sample(bird_ids(folder), count, seed)
        ds = TQADataset(dataset_name="bird_qa")
        ds.load_data(data_path=str(folder), split="dev", sample_num=-1, seed=seed,
                     require_sql_join=False, include_data_ids=set(targets))
        data = {q.id: q for q in ds.test_unseen_data}
        if set(data) != set(targets):
            raise ValueError(f"Failed to load BIRD questions: {set(targets) - set(data)}")
        return [data[key] for key in targets]

    if dataset == "wikitq":
        return load_wikitq(folder, "test", count, seed)

    small = set(json.loads((folder / "small.json").read_bytes()))
    rows = []
    with (folder / "test.jsonl").open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            if row["table_id"] in small and row["table_text"]:
                rows.append((i, row))
    examples = []
    for i, row in sample(rows, count, seed):
        table = row["table_text"]
        obj = TFVData(dataset_name="tabfact", tbl=pd.DataFrame(table[1:], columns=table[0]),
                      question=row["statement"], label=str(row["label"]),
                      id=f"test_{i}", caption=row.get("table_caption", ""))
        obj.table_id = row["table_id"]
        examples.append(obj)
    return examples
