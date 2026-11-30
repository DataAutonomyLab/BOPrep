import argparse
import os
import json
import re
import time

import openai
from tqdm import tqdm

from llm.chatgpt import init_chatgpt, ask_llm
from utils.enums import LLM
from torch.utils.data import DataLoader

from utils.post_process import process_duplication, get_sqls

QUESTION_FILE = "questions.json"


def normalize_sql_response(sql):
    sql = process_duplication(str(sql or ""))
    sql = sql.replace("```sql", " ").replace("```SQL", " ").replace("```", " ")
    sql = " ".join(sql.replace("\n", " ").split()).strip()
    sql = re.sub(r"^select\s+(?=select\b)", "", sql, flags=re.IGNORECASE).strip()
    match = re.search(r"\bselect\b", sql, flags=re.IGNORECASE)
    if match:
        sql = sql[match.start():]
    elif sql:
        sql = "SELECT " + sql.lstrip()
    else:
        sql = "SELECT"
    if ";" in sql:
        sql = sql[: sql.index(";") + 1]
    return sql.strip()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", type=str)
    parser.add_argument("--openai_api_key", type=str)
    parser.add_argument("--openai_group_id", type=str, default="org-ktBefi7n9aK7sZjwc2R9G1Wo")
    parser.add_argument("--model", type=str, default=LLM.GPT_35_TURBO)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int, default=1000000)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--mini_index_path", type=str, default="")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--n", type=int, default=5, help="Size of self-consistent set")
    parser.add_argument("--db_dir", type=str, default="dataset/spider/database")
    args = parser.parse_args()

    # check args
    assert args.model in LLM.BATCH_FORWARD or \
           args.model not in LLM.BATCH_FORWARD and args.batch_size == 1, \
        f"{args.model} doesn't support batch_size > 1"

    questions_json = json.load(open(os.path.join(args.question, QUESTION_FILE), "r"))
    questions = [_["prompt"] for _ in questions_json["questions"]]
    db_ids = [_["db_id"] for _ in questions_json["questions"]]

    # init openai api
    init_chatgpt(args.openai_api_key, args.openai_group_id, args.model)

    if args.start_index == 0:
        mode = "w"
    else:
        mode = "a"

    if args.mini_index_path:
        mini_index = json.load(open(args.mini_index_path, 'r'))
        questions = [questions[i] for i in mini_index]
        db_ids = [db_ids[i] for i in mini_index]
        out_file = f"{args.question}/RESULTS_MODEL-{args.model}_MINI.txt"
    else:
        out_file = f"{args.question}/RESULTS_MODEL-{args.model}.txt"
    usage_file = out_file.replace(".txt", "_usage.jsonl")
    usage_summary_file = out_file.replace(".txt", "_usage_summary.json")

    question_loader = DataLoader(questions, batch_size=args.batch_size, shuffle=False, drop_last=False)

    usage_mode = "w" if mode == "w" else "a"
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    total_runtime_sec = 0.0
    total_calls = 0
    total_items = 0
    with open(out_file, mode, encoding="utf-8") as f, open(usage_file, usage_mode, encoding="utf-8") as usage_f:
        for i, batch in enumerate(tqdm(question_loader)):
            if i < args.start_index:
                continue
            if i >= args.end_index:
                break
            batch_start = time.perf_counter()
            try:
                res = ask_llm(args.model, batch, args.temperature, args.n)
            except Exception as e:
                print(f"The {i}-th question failed: {e}. Return \"SELECT\" instead")
                empty_response = ["SELECT"] if args.n == 1 else [["SELECT"] for _ in batch]
                res = {
                    "response": empty_response,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }
            runtime_sec = time.perf_counter() - batch_start

            # parse result
            prompt_tokens = int(res.get("prompt_tokens", 0) or 0)
            completion_tokens = int(res.get("completion_tokens", 0) or 0)
            batch_total_tokens = int(res.get("total_tokens", 0) or 0)
            total_prompt_tokens += prompt_tokens
            total_completion_tokens += completion_tokens
            total_tokens += batch_total_tokens
            total_runtime_sec += runtime_sec
            total_calls += 1
            total_items += len(batch)
            batch_db_ids = db_ids[i * args.batch_size: i * args.batch_size + len(batch)]
            usage_record = {
                "batch_index": i,
                "db_ids": batch_db_ids,
                "batch_size": len(batch),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": batch_total_tokens,
                "runtime_sec": runtime_sec,
                "avg_prompt_tokens_per_item": prompt_tokens / max(1, len(batch)),
                "avg_completion_tokens_per_item": completion_tokens / max(1, len(batch)),
                "avg_total_tokens_per_item": batch_total_tokens / max(1, len(batch)),
                "avg_runtime_sec_per_item": runtime_sec / max(1, len(batch)),
            }
            usage_f.write(json.dumps(usage_record, ensure_ascii=False) + "\n")
            usage_f.flush()
            if args.n == 1:
                for sql in res["response"]:
                    f.write(normalize_sql_response(sql) + "\n")
            else:
                results = []
                cur_db_ids = db_ids[i * args.batch_size: i * args.batch_size + len(batch)]
                for sqls, db_id in zip(res["response"], cur_db_ids):
                    processed_sqls = []
                    for sql in sqls:
                        processed_sqls.append(normalize_sql_response(sql))
                    result = {
                        'db_id': db_id,
                        'p_sqls': processed_sqls
                    }
                    final_sqls = get_sqls([result], args.n, args.db_dir)

                    for sql in final_sqls:
                        f.write(sql + "\n")

    summary = {
        "model": args.model,
        "question_dir": args.question,
        "prediction_file": out_file,
        "usage_file": usage_file,
        "num_batches": total_calls,
        "num_items": total_items,
        "total_prompt_tokens": total_prompt_tokens,
        "total_completion_tokens": total_completion_tokens,
        "total_tokens": total_tokens,
        "total_runtime_sec": total_runtime_sec,
        "avg_prompt_tokens_per_batch": total_prompt_tokens / max(1, total_calls),
        "avg_completion_tokens_per_batch": total_completion_tokens / max(1, total_calls),
        "avg_total_tokens_per_batch": total_tokens / max(1, total_calls),
        "avg_runtime_sec_per_batch": total_runtime_sec / max(1, total_calls),
        "avg_prompt_tokens_per_item": total_prompt_tokens / max(1, total_items),
        "avg_completion_tokens_per_item": total_completion_tokens / max(1, total_items),
        "avg_total_tokens_per_item": total_tokens / max(1, total_items),
        "avg_runtime_sec_per_item": total_runtime_sec / max(1, total_items),
    }
    with open(usage_summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[usage] records: {usage_file}")
    print(f"[usage] summary: {usage_summary_file}")
    print(
        "[usage] avg/item: "
        f"input={summary['avg_prompt_tokens_per_item']:.2f}, "
        f"output={summary['avg_completion_tokens_per_item']:.2f}, "
        f"runtime_sec={summary['avg_runtime_sec_per_item']:.2f}"
    )
