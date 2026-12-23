DEMO_BIRD_JOIN_CODEGEN = """You are an agent to generate Python code for Join logical operator in BIRD-style table QA.
Given the Join logical operator and two preloaded dataframes, generate executable pandas code.

Input format:
- Join logical operator:
  Join(req="...", join_columns=["tableA.colA", "tableB.colB"])
- `df`: current dataframe with prefixed columns like `table.col`.
- `other_df`: the other dataframe to join, also with prefixed columns.

Example:
Join logical operator:
Join(req="orders join customers using columns orders.customer_id and customers.customer_id", join_columns=["orders.customer_id", "customers.customer_id"])
Current df preview:
/*
"orders.order_id": 1 | 2 | 3
"orders.customer_id": 10 | 20 | 30
*/
Other df preview:
/*
"customers.customer_id": 10 | 20 | 30
"customers.name": "A" | "B" | "C"
*/
Code: ```
join_req = "orders join customers using columns orders.customer_id and customers.customer_id".lower()
join_columns = ["orders.customer_id", "customers.customer_id"]

left_key = None
right_key = None
for jc in join_columns:
    if jc in df.columns and left_key is None:
        left_key = jc
    if jc in other_df.columns and right_key is None:
        right_key = jc
if left_key is None:
    left_key = join_columns[0]
if right_key is None:
    right_key = join_columns[1] if len(join_columns) > 1 else join_columns[0]

join_type = "inner"
if "left join" in join_req:
    join_type = "left"
elif "right join" in join_req:
    join_type = "right"

df = df.merge(other_df, how=join_type, left_on=left_key, right_on=right_key)```"""


QUERY_BIRD_JOIN_CODEGEN = """Please complete the prompt following the format above.

Join logical operator:
Join(req="{join_req}", join_columns={join_columns})

Current df preview:
/*
{current_df_preview}
*/

Other df preview (already loaded):
/*
{other_df_preview}
*/

Output ONLY executable Python code wrapped in triple backticks, with no explanation.
Constraints:
1. Existing dataframe variables are only `df` and `other_df`.
2. Do NOT read sqlite/filesystem/network. Do NOT import sqlite3.
3. Infer join keys from `join_columns` using `df.columns` and `other_df.columns`.
4. Infer join type from `req`: choose one of `inner`, `left`, `right`.
5. Keep final result in variable `df`.
6. Do NOT use bare table names as python dataframe variables.
7. Do NOT fabricate key columns by copying one side into another.
8. Prefer:
```python
join_req = "...".lower()
join_columns = [...]
left_key = ...
right_key = ...
join_type = ...
df = df.merge(other_df, how=join_type, left_on=left_key, right_on=right_key)
```
Code:"""


SELF_CORREC_INS_BIRD_JOIN_CODEGEN = """{context}
Last Error: {last_error}
Regenerate complete runnable Python code for the same Join operator.
Keep the same I/O contract: inputs are `df` and `other_df`, final dataframe variable is `df`.
Do NOT output placeholders like your_code_here.
Code: {a}"""
