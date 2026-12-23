DEMO_MULTI_SKETCH_PLANNER = """
Generate multiple analysis sketches that describe how to prepare multi-table database content for answering the question.

Each sketch represents one interpretation of preparation intent.

Only use the following operators:

Filter
Normalize
Augment
Join

Operator meanings:

Filter:
Keep only columns needed for downstream QA.

Normalize:
Standardize data format/type/unit of a column.

Augment:
Create a new column from one or more source columns.

Join:
Combine two tables with join keys.

------------------------------------------------

Each sketch must contain exactly two fields:

1. question_grounding
{
  "entities": [...],
  "attributes": [...]
}

2. operator_instructions

Allowed instruction formats:

{{"op":"Filter","columns":["...", "..."]}}
{{"op":"Normalize","column":"..."}}
{{"op":"Augment","source_columns":["..."],"target_column":"..."}}
{{"op":"Join","join_columns":["tableA.colA","tableB.colB"]}}

------------------------------------------------

Rules:
- Return exactly K sketches.
- Return only one JSON array.
- Do not add explanations.
- Do not invent tables/columns not in schema sketch.
- Column-table ownership must be valid: if an instruction provides both table and column, the column must belong to that table in schema sketch.
- For qualified columns like "table.column", the column must belong to the specified table.
- For Join, `join_columns` must contain exactly 2 qualified columns.
- For Join, the 2 columns in `join_columns` must come from 2 different tables.
- For ranking/order questions, include ranking metric(s) in question_grounding.attributes.
- If question requires columns from multiple tables, include Join.
- For multi-table sketches, downstream non-Join operators can only reference columns from tables already available in current context (base table + previously joined tables).
- If a downstream operator needs a new table, add a Join that introduces that table before the operator.
- Prefer minimal operators.

------------------------------------------------

Example 1

Question:
Please list the directions in which the trains with at least one empty-loaded car run.

Schema Sketch:
Title: railway.cars
Columns: "cars.id", "cars.train_id", "cars.position", "cars.shape", "cars.load_num"
/*
"cars.id": "1" | "4" | "2"
"cars.train_id": "1" | "2" | "3"
"cars.position": "1" | "2" | "3"
"cars.shape": "rectangle" | "bucket" | "elipse"
"cars.load_num": "3" | "0" | "1"
*/

Title: railway.trains
Columns: "trains.id", "trains.direction"
/*
"trains.id": "1" | "2" | "3"
"trains.direction": "east" | "west" | "east"
*/

Sketches:
[
  {
    "question_grounding": {
      "entities": ["trains with at least one empty-loaded car"],
      "attributes": ["direction"]
    },
    "operator_instructions": [
      {"op":"Join","join_columns":["cars.train_id","trains.id"]},
      {"op":"Filter","columns":["cars.load_num","trains.direction"]}
    ]
  }
]

Example 2

Question:
Among the trains that have at least one non-regular shaped car, what is the percentage of it running in the east direction?

Schema Sketch:
Title: railway.cars
Columns: "cars.id", "cars.train_id", "cars.shape"
/*
"cars.id": "1" | "4" | "2"
"cars.train_id": "1" | "2" | "3"
"cars.shape": "elipse" | "bucket" | "rectangle"
*/

Title: railway.trains
Columns: "trains.id", "trains.direction"
/*
"trains.id": "1" | "2" | "3"
"trains.direction": "east" | "west" | "east"
*/

Sketches:
[
  {
    "question_grounding": {
      "entities": ["trains with non-regular shaped cars"],
      "attributes": ["percentage running east"]
    },
    "operator_instructions": [
      {"op":"Join","join_columns":["cars.train_id","trains.id"]},
      {"op":"Augment","source_columns":["trains.direction"],"target_column":"is_east_train"},
      {"op":"Filter","columns":["cars.shape","cars.train_id","is_east_train"]}
    ]
  }
]
"""


QUERY_MULTI_SKETCH_PLANNER_STRICT = """
Generate exactly {K} candidate analysis sketches.

Allowed operators:
- Filter
- Normalize
- Augment
- Join

Each sketch must be a valid JSON object with exactly:
1) "question_grounding"
2) "operator_instructions"

Allowed instruction formats only:
{{"op":"Filter","columns":["...", "..."]}}
{{"op":"Normalize","column":"..."}}
{{"op":"Augment","source_columns":["..."],"target_column":"..."}}
{{"op":"Join","join_columns":["tableA.colA","tableB.colB"]}}

Rules:
- No explanations, no extra text.
- Only use tables/columns from schema sketch.
- Column-table ownership must be valid: if an instruction provides both table and column, the column must belong to that table in schema sketch.
- For qualified columns like "table.column", the column must belong to the specified table.
- For Join, `join_columns` must contain exactly 2 qualified columns.
- For Join, the 2 columns in `join_columns` must come from 2 different tables.
- Do not use Augment when target_column already exists.
- For multi-table sketches, downstream non-Join operators can only reference columns from tables already available in current context (base table + previously joined tables).
- If a downstream operator needs a new table, add a Join that introduces that table before the operator.
- For ranking/order questions (top/highest/lowest/least/most/first/last/rank), question_grounding.attributes must include ranking metric attributes.
- If multiple interpretations exist, make sketches semantically different.

Question:
{question}

Schema Sketch:
{schema_sketch}

Return exactly one JSON array with {K} sketches and nothing else.
"""
