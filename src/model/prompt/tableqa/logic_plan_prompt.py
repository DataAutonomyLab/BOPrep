DEMO_MULTI_SKETCH_PLANNER = """
Generate multiple analysis sketches that describe how to prepare the input table for answering the question.

Each sketch represents a possible interpretation of the question in terms of data preparation operations.

Only use the following operators:

Filter
Normalize
Augment

Operator meanings:

Filter:
Keep only the columns necessary for answering the question.

Normalize:
Standardize the format or data type of a column.

Augment:
Create a new column from one or more existing columns.

------------------------------------------------

Each sketch must contain two fields.

1. question_grounding

Use exactly this format:

{
  "entities": [...],
  "attributes": [...]
}

entities:
objects or entities mentioned in the question

attributes:
properties or measurements of interest

2. operator_instructions

Allowed instruction formats:

Filter:
{"op":"Filter","columns":["...", "..."]}

Normalize:
{"op":"Normalize","column":"..."}

Augment (single column):
{"op":"Augment","source_columns":["..."],"target_column":"..."}

Augment (multiple columns):
{"op":"Augment","source_columns":["...","..."],"target_column":"..."}

------------------------------------------------

Generate semantically diverse sketches.

Different sketches may assume:
- different relevant attributes
- different derived attributes
- different columns to keep

Avoid sketches that differ only by operator order.

Prefer sketches with minimal operators.

If the question asks for ranking/order semantics (e.g., top/highest/lowest/least/most/first/last/rank),
the "attributes" field in question_grounding must include the ranking-relevant attribute(s)
(the metric used to rank/order), not only the final answer entity column.

------------------------------------------------

Return K sketches in JSON format.
Return only the JSON array.

------------------------------------------------

Example 1

Title: Fabrice Santoro
Columns: "name", "career\\nwin-loss"
Row count: 3
Column count: 2
First row: name="australian open"; career\\nwin-loss="22-18"
Last row: name="wimbledon"; career\\nwin-loss="11-14"

Q: did he win more at the australian open or indian wells?

Sketches:
[
{
 "question_grounding":{
  "entities":["australian open","indian wells"],
  "attributes":["win_number"]
 },
 "operator_instructions":[
  {"op":"Filter","columns":["name","career\\nwin-loss"]},
  {"op":"Augment","source_columns":["career\\nwin-loss"],"target_column":"win_number"}
 ]
},
{
 "question_grounding":{
  "entities":["australian open","indian wells"],
  "attributes":["win_number"]
 },
 "operator_instructions":[
  {"op":"Augment","source_columns":["career\\nwin-loss"],"target_column":"win_number"}
 ]
}
]

------------------------------------------------

Example 2

Title: List of mayors of New York City
Columns: "mayor", "salary"
Row count: 4
Column count: 2
First row: mayor="A"; salary="5000"
Last row: mayor="D"; salary="10,000"

Q: what is the average salary of the mayors of New York City?

Sketches:
[
{
 "question_grounding":{
  "entities":["mayors of New York City"],
  "attributes":["salary"]
 },
 "operator_instructions":[
  {"op":"Filter","columns":["salary"]},
  {"op":"Normalize","column":"salary"}
 ]
},
{
 "question_grounding":{
  "entities":["mayors of New York City"],
  "attributes":["salary"]
 },
 "operator_instructions":[
  {"op":"Normalize","column":"salary"}
 ]
}
]

------------------------------------------------

Example 3

Title: 2007-08 NHL season
Columns: "date", "team_a", "team_b"
Row count: 3
Column count: 3
First row: date="2007-10-4"; team_a="1"; team_b="2"
Last row: date="2013-5-1"; team_a="1"; team_b="4"

Q: which game had the largest score difference?

Sketches:
[
{
 "question_grounding":{
  "entities":["game"],
  "attributes":["score_difference"]
 },
 "operator_instructions":[
  {"op":"Filter","columns":["team_a","team_b","date"]},
  {"op":"Augment","source_columns":["team_a","team_b"],"target_column":"score_difference"}
 ]
},
{
 "question_grounding":{
  "entities":["game"],
  "attributes":["score_difference"]
 },
 "operator_instructions":[
  {"op":"Augment","source_columns":["team_a","team_b"],"target_column":"score_difference"}
 ]
}
]
"""


QUERY_MULTI_SKETCH_PLANNER_STRICT = """
Generate exactly {K} candidate analysis sketches.

Only use these operators:
- Filter
- Normalize
- Augment

Do not use any other operators.

Each sketch must be a valid JSON object with exactly two fields:
1. "question_grounding"
2. "operator_instructions"

Allowed operator instruction formats only:

{{"op":"Filter","columns":["...", "..."]}}
{{"op":"Normalize","column":"..."}}
{{"op":"Augment","source_columns":["..."],"target_column":"..."}}

Rules:
- Do not generate explanations.
- Do not generate extra text.
- Do not invent columns not shown in the schema sketch.
- Do not use Augment when target_column already exists in schema columns.
- Do not use Augment when target_column is derived by aggregating source_columns (e.g., total/sum/avg/count/min/max from a single source column).
- For arithmetic/ranking/comparison/time/count questions, avoid Filter-only sketches when Normalize or Augment is needed.
- For ranking/order questions (e.g., top/highest/lowest/least/most/first/last/rank), question_grounding.attributes must include the ranking metric attribute(s), not only the answer entity.
- If multiple interpretations are possible, make the sketches meaningfully different.

Question:
{question}

Schema Sketch:
{schema_sketch}

Return exactly one JSON array with {K} sketches and nothing else.
"""
