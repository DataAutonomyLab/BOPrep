from ..tableqa.planner_prompt import *


DEMO_QA_SKETCH_PLANNER = """Generate QA-Sketch given the question and table to answer correctly.

If some columns need transformation before answering, use:
MAP([source_columns], "target_column_name")

Do not use STRFTIME, SUBSTRING, SUBSTR, SUBSTRING_INDEX, SPLIT_PART, SPLIT, EXTRACT.
Use MAP() instead.

Title: movie_platform.movies
Columns: "movie_title", "movie_release_year", "movie_popularity"
/*
"movie_title": "Pan's Labyrinth" | "Children of Men" | "The Lives of Others"
"movie_release_year": 2006 | 2006 | 2006
"movie_popularity": 6763 | 5684 | 5505
*/
Q: Which of the films released in 2006 was the most popular among Mubi users?
QA-Sketch: ```SELECT movie_title FROM w WHERE movie_release_year = 2006 ORDER BY movie_popularity DESC LIMIT 1```


Title: movie_platform.prepared_movies_ratings
Columns: "movies.movie_title", "ratings.rating_score"
/*
"movies.movie_title": "When Will I Be Loved" | "When Will I Be Loved" | "When Will I Be Loved"
"ratings.rating_score": 2 | 4 | 3
*/
Q: What is the average rating for movie titled 'When Will I Be Loved'?
QA-Sketch: ```SELECT AVG(`ratings.rating_score`) FROM w WHERE `movies.movie_title` = 'When Will I Be Loved'```


Title: book_publishing_company.prepared_sales_titles
Columns: "sales.payterms", "titles.title", "titles.price", "titles.pubdate"
/*
"sales.payterms": "ON invoice" | "ON invoice" | "Net 30"
"titles.title": "Is Anger the Enemy?" | "You Can Combat Computer Stress!" | "Sushi, Anyone?"
"titles.price": 10.95 | 2.99 | 14.99
"titles.pubdate": "1991-06-15 00:00:00.0" | "1991-06-30 00:00:00.0" | "1991-06-12 00:00:00.0"
*/
Q: List the title, price and publication date for all sales with 'ON invoice' payment terms.
QA-Sketch: ```SELECT `titles.title`, `titles.price`, `titles.pubdate` FROM w WHERE `sales.payterms` = 'ON invoice'```"""


DEMO_AUG_OP_GEN_PLANNER = """Output requirement for adding a derived column from existing columns.

Title: movie_platform.prepared_movies_ratings
/*
"movies.movie_title": "Welcome to the Dollhouse" | "Welcome to the Dollhouse" | "Welcome to the Dollhouse"
"ratings.rating_score": 5 | 3 | 4
*/
Q: For movie titled 'Welcome to the Dollhouse', how many percentage of the ratings were rated with highest score.
QA-Sketch: ```SELECT CAST(SUM(MAP(["ratings.rating_score"], "is_highest_score")) AS REAL) * 100 / COUNT(*) FROM w WHERE `movies.movie_title` = 'Welcome to the Dollhouse'```
New Column: `is_highest_score`
Requirement: ```Return 1 when ratings.rating_score equals 5; otherwise return 0.```"""


DEMO_NOR_OP_GEN_PLANNER = """Output requirement for normalizing a column to required format.

Title: movie_platform.prepared_movies_ratings_time
/*
"ratings.rating_timestamp_utc": "2020/04/10 16:55:12" | "2020-04-14 13:31:43" | "Apr 12 2020 12:04:00"
*/
Q: List all movie title rated in April 2020 from user who was a trialist.
QA-Sketch: ```SELECT `movies.movie_title` FROM w WHERE `ratings.user_trialist` = 1 AND `ratings.rating_timestamp_utc` LIKE '2020-04%'```
Requirement for normalizing the column `ratings.rating_timestamp_utc`: ```Normalize timestamp values to YYYY-MM-DD HH:MM:SS.```"""
