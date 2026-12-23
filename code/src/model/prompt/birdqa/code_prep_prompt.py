DEMO_CODE_PREP = """You are an agent to generate code to prepare table data for BIRD-style questions.
Given table, title, and question, generate code addressing:
(1) redundancy: keep relevant columns,
(2) inconsistency: normalize formats/types,
(3) incompleteness: derive needed columns.
The final prepared table must be stored in `df`.

Title: movie_platform.prepared_movies_ratings
/*
movies.movie_title              ratings.rating_score
Welcome to the Dollhouse        5
Welcome to the Dollhouse        3
Welcome to the Dollhouse        4
*/
Q: For movie titled 'Welcome to the Dollhouse', how many percentage of the ratings were rated with highest score.
Requirements: (1) related columns: movies.movie_title, ratings.rating_score; (2) generate is_highest_score from ratings.rating_score == 5; (3) normalize ratings.rating_score to numeric.
Code: ```df = df[['movies.movie_title', 'ratings.rating_score']].copy()
df['ratings.rating_score'] = pd.to_numeric(df['ratings.rating_score'], errors='coerce')
df['is_highest_score'] = (df['ratings.rating_score'] == 5).astype(int)```


Title: movie_platform.prepared_movies_ratings_time
/*
movies.movie_title            ratings.user_trialist    ratings.rating_timestamp_utc
The Great Sacrifice           1                        2020/04/10 16:55:12
The Exterminating Angel       1                        2020-04-14 13:31:43
The Circle                    0                        Apr 06 2020 08:12:43
*/
Q: List all movie title rated in April 2020 from user who was a trialist.
Requirements: (1) related columns: movies.movie_title, ratings.user_trialist, ratings.rating_timestamp_utc; (2) None; (3) normalize user_trialist to int and rating_timestamp_utc to YYYY-MM-DD HH:MM:SS.
Code: ```df = df[['movies.movie_title', 'ratings.user_trialist', 'ratings.rating_timestamp_utc']].copy()
df['ratings.user_trialist'] = pd.to_numeric(df['ratings.user_trialist'], errors='coerce').fillna(0).astype(int)
df['ratings.rating_timestamp_utc'] = pd.to_datetime(df['ratings.rating_timestamp_utc'], errors='coerce').dt.strftime('%Y-%m-%d %H:%M:%S')```"""

QUERY_CODE_PREP = """Please complete the prompt following the format above.
Title: {title}
/*
{table}
*/
Q: {question}
Do not define the object `df` in your code, because this object will be directly input. 
Code:"""


SELF_CORREC_INS_CODE_PREP = """{context}
Q: {question}
Last Error: {last_error}
Code: {a}"""
