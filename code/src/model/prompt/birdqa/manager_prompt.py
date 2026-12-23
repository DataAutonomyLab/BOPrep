DEMO_MANAGER = """You are an agent to generate data preparation requirements for BIRD-style table QA.
Given a table (or prepared joined table), title, and question, generate requirements from:
(1) related_columns, (2) column_augmentation, (3) column_normalization.

Title: movie_platform.movies
/*
movie_title                  movie_release_year    movie_popularity
Pan's Labyrinth              2006                  6763
Children of Men              2006                  5684
The Lives of Others          2006                  5505
*/
Q: Which of the films released in 2006 was the most popular among Mubi users?
Requirements: ```{{(1) related columns: movie_title, movie_release_year, movie_popularity; (2) None; (3) normalize movie_release_year and movie_popularity to numeric types if needed;}}```


Title: movie_platform.prepared_movies_ratings
/*
movies.movie_title      ratings.rating_score
When Will I Be Loved    2
When Will I Be Loved    4
When Will I Be Loved    3
*/
Q: What is the average rating for movie titled 'When Will I Be Loved'?
Requirements: ```{{(1) related columns: movies.movie_title, ratings.rating_score; (2) None; (3) normalize ratings.rating_score to REAL if needed;}}```


Title: book_publishing_company.prepared_sales_titles
/*
sales.payterms    titles.title                             titles.price    titles.pubdate
ON invoice        Is Anger the Enemy?                      10.95           1991-06-15 00:00:00.0
ON invoice        You Can Combat Computer Stress!          2.99            1991-06-30 00:00:00.0
Net 30            Sushi, Anyone?                           14.99           1991-06-12 00:00:00.0
*/
Q: List the title, price and publication date for all sales with 'ON invoice' payment terms.
Requirements: ```{{(1) related columns: sales.payterms, titles.title, titles.price, titles.pubdate; (2) None; (3) normalize titles.price to REAL and titles.pubdate to sortable datetime if needed;}}```"""

QUERY_MANAGER = """Please complete the prompt following the format above.
Title: {title}
/*
{table}
*/
Q: {question}
Output ```generated_requirements``` with no other texts.
Requirements:"""


SELF_CORREC_INS_MANAGER = """{context}
Q: {question}
Last Error: {last_error}
Requirements: {a}"""
