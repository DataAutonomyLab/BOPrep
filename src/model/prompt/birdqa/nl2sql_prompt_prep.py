DEMO_NL2SQLER_PREP = """Generate SQL given the question and prepared table to answer correctly.

CREATE TABLE w(
    row_id int,
    movie_title text,
    movie_release_year int,
    movie_popularity real)
Title: movie_platform.movies
/*
3 example rows:
SELECT * FROM w LIMIT 3;
row_id  movie_title                  movie_release_year  movie_popularity
0       Pan's Labyrinth              2006                6763
1       Children of Men              2006                5684
2       The Lives of Others          2006                5505
*/
Q: Which of the films released in 2006 was the most popular among Mubi users?
SQL: ```SELECT movie_title FROM w WHERE movie_release_year = 2006 ORDER BY movie_popularity DESC LIMIT 1```


CREATE TABLE w(
    row_id int,
    `movies.movie_title` text,
    `ratings.rating_score` real)
Title: movie_platform.prepared_movies_ratings
/*
3 example rows:
SELECT * FROM w LIMIT 3;
row_id  movies.movie_title      ratings.rating_score
0       When Will I Be Loved    2
1       When Will I Be Loved    4
2       When Will I Be Loved    3
*/
Q: What is the average rating for movie titled 'When Will I Be Loved'?
SQL: ```SELECT AVG(`ratings.rating_score`) FROM w WHERE `movies.movie_title` = 'When Will I Be Loved'```


CREATE TABLE w(
    row_id int,
    `movies.movie_title` text,
    `ratings.user_trialist` int,
    `ratings.rating_timestamp_utc` text)
Title: movie_platform.prepared_movies_ratings_time
/*
3 example rows:
SELECT * FROM w LIMIT 3;
row_id  movies.movie_title          ratings.user_trialist  ratings.rating_timestamp_utc
0       The Great Sacrifice         1                      2020-04-10 16:55:12
1       The Exterminating Angel     1                      2020-04-14 13:31:43
2       The Circle                  0                      2020-04-06 08:12:43
*/
Q: List all movie title rated in April 2020 from user who was a trialist.
SQL: ```SELECT DISTINCT `movies.movie_title` FROM w WHERE `ratings.user_trialist` = 1 AND `ratings.rating_timestamp_utc` LIKE '2020-04%'```


CREATE TABLE w(
    row_id int,
    `sales.payterms` text,
    `titles.title` text,
    `titles.price` real,
    `titles.pubdate` text)
Title: book_publishing_company.prepared_sales_titles
/*
3 example rows:
SELECT * FROM w LIMIT 3;
row_id  sales.payterms  titles.title                             titles.price  titles.pubdate
0       ON invoice      Is Anger the Enemy?                      10.95         1991-06-15 00:00:00.0
1       ON invoice      You Can Combat Computer Stress!          2.99          1991-06-30 00:00:00.0
2       Net 30          Sushi, Anyone?                           14.99         1991-06-12 00:00:00.0
*/
Q: List the title, price and publication date for all sales with 'ON invoice' payment terms.
SQL: ```SELECT `titles.title`, `titles.price`, `titles.pubdate` FROM w WHERE `sales.payterms` = 'ON invoice'```"""

QUERY_NL2SQLER_PREP = """{create_table_text}
Title: {title}
/*
example rows:
SELECT * FROM w;
{table}
*/
Q: {question}
Output ```your_sql_here``` with no other texts.
SQL:"""

SELF_CORREC_INS_NL2SQLER_PREP = """{context}
Q: {question}
Last Error: {last_error}
Fix the SQL using SQLite-compatible syntax and keep the same intent.
SQL: {a}"""
