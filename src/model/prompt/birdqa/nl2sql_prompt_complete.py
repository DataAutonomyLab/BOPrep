DEMO_NL2SQLER_COMPLETE = """Generate SQL given the question and table to answer correctly.

CREATE TABLE w(
    row_id int,
    `movies.movie_title` text,
    `ratings.rating_score` real)
/*
Title: movie_platform.prepared_movies_ratings
3 example rows:
SELECT * FROM w LIMIT 3;
row_id  movies.movie_title      ratings.rating_score
0       When Will I Be Loved    2
1       When Will I Be Loved    4
2       When Will I Be Loved    3
*/
Q: What is the average rating for movie titled 'When Will I Be Loved'?
SQL: SELECT AVG(`ratings.rating_score`) FROM w WHERE `movies.movie_title` = 'When Will I Be Loved'


CREATE TABLE w(
    row_id int,
    movie_title text,
    movie_release_year int,
    movie_popularity real)
/*
Title: movie_platform.movies
3 example rows:
SELECT * FROM w LIMIT 3;
row_id  movie_title                  movie_release_year  movie_popularity
0       Pan's Labyrinth              2006                6763
1       Children of Men              2006                5684
2       The Lives of Others          2006                5505
*/
Q: Which of the films released in 2006 was the most popular among Mubi users?
SQL: SELECT movie_title FROM w WHERE movie_release_year = 2006 ORDER BY movie_popularity DESC LIMIT 1


CREATE TABLE w(
    row_id int,
    `sales.payterms` text,
    `titles.title` text,
    `titles.price` real,
    `titles.pubdate` text)
/*
Title: book_publishing_company.prepared_sales_titles
3 example rows:
SELECT * FROM w LIMIT 3;
row_id  sales.payterms  titles.title                             titles.price  titles.pubdate
0       ON invoice      Is Anger the Enemy?                      10.95         1991-06-15 00:00:00.0
1       ON invoice      You Can Combat Computer Stress!          2.99          1991-06-30 00:00:00.0
2       Net 30          Sushi, Anyone?                           14.99         1991-06-12 00:00:00.0
*/
Q: List the title, price and publication date for all sales with 'ON invoice' payment terms.
SQL: SELECT `titles.title`, `titles.price`, `titles.pubdate` FROM w WHERE `sales.payterms` = 'ON invoice'


CREATE TABLE w(
    row_id int,
    `movies.movie_title` text,
    `ratings.rating_score` int)
/*
Title: movie_platform.prepared_movies_ratings
3 example rows:
SELECT * FROM w LIMIT 3;
row_id  movies.movie_title              ratings.rating_score
0       Welcome to the Dollhouse        5
1       Welcome to the Dollhouse        3
2       Welcome to the Dollhouse        4
*/
Q: For movie titled 'Welcome to the Dollhouse', how many percentage of the ratings were rated with highest score.
SQL: SELECT CAST(SUM(CASE WHEN `ratings.rating_score` = 5 THEN 1 ELSE 0 END) AS REAL) * 100 / COUNT(*) FROM w WHERE `movies.movie_title` = 'Welcome to the Dollhouse'"""

QUERY_NL2SQLER_COMPLETE = """{create_table_text}
/*
Title: {title}
example rows:
SELECT * FROM w;
{table}
*/
Q: {question}
Rules (must follow):
- Use SQLite-compatible SQL only.
- Do NOT use: SUBSTRING_INDEX, DATEDIFF, ::type casts, UNSIGNED, ILIKE.
- Use CAST(x AS INTEGER/REAL/TEXT) when needed.
- Escape single quote inside string literals by doubling it: ''.
- SQL clause order must be valid (WHERE before ORDER BY/LIMIT).
- If question asks for aggregation on the last/first N rows, first select those rows in a subquery, then aggregate on the outer query.
SQL:"""

SELF_CORREC_INS_NL2SQLER_COMPLETE = """{context}
Q: {question}
Last Error: {last_error}
Fix the SQL using SQLite-compatible syntax and keep the same intent.
SQL: {a}"""
