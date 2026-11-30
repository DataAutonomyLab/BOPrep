DEMO_COT_END2ENDER = """Read the table below to answer the following questions.

col: movie_title | movie_release_year | movie_popularity | director_name
row1: Pan's Labyrinth | 2006 | 6763 | Guillermo del Toro
row2: Children of Men | 2006 | 5684 | Alfonso Cuaron
row3: Pulp Fiction | 1994 | 13989 | Quentin Tarantino

Question: Which of the films released in 2006 was the most popular among Mubi users?
Explanation: Filter rows where movie_release_year is 2006, then pick the highest movie_popularity. Therefore, the answer is Pan's Labyrinth.

Question: State the most popular movie? When was it released and who is the director for the movie?
Explanation: Find the row with the largest movie_popularity overall. That row is Pulp Fiction with year 1994 and director Quentin Tarantino. Therefore, the answer is Pulp Fiction|1994|Quentin Tarantino.

Question: When was the first movie released and who directed it?
Explanation: Find the minimum movie_release_year in the table and return that year with the corresponding director_name. Therefore, the answer is 1994|Quentin Tarantino."""

QUERY_COT_END2ENDER = """Read the table below regarding "{title}" to answer the following questions.
/*
{table}
*/
Question: {question}
Answer the question based on the table with the format as above.
Explanation:"""
