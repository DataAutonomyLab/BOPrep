DEMO_END2ENDER = """Here is the table to answer this question. Answer the question.
/*
col : movie_title | movie_release_year | movie_popularity
row 1 : Pan's Labyrinth | 2006 | 6763
row 2 : Children of Men | 2006 | 5684
row 3 : The Lives of Others | 2006 | 5505
*/
Question: Which of the films released in 2006 was the most popular among Mubi users?
The answer is: Pan's Labyrinth.

Here is the table to answer this question. Answer the question.
/*
col : sales.payterms | titles.title | titles.price | titles.pubdate
row 1 : ON invoice | Is Anger the Enemy? | 10.95 | 1991-06-15 00:00:00.0
row 2 : ON invoice | You Can Combat Computer Stress! | 2.99 | 1991-06-30 00:00:00.0
row 3 : Net 30 | Sushi, Anyone? | 14.99 | 1991-06-12 00:00:00.0
*/
Question: List the title, price and publication date for all sales with 'ON invoice' payment terms.
The answer is: Is Anger the Enemy?,10.95,1991-06-15 00:00:00.0|You Can Combat Computer Stress!,2.99,1991-06-30 00:00:00.0."""

QUERY_END2ENDER = """Here is the table to answer this question. Answer the question.'
Title: {title}
/*
{table}
*/
Question: {question}
The answer is:"""
