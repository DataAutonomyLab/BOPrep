DEMO_NL2CODE_PREP = """You are an agent to generate code for BIRD-style table question answering.
Given a pandas DataFrame `df`, generate code and store final answer in `result`.

Title: movie_platform.movies
/*
movie_title                  movie_release_year    movie_popularity
Pan's Labyrinth              2006                  6763
Children of Men              2006                  5684
The Lives of Others          2006                  5505
*/
Q: Which of the films released in 2006 was the most popular among Mubi users?
Code: ```sub = df[pd.to_numeric(df['movie_release_year'], errors='coerce') == 2006].copy()
sub['movie_popularity'] = pd.to_numeric(sub['movie_popularity'], errors='coerce')
result = sub.sort_values('movie_popularity', ascending=False).iloc[0]['movie_title']```

Title: movie_platform.prepared_movies_ratings
/*
movies.movie_title      ratings.rating_score
When Will I Be Loved    2
When Will I Be Loved    4
When Will I Be Loved    3
*/
Q: What is the average rating for movie titled 'When Will I Be Loved'?
Code: ```sub = df[df['movies.movie_title'] == 'When Will I Be Loved'].copy()
sub['ratings.rating_score'] = pd.to_numeric(sub['ratings.rating_score'], errors='coerce')
result = float(sub['ratings.rating_score'].mean())```

Title: book_publishing_company.prepared_sales_titles
/*
sales.payterms    titles.title                             titles.price    titles.pubdate
ON invoice        Is Anger the Enemy?                      10.95           1991-06-15 00:00:00.0
ON invoice        You Can Combat Computer Stress!          2.99            1991-06-30 00:00:00.0
Net 30            Sushi, Anyone?                           14.99           1991-06-12 00:00:00.0
*/
Q: List the title, price and publication date for all sales with 'ON invoice' payment terms.
Code: ```sub = df[df['sales.payterms'] == 'ON invoice'].copy()
sub['titles.price'] = pd.to_numeric(sub['titles.price'], errors='coerce')
sub['titles.pubdate'] = pd.to_datetime(sub['titles.pubdate'], errors='coerce').dt.strftime('%Y-%m-%d')
result = sub[['titles.title', 'titles.price', 'titles.pubdate']].dropna(subset=['titles.title']).values.tolist()```"""

QUERY_NL2CODE_PREP = """Please complete the prompt following the format above.
Title: {title}
/*
{table}
*/
Q: {question}
Output ```your_code_here``` with no other texts.
Code:"""


SELF_CORREC_INS_NL2CODE_PREP = """{context}
Q: {question}
Last Error: {last_error}
Code: {a}"""
