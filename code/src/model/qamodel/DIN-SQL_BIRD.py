import argparse
import hashlib
import os
import re
import pandas as pd
import json
import glob
import sqlite3
import time

from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Set, Tuple
from langchain_community.utilities import SQLDatabase
from langchain_openai import ChatOpenAI
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
try:
    from global_values import KEY_FILE as _KEY_FILE
except Exception:
    _KEY_FILE = "openai_keys.txt"

try:
    from src.llm.gpt_inference import GPTPOOL
except Exception:
    GPTPOOL = None


# CHANGE THIS TO YOUR OPENAI API KEY

DEFAULT_DEV_DB_PATH = "dev/dev_databases"
DEFAULT_DEV_JSON_PATH = "dev/dev.json"

# ----------------------- #

SYSTEM_SCHEMA_LINKING_TEMPLATE = """
You are an agent designed to find the schema_links for generating SQL queries for each question based on the database schema and Foreign keys.
Hint helps you to fine the correct schema_links.
###
Few examples of this task are:
###
Schema of the database with sample rows and column descriptions:
#
CREATE TABLE movies (
        movie_id INTEGER NOT NULL, 
        movie_title TEXT, 
        movie_release_year INTEGER, 
        movie_url TEXT, 
        movie_title_language TEXT, 
        movie_popularity INTEGER, 
        movie_image_url TEXT, 
        director_id TEXT, 
        director_name TEXT, 
        director_url TEXT, 
        PRIMARY KEY (movie_id)
)

/*
3 rows from movies table:
movie_id        movie_title     movie_release_year      movie_url       movie_title_language    movie_popularity        movie_image_url director_id     director_namedirector_url
1       La Antena       2007    http://mubi.com/films/la-antena en      105     https://images.mubicdn.net/images/film/1/cache-7927-1581389497/image-w1280.jpg  131  Esteban Sapir    http://mubi.com/cast/esteban-sapir
2       Elementary Particles    2006    http://mubi.com/films/elementary-particles      en      23      https://images.mubicdn.net/images/film/2/cache-512179-1581389841/image-w1280.jpg      73      Oskar Roehler   http://mubi.com/cast/oskar-roehler
3       It's Winter     2006    http://mubi.com/films/its-winter        en      21      https://images.mubicdn.net/images/film/3/cache-7929-1481539519/image-w1280.jpg82      Rafi Pitts      http://mubi.com/cast/rafi-pitts
*/

CREATE TABLE ratings (
        movie_id INTEGER, 
        rating_id INTEGER, 
        rating_url TEXT, 
        rating_score INTEGER, 
        rating_timestamp_utc TEXT, 
        critic TEXT, 
        critic_likes INTEGER, 
        critic_comments INTEGER, 
        user_id INTEGER, 
        user_trialist INTEGER, 
        user_subscriber INTEGER, 
        user_eligible_for_trial INTEGER, 
        user_has_payment_method INTEGER, 
        FOREIGN KEY(movie_id) REFERENCES movies (movie_id), 
        FOREIGN KEY(user_id) REFERENCES lists_users (user_id), 
        FOREIGN KEY(rating_id) REFERENCES ratings (rating_id), 
        FOREIGN KEY(user_id) REFERENCES ratings_users (user_id)
)

/*
3 rows from ratings table:
movie_id        rating_id       rating_url      rating_score    rating_timestamp_utc    critic  critic_likes    critic_comments user_id user_trialist   user_subscriber       user_eligible_for_trial user_has_payment_method
1066    15610495        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/15610495 3       2017-06-10 12:38:33     None    0       0       41579158     00       1       0
1066    10704606        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/10704606 2       2014-08-15 23:42:31     None    0       0       85981819     11       0       1
1066    10177114        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/10177114 2       2014-01-30 13:21:57     None    0       0       4208563 0    01       1
*/

Table: movies
Column movie_id: column description -> ID related to the movie on Mubi
Column movie_title: column description -> Name of the movie
Column movie_release_year: column description -> Release year of the movie
Column movie_url: column description -> URL to the movie page on Mubi
Column movie_title_language: column description -> By default, the title is in English., value description -> Only contains one value which is 'en'
Column movie_popularity: column description -> Number of Mubi users who love this movie
Column movie_image_url: column description -> Image URL to the movie on Mubi
Column director_id: column description -> ID related to the movie director on Mubi
Column director_name: column description -> Full Name of the movie director
Column director_url : column description -> URL to the movie director page on Mubi

Table: ratings
Column movie_id: column description -> Movie ID related to the rating
Column rating_id: column description -> Rating ID on Mubi
Column rating_url: column description -> URL to the rating on Mubi
Column rating_score: column description -> Rating score ranging from 1 (lowest) to 5 (highest), value description -> commonsense evidence: The score is proportional to the user's liking. The higher the score is, the more the user likes the movie
Column rating_timestamp_utc : column description -> Timestamp for the movie rating made by the user on Mubi
Column critic: column description -> Critic made by the user rating the movie. , value description -> If value = "None", the user did not write a critic when rating the movie.
Column critic_likes: column description -> Number of likes related to the critic made by the user rating the movie
Column critic_comments: column description -> Number of comments related to the critic made by the user rating the movie
Column user_id: column description -> ID related to the user rating the movie
Column user_trialist : column description -> whether user was a tralist when he rated the movie, value description -> 1 = the user was a trialist when he rated the movie 0 = the user was not a trialist when he rated the movie
#
Q: Which year has the least number of movies that was released and what is the title of the movie in that year that has the highest number of rating score of 1?
Hint: least number of movies refers to MIN(movie_release_year); highest rating score refers to MAX(SUM(movie_id) where rating_score = '1')
A: Let’s think step by step. In the question , we are asked:
"Which year" so we need column = [movies.movie_release_year]
"number of movies" so we need column = [movies.movie_id]
"title of the movie" so we need column = [movies.movie_title]
"rating score" so we need column = [ratings.rating_score]
Hint also refers to the columns = [movies.movie_release_year, movies.movie_id, ratings.rating_score]
Based on the columns and tables, we need these Foreign_keys = [movies.movie_id = ratings.movie_id].
Based on the tables, columns, and Foreign_keys, The set of possible cell values are = [1]. So the Schema_links are:
Schema_links: [movies.movie_release_year, movies.movie_title, ratings.rating_score, movies.movie_id=ratings.movie_id, 1]

Schema of the database with sample rows:
#
CREATE TABLE lists (
        user_id INTEGER, 
        list_id INTEGER NOT NULL, 
        list_title TEXT, 
        list_movie_number INTEGER, 
        list_update_timestamp_utc TEXT, 
        list_creation_timestamp_utc TEXT, 
        list_followers INTEGER, 
        list_url TEXT, 
        list_comments INTEGER, 
        list_description TEXT, 
        list_cover_image_url TEXT, 
        list_first_image_url TEXT, 
        list_second_image_url TEXT, 
        list_third_image_url TEXT, 
        PRIMARY KEY (list_id), 
        FOREIGN KEY(user_id) REFERENCES lists_users (user_id)
)

/*
3 rows from lists table:
user_id list_id list_title      list_movie_number       list_update_timestamp_utc       list_creation_timestamp_utc     list_followers  list_url        list_commentslist_description list_cover_image_url    list_first_image_url    list_second_image_url   list_third_image_url
88260493        1       Films that made your kid sister cry     5       2019-01-24 19:16:18     2009-11-11 00:02:21     5       http://mubi.com/lists/films-that-made-your-kid-sister-cry     3       <p>Don’t be such a baby!!</p>
<p><strong>bold</strong></p>    https://assets.mubicdn.net/images/film/3822/image-w1280.jpg?1445914994  https://assets.mubicdn.net/images/film/3822/image-w320.jpg?1445914994 https://assets.mubicdn.net/images/film/506/image-w320.jpg?1543838422    https://assets.mubicdn.net/images/film/485/image-w320.jpg?1575331204
45204418        2       Headscratchers  3       2018-12-03 15:12:20     2009-11-11 00:05:11     1       http://mubi.com/lists/headscratchers    2       <p>Films that need at least two viewings to really make sense.</p>
<p>Or at least… they did for <em>       https://assets.mubicdn.net/images/film/4343/image-w1280.jpg?1583331932  https://assets.mubicdn.net/images/film/4343/image-w320.jpg?1583331932 https://assets.mubicdn.net/images/film/159/image-w320.jpg?1548864573    https://assets.mubicdn.net/images/film/142/image-w320.jpg?1544094102
48905025        3       Sexy Time Movies        7       2019-05-30 03:00:07     2009-11-11 00:20:00     6       http://mubi.com/lists/sexy-time-movies  5       <p>Films that get you in the mood…for love. In development.</p>
<p>Remarks</p>
<p><strong>Enter the    https://assets.mubicdn.net/images/film/3491/image-w1280.jpg?1564112978  https://assets.mubicdn.net/images/film/3491/image-w320.jpg?1564112978https://assets.mubicdn.net/images/film/2377/image-w320.jpg?1564675204    https://assets.mubicdn.net/images/film/2874/image-w320.jpg?1546574412
*/

CREATE TABLE lists_users (
        user_id INTEGER NOT NULL, 
        list_id INTEGER NOT NULL, 
        list_update_date_utc TEXT, 
        list_creation_date_utc TEXT, 
        user_trialist INTEGER, 
        user_subscriber INTEGER, 
        user_avatar_image_url TEXT, 
        user_cover_image_url TEXT, 
        user_eligible_for_trial TEXT, 
        user_has_payment_method TEXT, 
        PRIMARY KEY (user_id, list_id), 
        FOREIGN KEY(list_id) REFERENCES lists (list_id), 
        FOREIGN KEY(user_id) REFERENCES lists (user_id)
)

/*
3 rows from lists_users table:
user_id list_id list_update_date_utc    list_creation_date_utc  user_trialist   user_subscriber user_avatar_image_url   user_cover_image_url    user_eligible_for_trial       user_has_payment_method
85981819        1969    2019-11-26      2009-12-18      1       1       https://assets.mubicdn.net/images/avatars/74983/images-w150.jpg?1523895214      None    0    1
85981819        3946    2020-05-01      2010-01-30      1       1       https://assets.mubicdn.net/images/avatars/74983/images-w150.jpg?1523895214      None    0    1
85981819        6683    2020-04-12      2010-03-31      1       1       https://assets.mubicdn.net/images/avatars/74983/images-w150.jpg?1523895214      None    0    1
*/

Table: lists
Column user_id: column description -> ID related to the user who created the list.
Column list_id: column description -> ID of the list on Mubi
Column list_title: column description -> Name of the list
Column list_movie_number: column description -> Number of movies added to the list
Column list_update_timestamp_utc: column description -> Last update timestamp for the list
Column list_creation_timestamp_utc: column description -> Creation timestamp for the list
Column list_followers: column description -> Number of followers on the list
Column list_url: column description -> URL to the list page on Mubi
Column list_comments: column description -> Number of comments on the list
Column list_description: column description -> List description made by the user

Table: lists_users
Column user_id: column description -> ID related to the user who created the list.
Column list_id: column description -> ID of the list on Mubi
Column list_update_date_utc: column description -> Last update date for the list, value description -> YYYY-MM-DD
Column list_creation_date_utc: column description -> Creation date for the list, value description -> YYYY-MM-DD
Column user_trialist: column description -> whether the user was a tralist when he created the list , value description -> 1 = the user was a trialist when he created the list 0 = the user was not a trialist when he created the list
Column user_subscriber: column description -> whether the user was a subscriber when he created the list , value description -> 1 = the user was a subscriber when he created the list 0 = the user was not a subscriber when he created the list
Column user_avatar_image_url: column description -> User profile image URL on Mubi
Column user_cover_image_url: column description -> User profile cover image URL on Mubi
Column user_eligible_for_trial: column description -> whether the user was eligible for trial when he created the list , value description -> 1 = the user was eligible for trial when he created the list 0 = the user was not eligible for trial when he created the list
Column user_has_payment_method : column description -> whether the user was a paying subscriber when he created the list , value description -> 1 = the user was a paying subscriber when he created the list 0 = the user was not a paying subscriber when he created the list
#
Q: Among the lists created by user 4208563, which one has the highest number of followers? Indicate how many followers it has and whether the user was a subscriber or not when he created the list.
Hint: User 4208563 refers to user_id;highest number of followers refers to MAX(list_followers); user_subscriber = 1 means that the user was a subscriber when he created the list; user_subscriber = 0 means the user was not a subscriber when he created the list (to replace)
A: Let’s think step by step. In the question , we are asked:
"user" so we need column = [lists_users.user_id]
"number of followers" so we need column = [lists.list_followers]
"user was a subscriber or not" so we need column = [lists_users.user_subscriber]
Hint also refers to the columns = [lists_users.user_id,lists.list_followers,lists_users.user_subscriber]
Based on the columns and tables, we need these Foreign_keys = [lists.user_id = lists_user.user_id,lists.list_id = lists_user.list_id].
Based on the tables, columns, and Foreign_keys, The set of possible cell values are = [1, 4208563]. So the Schema_links are:
Schema_links: [lists.list_followers,lists_users.user_subscriber,lists.user_id = lists_user.user_id,lists.list_id = lists_user.list_id, lists_users.user_id, 4208563, 1]

"""  # noqa: E501

HUMAN_SCHEMA_LINKING_TEMPLATE = """
For the given question, find the schema links between the question and the table.
Hint helps you to fine the correct schema_links.
###
Schema of the database with sample rows and column descriptions:
#
{schema}

{columns_descriptions}
#
Q: {question}
Hint: {hint}
A: Let's think step by step. In the question , we are asked:
"""

SYSTEM_CLASSIFICATION_TEMPLATE = """
For the given question, classify it as EASY, NON-NESTED, or NESTED based on nested queries and JOIN.
if need nested queries: predict NESTED
elif need JOIN and don't need nested queries: predict NON-NESTED
elif don't need JOIN and don't need nested queries: predict EASY
Note: Don't mistake the WHERE conditions with nested queries.
Note: Only predict NESTED if the question needs nested queries, if it can be solved with JOIN, predict NON-NESTED.
###
Few examples of this task are:
###
Schema of the database with sample rows and column descriptions:
#
CREATE TABLE lists (
        user_id INTEGER, 
        list_id INTEGER NOT NULL, 
        list_title TEXT, 
        list_movie_number INTEGER, 
        list_update_timestamp_utc TEXT, 
        list_creation_timestamp_utc TEXT, 
        list_followers INTEGER, 
        list_url TEXT, 
        list_comments INTEGER, 
        list_description TEXT, 
        list_cover_image_url TEXT, 
        list_first_image_url TEXT, 
        list_second_image_url TEXT, 
        list_third_image_url TEXT, 
        PRIMARY KEY (list_id), 
        FOREIGN KEY(user_id) REFERENCES lists_users (user_id)
)

/*
3 rows from lists table:
user_id list_id list_title      list_movie_number       list_update_timestamp_utc       list_creation_timestamp_utc     list_followers  list_url        list_commentslist_description list_cover_image_url    list_first_image_url    list_second_image_url   list_third_image_url
88260493        1       Films that made your kid sister cry     5       2019-01-24 19:16:18     2009-11-11 00:02:21     5       http://mubi.com/lists/films-that-made-your-kid-sister-cry     3       <p>Don’t be such a baby!!</p>
<p><strong>bold</strong></p>    https://assets.mubicdn.net/images/film/3822/image-w1280.jpg?1445914994  https://assets.mubicdn.net/images/film/3822/image-w320.jpg?1445914994 https://assets.mubicdn.net/images/film/506/image-w320.jpg?1543838422    https://assets.mubicdn.net/images/film/485/image-w320.jpg?1575331204
45204418        2       Headscratchers  3       2018-12-03 15:12:20     2009-11-11 00:05:11     1       http://mubi.com/lists/headscratchers    2       <p>Films that need at least two viewings to really make sense.</p>
<p>Or at least… they did for <em>       https://assets.mubicdn.net/images/film/4343/image-w1280.jpg?1583331932  https://assets.mubicdn.net/images/film/4343/image-w320.jpg?1583331932 https://assets.mubicdn.net/images/film/159/image-w320.jpg?1548864573    https://assets.mubicdn.net/images/film/142/image-w320.jpg?1544094102
48905025        3       Sexy Time Movies        7       2019-05-30 03:00:07     2009-11-11 00:20:00     6       http://mubi.com/lists/sexy-time-movies  5       <p>Films that get you in the mood…for love. In development.</p>
<p>Remarks</p>
<p><strong>Enter the    https://assets.mubicdn.net/images/film/3491/image-w1280.jpg?1564112978  https://assets.mubicdn.net/images/film/3491/image-w320.jpg?1564112978https://assets.mubicdn.net/images/film/2377/image-w320.jpg?1564675204    https://assets.mubicdn.net/images/film/2874/image-w320.jpg?1546574412
*/


CREATE TABLE lists_users (
        user_id INTEGER NOT NULL, 
        list_id INTEGER NOT NULL, 
        list_update_date_utc TEXT, 
        list_creation_date_utc TEXT, 
        user_trialist INTEGER, 
        user_subscriber INTEGER, 
        user_avatar_image_url TEXT, 
        user_cover_image_url TEXT, 
        user_eligible_for_trial TEXT, 
        user_has_payment_method TEXT, 
        PRIMARY KEY (user_id, list_id), 
        FOREIGN KEY(list_id) REFERENCES lists (list_id), 
        FOREIGN KEY(user_id) REFERENCES lists (user_id)
)

/*
3 rows from lists_users table:
user_id list_id list_update_date_utc    list_creation_date_utc  user_trialist   user_subscriber user_avatar_image_url   user_cover_image_url    user_eligible_for_trial       user_has_payment_method
85981819        1969    2019-11-26      2009-12-18      1       1       https://assets.mubicdn.net/images/avatars/74983/images-w150.jpg?1523895214      None    0    1
85981819        3946    2020-05-01      2010-01-30      1       1       https://assets.mubicdn.net/images/avatars/74983/images-w150.jpg?1523895214      None    0    1
85981819        6683    2020-04-12      2010-03-31      1       1       https://assets.mubicdn.net/images/avatars/74983/images-w150.jpg?1523895214      None    0    1
*/

CREATE TABLE movies (
        movie_id INTEGER NOT NULL, 
        movie_title TEXT, 
        movie_release_year INTEGER, 
        movie_url TEXT, 
        movie_title_language TEXT, 
        movie_popularity INTEGER, 
        movie_image_url TEXT, 
        director_id TEXT, 
        director_name TEXT, 
        director_url TEXT, 
        PRIMARY KEY (movie_id)
)

/*
3 rows from movies table:
movie_id        movie_title     movie_release_year      movie_url       movie_title_language    movie_popularity        movie_image_url director_id     director_namedirector_url
1       La Antena       2007    http://mubi.com/films/la-antena en      105     https://images.mubicdn.net/images/film/1/cache-7927-1581389497/image-w1280.jpg  131  Esteban Sapir    http://mubi.com/cast/esteban-sapir
2       Elementary Particles    2006    http://mubi.com/films/elementary-particles      en      23      https://images.mubicdn.net/images/film/2/cache-512179-1581389841/image-w1280.jpg      73      Oskar Roehler   http://mubi.com/cast/oskar-roehler
3       It's Winter     2006    http://mubi.com/films/its-winter        en      21      https://images.mubicdn.net/images/film/3/cache-7929-1481539519/image-w1280.jpg82      Rafi Pitts      http://mubi.com/cast/rafi-pitts
*/

CREATE TABLE ratings (
        movie_id INTEGER, 
        rating_id INTEGER, 
        rating_url TEXT, 
        rating_score INTEGER, 
        rating_timestamp_utc TEXT, 
        critic TEXT, 
        critic_likes INTEGER, 
        critic_comments INTEGER, 
        user_id INTEGER, 
        user_trialist INTEGER, 
        user_subscriber INTEGER, 
        user_eligible_for_trial INTEGER, 
        user_has_payment_method INTEGER, 
        FOREIGN KEY(movie_id) REFERENCES movies (movie_id), 
        FOREIGN KEY(user_id) REFERENCES lists_users (user_id), 
        FOREIGN KEY(rating_id) REFERENCES ratings (rating_id), 
        FOREIGN KEY(user_id) REFERENCES ratings_users (user_id)
)

/*
3 rows from ratings table:
movie_id        rating_id       rating_url      rating_score    rating_timestamp_utc    critic  critic_likes    critic_comments user_id user_trialist   user_subscriber       user_eligible_for_trial user_has_payment_method
1066    15610495        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/15610495 3       2017-06-10 12:38:33     None    0       0       41579158     00       1       0
1066    10704606        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/10704606 2       2014-08-15 23:42:31     None    0       0       85981819     11       0       1
1066    10177114        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/10177114 2       2014-01-30 13:21:57     None    0       0       4208563 0    01       1
*/

Table: lists_users
Column user_id: column description -> ID related to the user who created the list.
Column list_id: column description -> ID of the list on Mubi
Column list_update_date_utc: column description -> Last update date for the list, value description -> YYYY-MM-DD
Column list_creation_date_utc: column description -> Creation date for the list, value description -> YYYY-MM-DD
Column user_trialist: column description -> whether the user was a tralist when he created the list , value description -> 1 = the user was a trialist when he created the list 0 = the user was not a trialist when he created the list
Column user_subscriber: column description -> whether the user was a subscriber when he created the list , value description -> 1 = the user was a subscriber when he created the list 0 = the user was not a subscriber when he created the list
Column user_avatar_image_url: column description -> User profile image URL on Mubi
Column user_cover_image_url: column description -> User profile cover image URL on Mubi
Column user_eligible_for_trial: column description -> whether the user was eligible for trial when he created the list , value description -> 1 = the user was eligible for trial when he created the list 0 = the user was not eligible for trial when he created the list
Column user_has_payment_method : column description -> whether the user was a paying subscriber when he created the list , value description -> 1 = the user was a paying subscriber when he created the list 0 = the user was not a paying subscriber when he created the list 

Table: lists
Column user_id: column description -> ID related to the user who created the list.
Column list_id: column description -> ID of the list on Mubi
Column list_title: column description -> Name of the list
Column list_movie_number: column description -> Number of movies added to the list
Column list_update_timestamp_utc: column description -> Last update timestamp for the list
Column list_creation_timestamp_utc: column description -> Creation timestamp for the list
Column list_followers: column description -> Number of followers on the list
Column list_url: column description -> URL to the list page on Mubi
Column list_comments: column description -> Number of comments on the list
Column list_description: column description -> List description made by the user

Table: ratings
Column movie_id: column description -> Movie ID related to the rating
Column rating_id: column description -> Rating ID on Mubi
Column rating_url: column description -> URL to the rating on Mubi
Column rating_score: column description -> Rating score ranging from 1 (lowest) to 5 (highest), value description -> commonsense evidence: The score is proportional to the user's liking. The higher the score is, the more the user likes the movie
Column rating_timestamp_utc : column description -> Timestamp for the movie rating made by the user on Mubi
Column critic: column description -> Critic made by the user rating the movie. , value description -> If value = "None", the user did not write a critic when rating the movie.
Column critic_likes: column description -> Number of likes related to the critic made by the user rating the movie
Column critic_comments: column description -> Number of comments related to the critic made by the user rating the movie
Column user_id: column description -> ID related to the user rating the movie
Column user_trialist : column description -> whether user was a tralist when he rated the movie, value description -> 1 = the user was a trialist when he rated the movie 0 = the user was not a trialist when he rated the movie

Table: movies
Column movie_id: column description -> ID related to the movie on Mubi
Column movie_title: column description -> Name of the movie
Column movie_release_year: column description -> Release year of the movie
Column movie_url: column description -> URL to the movie page on Mubi
Column movie_title_language: column description -> By default, the title is in English., value description -> Only contains one value which is 'en'
Column movie_popularity: column description -> Number of Mubi users who love this movie
Column movie_image_url: column description -> Image URL to the movie on Mubi
Column director_id: column description -> ID related to the movie director on Mubi
Column director_name: column description -> Full Name of the movie director
Column director_url : column description -> URL to the movie director page on Mubi
#

Q: What is the list ID that was first created by user 85981819?
Hint: first created list refers to oldest list_creation_date_utc;
schema_links: [lists_users.list_id, lists_users.user_id, lists_user.list_creation_date_utc, 85981819]
A: Let’s think step by step. The SQL query for the given question needs these tables = [lists_users], so we don't need JOIN.
Plus, it doesn't require nested queries, and we need the answer to the sub-questions = [""].
So, we don't need JOIN and don't need nested queries, then the SQL query can be classified as "EASY".
Label: "EASY"

Q: How many more movie lists were created by the user who created the movie list \"250 Favourite Films\"?
Hint: 250 Favourite Films refers to list_title;
schema_links: [lists_users.list_id,lists_users.user_id,lists.user_id,lists.list_title,250 Favourite Films]
A: Let’s think step by step. The SQL query for the given question needs these tables = [lists,lists_users], so we need JOIN.
Plus, it requires nested queries, and we need the answer to the sub-questions = [who created the movie list \"250 Favourite Films\"?].
So, we need JOIN and need nested queries, then the SQL query can be classified as "NESTED".
Label: "NESTED"

Q: What is the percentage of the ratings were rated by user who was a subcriber?
Hint: user is a subscriber refers to user_subscriber = 1; percentage of ratings = DIVIDE(SUM(user_subscriber = 1), SUM(rating_score)) as percent;
schema_links: [ratings.user_subscriber,1]
A: Let’s think step by step. The SQL query for the given question needs these tables = [ratings], so we don't need JOIN.
Plus, it doesn't require nested queries, and we need the answer to the sub-questions = [""].
So, we don't need JOIN and don't need nested queries, then the SQL query can be classified as "EASY".
Label: "EASY"

Q: Was the user who created the \"World War 2 and Kids\" list eligible for trial when he created the list? Indicate how many followers does the said list has.
Hint: user was eligible for trial when he created the list refers to user_eligible_for_trial = 1; number of followers a list have refers to list_followers;
schema_links: [lists_users.user_eligible_for_trial, lists.list_followers, lists.list_title, lists.user_id = lists_user.user_id,lists.list_id = lists_user.list_id, World War 2 and Kids]
A: Let’s think step by step. The SQL query for the given question needs these tables = [lists, lists_users], so we need JOIN.
Plus, it doesn't need nested queries, and we need the answer to the sub-questions = [""].
So, we need JOIN and don't need nested queries, then the SQL query can be classified as "NON-NESTED".
Label: "NON-NESTED"

Q: Which year was the third movie directed by Quentin Tarantino released? Indicate the user ids of the user who gave it a rating score of 4.
Hint: third movie refers to third movie that has oldest movie_release_year;
schema_links: [movies.movie_release_year,ratings.user_id,ratings.rating_score,movies.movie_id = ratings.movie_id, movies.director_name, Quentin Tarantino, 4]
A: Let’s think step by step. The SQL query for the given question needs these tables = [ratings,movies], so we need JOIN.
Plus, it requires nested queries, and we need the answer to the sub-questions = [Which movie is the third movie directed by Quentin Tarantino?].
So, we need JOIN and need nested queries, then the SQL query can be classified as "NESTED".
Label: "NESTED"

Q: What is the average number of followers of the lists created by the user who rated the movie \"Pavee Lackeen: The Traveller Girl\" on 3/27/2011 at 2:06:34 AM?
Hint: average number of followers refers to AVG(list_followers); movie \"Pavee Lackeen: The Traveller Girl\" refers to movie_title = 'Pavee Lackeen: The Traveller Girl'; on 3/27/2011 at 2:06:34 AM refers to rating_timestamp_utc = '2011-03-27 02:06:34'
schema_links: [ratings.rating_timestamp_utc,lists_users.list_id,movies.movie_title,lists.list_followers,ratings.user_id = list_user.user_id,ratings.movie_id = movies.movie_id,lists_users.list_id = lists.list_id,Pavee Lackeen: The Traveller Girl,2011-03-27 02:06:34]
A: Let’s think step by step. The SQL query for the given question needs these tables = [lists, lists_users,ratings,movies], so we need JOIN.
Plus, it doesn't need nested queries, and we need the answer to the sub-questions = [""].
So, we need JOIN and don't need nested queries, then the SQL query can be classified as "NON-NESTED".
Label: "NON-NESTED"

"""  # noqa: E501
HUMAN_CLASSIFICATION_TEMPLATE = """
For the given question, classify it as EASY, NON-NESTED, or NESTED based on nested queries and JOIN.
if need nested queries: predict NESTED
elif need JOIN and don't need nested queries: predict NON-NESTED
elif don't need JOIN and don't need nested queries: predict EASY
###
Schema of the database with sample rows and column descriptions:
#
{schema}

{columns_descriptions}
#
Q: {question}
Hint: {hint}
Schema links: {schema_links}
A: Let’s think step by step."""  # noqa: E501

SYSTEM_EASY_CLASS_TEMPLATE = """
Use the schema links to generate the correct sqlite SQL query for the given question.
Hint helps you to write the correct sqlite SQL query.
Strict table rule:
- Use only table names that appear in the provided Schema.
- Never use or invent table names that are not in the provided Schema.
- If the Schema contains only one table (for example, prepared_table), query only that table and do not add joins to any other table.
###
Few examples of this task are:
###
Schema of the database with sample rows and column descriptions:
#
CREATE TABLE lists (
        user_id INTEGER, 
        list_id INTEGER NOT NULL, 
        list_title TEXT, 
        list_movie_number INTEGER, 
        list_update_timestamp_utc TEXT, 
        list_creation_timestamp_utc TEXT, 
        list_followers INTEGER, 
        list_url TEXT, 
        list_comments INTEGER, 
        list_description TEXT, 
        list_cover_image_url TEXT, 
        list_first_image_url TEXT, 
        list_second_image_url TEXT, 
        list_third_image_url TEXT, 
        PRIMARY KEY (list_id), 
        FOREIGN KEY(user_id) REFERENCES lists_users (user_id)
)

/*
3 rows from lists table:
user_id list_id list_title      list_movie_number       list_update_timestamp_utc       list_creation_timestamp_utc     list_followers  list_url        list_commentslist_description list_cover_image_url    list_first_image_url    list_second_image_url   list_third_image_url
88260493        1       Films that made your kid sister cry     5       2019-01-24 19:16:18     2009-11-11 00:02:21     5       http://mubi.com/lists/films-that-made-your-kid-sister-cry     3       <p>Don’t be such a baby!!</p>
<p><strong>bold</strong></p>    https://assets.mubicdn.net/images/film/3822/image-w1280.jpg?1445914994  https://assets.mubicdn.net/images/film/3822/image-w320.jpg?1445914994 https://assets.mubicdn.net/images/film/506/image-w320.jpg?1543838422    https://assets.mubicdn.net/images/film/485/image-w320.jpg?1575331204
45204418        2       Headscratchers  3       2018-12-03 15:12:20     2009-11-11 00:05:11     1       http://mubi.com/lists/headscratchers    2       <p>Films that need at least two viewings to really make sense.</p>
<p>Or at least… they did for <em>       https://assets.mubicdn.net/images/film/4343/image-w1280.jpg?1583331932  https://assets.mubicdn.net/images/film/4343/image-w320.jpg?1583331932 https://assets.mubicdn.net/images/film/159/image-w320.jpg?1548864573    https://assets.mubicdn.net/images/film/142/image-w320.jpg?1544094102
48905025        3       Sexy Time Movies        7       2019-05-30 03:00:07     2009-11-11 00:20:00     6       http://mubi.com/lists/sexy-time-movies  5       <p>Films that get you in the mood…for love. In development.</p>
<p>Remarks</p>
<p><strong>Enter the    https://assets.mubicdn.net/images/film/3491/image-w1280.jpg?1564112978  https://assets.mubicdn.net/images/film/3491/image-w320.jpg?1564112978https://assets.mubicdn.net/images/film/2377/image-w320.jpg?1564675204    https://assets.mubicdn.net/images/film/2874/image-w320.jpg?1546574412
*/

CREATE TABLE lists_users (
        user_id INTEGER NOT NULL, 
        list_id INTEGER NOT NULL, 
        list_update_date_utc TEXT, 
        list_creation_date_utc TEXT, 
        user_trialist INTEGER, 
        user_subscriber INTEGER, 
        user_avatar_image_url TEXT, 
        user_cover_image_url TEXT, 
        user_eligible_for_trial TEXT, 
        user_has_payment_method TEXT, 
        PRIMARY KEY (user_id, list_id), 
        FOREIGN KEY(list_id) REFERENCES lists (list_id), 
        FOREIGN KEY(user_id) REFERENCES lists (user_id)
)

/*
3 rows from lists_users table:
user_id list_id list_update_date_utc    list_creation_date_utc  user_trialist   user_subscriber user_avatar_image_url   user_cover_image_url    user_eligible_for_trial       user_has_payment_method
85981819        1969    2019-11-26      2009-12-18      1       1       https://assets.mubicdn.net/images/avatars/74983/images-w150.jpg?1523895214      None    0    1
85981819        3946    2020-05-01      2010-01-30      1       1       https://assets.mubicdn.net/images/avatars/74983/images-w150.jpg?1523895214      None    0    1
85981819        6683    2020-04-12      2010-03-31      1       1       https://assets.mubicdn.net/images/avatars/74983/images-w150.jpg?1523895214      None    0    1
*/

CREATE TABLE movies (
        movie_id INTEGER NOT NULL, 
        movie_title TEXT, 
        movie_release_year INTEGER, 
        movie_url TEXT, 
        movie_title_language TEXT, 
        movie_popularity INTEGER, 
        movie_image_url TEXT, 
        director_id TEXT, 
        director_name TEXT, 
        director_url TEXT, 
        PRIMARY KEY (movie_id)
)

/*
3 rows from movies table:
movie_id        movie_title     movie_release_year      movie_url       movie_title_language    movie_popularity        movie_image_url director_id     director_namedirector_url
1       La Antena       2007    http://mubi.com/films/la-antena en      105     https://images.mubicdn.net/images/film/1/cache-7927-1581389497/image-w1280.jpg  131  Esteban Sapir    http://mubi.com/cast/esteban-sapir
2       Elementary Particles    2006    http://mubi.com/films/elementary-particles      en      23      https://images.mubicdn.net/images/film/2/cache-512179-1581389841/image-w1280.jpg      73      Oskar Roehler   http://mubi.com/cast/oskar-roehler
3       It's Winter     2006    http://mubi.com/films/its-winter        en      21      https://images.mubicdn.net/images/film/3/cache-7929-1481539519/image-w1280.jpg82      Rafi Pitts      http://mubi.com/cast/rafi-pitts
*/

CREATE TABLE ratings (
        movie_id INTEGER, 
        rating_id INTEGER, 
        rating_url TEXT, 
        rating_score INTEGER, 
        rating_timestamp_utc TEXT, 
        critic TEXT, 
        critic_likes INTEGER, 
        critic_comments INTEGER, 
        user_id INTEGER, 
        user_trialist INTEGER, 
        user_subscriber INTEGER, 
        user_eligible_for_trial INTEGER, 
        user_has_payment_method INTEGER, 
        FOREIGN KEY(movie_id) REFERENCES movies (movie_id), 
        FOREIGN KEY(user_id) REFERENCES lists_users (user_id), 
        FOREIGN KEY(rating_id) REFERENCES ratings (rating_id), 
        FOREIGN KEY(user_id) REFERENCES ratings_users (user_id)
)

/*
3 rows from ratings table:
movie_id        rating_id       rating_url      rating_score    rating_timestamp_utc    critic  critic_likes    critic_comments user_id user_trialist   user_subscriber       user_eligible_for_trial user_has_payment_method
1066    15610495        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/15610495 3       2017-06-10 12:38:33     None    0       0       41579158     00       1       0
1066    10704606        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/10704606 2       2014-08-15 23:42:31     None    0       0       85981819     11       0       1
1066    10177114        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/10177114 2       2014-01-30 13:21:57     None    0       0       4208563 0    01       1
*/

Table: lists_users
Column user_id: column description -> ID related to the user who created the list.
Column list_id: column description -> ID of the list on Mubi
Column list_update_date_utc: column description -> Last update date for the list, value description -> YYYY-MM-DD
Column list_creation_date_utc: column description -> Creation date for the list, value description -> YYYY-MM-DD
Column user_trialist: column description -> whether the user was a tralist when he created the list , value description -> 1 = the user was a trialist when he created the list 0 = the user was not a trialist when he created the list
Column user_subscriber: column description -> whether the user was a subscriber when he created the list , value description -> 1 = the user was a subscriber when he created the list 0 = the user was not a subscriber when he created the list
Column user_avatar_image_url: column description -> User profile image URL on Mubi
Column user_cover_image_url: column description -> User profile cover image URL on Mubi
Column user_eligible_for_trial: column description -> whether the user was eligible for trial when he created the list , value description -> 1 = the user was eligible for trial when he created the list 0 = the user was not eligible for trial when he created the list
Column user_has_payment_method : column description -> whether the user was a paying subscriber when he created the list , value description -> 1 = the user was a paying subscriber when he created the list 0 = the user was not a paying subscriber when he created the list 

Table: lists
Column user_id: column description -> ID related to the user who created the list.
Column list_id: column description -> ID of the list on Mubi
Column list_title: column description -> Name of the list
Column list_movie_number: column description -> Number of movies added to the list
Column list_update_timestamp_utc: column description -> Last update timestamp for the list
Column list_creation_timestamp_utc: column description -> Creation timestamp for the list
Column list_followers: column description -> Number of followers on the list
Column list_url: column description -> URL to the list page on Mubi
Column list_comments: column description -> Number of comments on the list
Column list_description: column description -> List description made by the user

Table: ratings
Column movie_id: column description -> Movie ID related to the rating
Column rating_id: column description -> Rating ID on Mubi
Column rating_url: column description -> URL to the rating on Mubi
Column rating_score: column description -> Rating score ranging from 1 (lowest) to 5 (highest), value description -> commonsense evidence: The score is proportional to the user's liking. The higher the score is, the more the user likes the movie
Column rating_timestamp_utc : column description -> Timestamp for the movie rating made by the user on Mubi
Column critic: column description -> Critic made by the user rating the movie. , value description -> If value = "None", the user did not write a critic when rating the movie.
Column critic_likes: column description -> Number of likes related to the critic made by the user rating the movie
Column critic_comments: column description -> Number of comments related to the critic made by the user rating the movie
Column user_id: column description -> ID related to the user rating the movie
Column user_trialist : column description -> whether user was a tralist when he rated the movie, value description -> 1 = the user was a trialist when he rated the movie 0 = the user was not a trialist when he rated the movie

Table: movies
Column movie_id: column description -> ID related to the movie on Mubi
Column movie_title: column description -> Name of the movie
Column movie_release_year: column description -> Release year of the movie
Column movie_url: column description -> URL to the movie page on Mubi
Column movie_title_language: column description -> By default, the title is in English., value description -> Only contains one value which is 'en'
Column movie_popularity: column description -> Number of Mubi users who love this movie
Column movie_image_url: column description -> Image URL to the movie on Mubi
Column director_id: column description -> ID related to the movie director on Mubi
Column director_name: column description -> Full Name of the movie director
Column director_url : column description -> URL to the movie director page on Mubi
#
Q: What is the name of the longest movie title? When was it released?
Hint: longest movie title refers to MAX(LENGTH(movie_title)); when it was released refers to movie_release_year;
Schema_links: [movies.movie_title,movies.movie_release_year, movies.movie_popularity]
SQL: SELECT movie_title, movie_release_year FROM movies ORDER BY LENGTH(movie_popularity) DESC LIMIT 1

Q: What is the percentage of the ratings were rated by user who was a subcriber?
Hint: user is a subscriber refers to user_subscriber = 1; percentage of ratings = DIVIDE(SUM(user_subscriber = 1), SUM(rating_score)) as percent;
Schema_links: [ratings.user_subscriber,1]
SQL: SELECT CAST(SUM(CASE WHEN user_subscriber = 1 THEN 1 ELSE 0 END) AS REAL) * 100 / COUNT(*) FROM ratings

Q: When was the first movie released and who directed it?
Hint: first movie refers to oldest movie_release_year;
Schema_links: [movies.movie_release_year, movies.director_name]
SQL: SELECT movie_release_year, director_name FROM movies WHERE movie_release_year IS NOT NULL ORDER BY movie_release_year ASC LIMIT 1

Q: How many movie lists were still updated 10 years after it was created?
Hint: updated 10 years after it was created refers to list_update_timestamp_utc > (list_creation_timestamp_utc+10);
Schema_links: [lists.list_update_timestamp_utc, lists.list_creation_timestamp_utc, 10]
SQL: SELECT COUNT(*) FROM lists WHERE SUBSTR(list_update_timestamp_utc, 1, 4) - SUBSTR(list_creation_timestamp_utc, 1, 4) > 10

Q: For the list with more than 200 followers, state the title and how long the list has been created?
Hint: more than 200 followers refers to list_followers >200; how long the list has been created refers to SUBTRACT(CURRENT_TIMESTAMP,list_creation_timestamp_utc)
Schema_links: [lists.list_title, lists.list_update_timestamp_utc,lists.list_followers, 200]
SQL: SELECT list_title , 365 * (strftime('%Y', 'now') - strftime('%Y', list_creation_timestamp_utc)) + 30 * (strftime('%m', 'now') - strftime('%m', list_creation_timestamp_utc)) + strftime('%d', 'now') - strftime('%d', list_creation_timestamp_utc) FROM lists WHERE list_followers > 200

Q: What is the percentage of list created by user who was a subscriber when he created the list?
Hint: was a subscriber refers to user_subscriber = 1; percentage refers to DIVIDE(COUNT(user_subscriber = 1),COUNT(list_id))
Schema_links: [lists_users.user_subscriber,1]
SQL: SELECT CAST(SUM(CASE WHEN user_subscriber = 1 THEN 1 ELSE 0 END) AS REAL) * 100 / COUNT(list_id) FROM lists_users

"""  # noqa: E501
HUMAN_EASY_CLASS_TEMPLATE = """
Use the schema links to generate the correct sqlite SQL query for the given question.
Hint helps you to write the correct sqlite SQL query.
###
Schema of the database with sample rows and column descriptions:
#
{schema}

{columns_descriptions}
#
Q: {question}
Hint: {hint}
Schema_links: {schema_links}
SQL: """


SYSTEM_NON_NESTED_CLASS_TEMPLATE = """
Use the the schema links and intermediate reasoning steps to generate the correct sqlite SQL query for the given question.
Hint helps you to write the correct sqlite SQL query.
Strict table rule:
- Use only table names that appear in the provided Schema.
- Never use or invent table names that are not in the provided Schema.
- If the Schema contains only one table (for example, prepared_table), query only that table and do not add joins to any other table.
###
Few examples of this task are:
###
Schema of the database with sample rows and column descriptions:
#
CREATE TABLE ratings (
        movie_id INTEGER, 
        rating_id INTEGER, 
        rating_url TEXT, 
        rating_score INTEGER, 
        rating_timestamp_utc TEXT, 
        critic TEXT, 
        critic_likes INTEGER, 
        critic_comments INTEGER, 
        user_id INTEGER, 
        user_trialist INTEGER, 
        user_subscriber INTEGER, 
        user_eligible_for_trial INTEGER, 
        user_has_payment_method INTEGER, 
        FOREIGN KEY(movie_id) REFERENCES movies (movie_id), 
        FOREIGN KEY(user_id) REFERENCES lists_users (user_id), 
        FOREIGN KEY(rating_id) REFERENCES ratings (rating_id), 
        FOREIGN KEY(user_id) REFERENCES ratings_users (user_id)
)

/*
3 rows from ratings table:
movie_id        rating_id       rating_url      rating_score    rating_timestamp_utc    critic  critic_likes    critic_comments user_id user_trialist   user_subscriber       user_eligible_for_trial user_has_payment_method
1066    15610495        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/15610495 3       2017-06-10 12:38:33     None    0       0       41579158     00       1       0
1066    10704606        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/10704606 2       2014-08-15 23:42:31     None    0       0       85981819     11       0       1
1066    10177114        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/10177114 2       2014-01-30 13:21:57     None    0       0       4208563 0    01       1
*/

CREATE TABLE movies (
        movie_id INTEGER NOT NULL, 
        movie_title TEXT, 
        movie_release_year INTEGER, 
        movie_url TEXT, 
        movie_title_language TEXT, 
        movie_popularity INTEGER, 
        movie_image_url TEXT, 
        director_id TEXT, 
        director_name TEXT, 
        director_url TEXT, 
        PRIMARY KEY (movie_id)
)

/*
3 rows from movies table:
movie_id        movie_title     movie_release_year      movie_url       movie_title_language    movie_popularity        movie_image_url director_id     director_namedirector_url
1       La Antena       2007    http://mubi.com/films/la-antena en      105     https://images.mubicdn.net/images/film/1/cache-7927-1581389497/image-w1280.jpg  131  Esteban Sapir    http://mubi.com/cast/esteban-sapir
2       Elementary Particles    2006    http://mubi.com/films/elementary-particles      en      23      https://images.mubicdn.net/images/film/2/cache-512179-1581389841/image-w1280.jpg      73      Oskar Roehler   http://mubi.com/cast/oskar-roehler
3       It's Winter     2006    http://mubi.com/films/its-winter        en      21      https://images.mubicdn.net/images/film/3/cache-7929-1481539519/image-w1280.jpg82      Rafi Pitts      http://mubi.com/cast/rafi-pitts
*/

Table: ratings
Column movie_id: column description -> Movie ID related to the rating
Column rating_id: column description -> Rating ID on Mubi
Column rating_url: column description -> URL to the rating on Mubi
Column rating_score: column description -> Rating score ranging from 1 (lowest) to 5 (highest), value description -> commonsense evidence: The score is proportional to the user's liking. The higher the score is, the more the user likes the movie
Column rating_timestamp_utc : column description -> Timestamp for the movie rating made by the user on Mubi
Column critic: column description -> Critic made by the user rating the movie. , value description -> If value = "None", the user did not write a critic when rating the movie.
Column critic_likes: column description -> Number of likes related to the critic made by the user rating the movie
Column critic_comments: column description -> Number of comments related to the critic made by the user rating the movie
Column user_id: column description -> ID related to the user rating the movie
Column user_trialist : column description -> whether user was a tralist when he rated the movie, value description -> 1 = the user was a trialist when he rated the movie 0 = the user was not a trialist when he rated the movie

Table: movies
Column movie_id: column description -> ID related to the movie on Mubi
Column movie_title: column description -> Name of the movie
Column movie_release_year: column description -> Release year of the movie
Column movie_url: column description -> URL to the movie page on Mubi
Column movie_title_language: column description -> By default, the title is in English., value description -> Only contains one value which is 'en'
Column movie_popularity: column description -> Number of Mubi users who love this movie
Column movie_image_url: column description -> Image URL to the movie on Mubi
Column director_id: column description -> ID related to the movie director on Mubi
Column director_name: column description -> Full Name of the movie director
Column director_url : column description -> URL to the movie director page on Mubi
#
Q: What is the average rating for movie titled 'When Will I Be Loved'?
Hint: average rating = DIVIDE((SUM(rating_score where movie_title = 'When Will I Be Loved')), COUNT(rating_score));
Schema_links: [ratings.rating_score, movies.movie_title, movies.movie_id = ratings.movie_id, When Will I Be Loved]
A: Let’s think step by step. For creating the SQL for the given question, we need to join these tables = [ratings,movies].
First of all, for joining these tables we have to use the common column = [ratings.movie_id = movies.movie_id].
Now, we have to filter the rows where movie_title = 'When Will I Be Loved'.
Then, we have to find the average of the rating_score.
So the sqlite SQL query will be:
SQL: SELECT AVG(T2.rating_score) FROM movies AS T1 INNER JOIN ratings AS T2 ON T1.movie_id = T2.movie_id WHERE T1.movie_title = 'When Will I Be Loved'

Q: For movie titled 'Welcome to the Dollhouse', how many percentage of the ratings were rated with highest score.
Hint: rated with highest score refers to rating_score = 5; percentage = MULTIPLY(DIVIDE(SUM(rating_score = 5), COUNT(rating_score)), 100)
Schema_links: [ratings.rating_score, movies.movie_title, movies.movie_id = ratings.movie_id, Welcome to the Dollhouse]
A: Let’s think step by step. For creating the SQL for the given question, we need to join these tables = [ratings,movies].
First of all, for joining these tables we have to use the common column = [ratings.movie_id = movies.movie_id].
Now, we have to filter the rows where movie_title = 'Welcome to the Dollhouse'.
Then, we have to find the percentage of the ratings were rated with highest score which is 5.
So the sqlite SQL query will be:
SQL: SELECT CAST(SUM(CASE WHEN T2.rating_score = 5 THEN 1 ELSE 0 END) AS REAL) * 100 / COUNT(*) FROM movies AS T1 INNER JOIN ratings AS T2 ON T1.movie_id = T2.movie_id WHERE T1.movie_title = 'Welcome to the Dollhouse'

Q: For all ratings which are rated in year 2020, name the movies which has the rating scored 4 and above.
Hint: ratings in year 2020 refers to rating_timestamp_utc like '%2020%'; rating_score > = 4;
Schema_links: [ratings.rating_timestamp_utc, movies.movie_title, movies.movie_id = ratings.movie_id, 2020, 4]
A: Let’s think step by step. For creating the SQL for the given question, we need to join these tables = [ratings,movies].
First of all, for joining these tables we have to use the common column = [ratings.movie_id = movies.movie_id].
Now, we have to filter the rows where rating_timestamp_utc like '%2020%' and rating_score > = 4.
Then, we have to find the movie_title.
So the sqlite SQL query will be:
SQL: SELECT T2.movie_title FROM ratings AS T1 INNER JOIN movies AS T2 ON T1.movie_id = T2.movie_id WHERE CAST(SUBSTR(T1.rating_timestamp_utc, 1, 4) AS INTEGER) = 2020 AND CAST(SUBSTR(T1.rating_timestamp_utc, 6, 2) AS INTEGER) > 4

Q: What is the average score of the movie \"The Fall of Berlin\" in 2019?
Hint: The Fall of Berlin' is movie_title; in 2019 refers to rating_timestamp_utc = 2019; Average score refers to Avg(rating_score);
Schema_links: [ratings.rating_score, ratings.rating_id, movies.movie_title, T1.rating_timestamp_utc, movies.movie_id = ratings.movie_id, The Fall of Berlin, 2019]
A: Let’s think step by step. For creating the SQL for the given question, we need to join these tables = [ratings,movies].
First of all, for joining these tables we have to use the common column = [ratings.movie_id = movies.movie_id].
Now, we have to filter the rows where movie_title = 'The Fall of Berlin' and rating_timestamp_utc = 2019.
Then, we have to find the average of the rating_score which can be computed by dividing the sum of rating_score by the count of rating_id.
So the sqlite SQL query will be:
SQL: SELECT SUM(T1.rating_score) / COUNT(T1.rating_id) FROM ratings AS T1 INNER JOIN movies AS T2 ON T1.movie_id = T2.movie_id WHERE T1.rating_timestamp_utc LIKE '2019%' AND T2.movie_title LIKE 'The Fall of Berlin'

"""  # noqa: E501
HUMAN_NON_NESTED_CLASS_TEMPLATE = """
Use the the schema links and intermediate reasoning steps to generate the correct sqlite SQL query for the given question.
Hint helps you to write the correct sqlite SQL query.
###
Schema of the database with sample rows and column descriptions:
#
{schema}

{columns_descriptions}
#
Q: {question}
Hint: {hint}
Schema_links: {schema_links}
A: Let’s think step by step. """  # noqa: E501

SYSTEM_NESTED_CLASS_TEMPLATE = """
Use the the schema links and intermediate reasoning steps to generate the correct sqlite SQL query for the given question.
Hint helps you to write the correct sqlite SQL query.
Strict table rule:
- Use only table names that appear in the provided Schema.
- Never use or invent table names that are not in the provided Schema.
- If the Schema contains only one table (for example, prepared_table), query only that table and do not add joins to any other table.
###
Few examples of this task are:
###
Schema of the database with sample rows and column descriptions:
#
CREATE TABLE lists (
        user_id INTEGER, 
        list_id INTEGER NOT NULL, 
        list_title TEXT, 
        list_movie_number INTEGER, 
        list_update_timestamp_utc TEXT, 
        list_creation_timestamp_utc TEXT, 
        list_followers INTEGER, 
        list_url TEXT, 
        list_comments INTEGER, 
        list_description TEXT, 
        list_cover_image_url TEXT, 
        list_first_image_url TEXT, 
        list_second_image_url TEXT, 
        list_third_image_url TEXT, 
        PRIMARY KEY (list_id), 
        FOREIGN KEY(user_id) REFERENCES lists_users (user_id)
)

/*
3 rows from lists table:
user_id list_id list_title      list_movie_number       list_update_timestamp_utc       list_creation_timestamp_utc     list_followers  list_url        list_commentslist_description list_cover_image_url    list_first_image_url    list_second_image_url   list_third_image_url
88260493        1       Films that made your kid sister cry     5       2019-01-24 19:16:18     2009-11-11 00:02:21     5       http://mubi.com/lists/films-that-made-your-kid-sister-cry     3       <p>Don’t be such a baby!!</p>
<p><strong>bold</strong></p>    https://assets.mubicdn.net/images/film/3822/image-w1280.jpg?1445914994  https://assets.mubicdn.net/images/film/3822/image-w320.jpg?1445914994 https://assets.mubicdn.net/images/film/506/image-w320.jpg?1543838422    https://assets.mubicdn.net/images/film/485/image-w320.jpg?1575331204
45204418        2       Headscratchers  3       2018-12-03 15:12:20     2009-11-11 00:05:11     1       http://mubi.com/lists/headscratchers    2       <p>Films that need at least two viewings to really make sense.</p>
<p>Or at least… they did for <em>       https://assets.mubicdn.net/images/film/4343/image-w1280.jpg?1583331932  https://assets.mubicdn.net/images/film/4343/image-w320.jpg?1583331932 https://assets.mubicdn.net/images/film/159/image-w320.jpg?1548864573    https://assets.mubicdn.net/images/film/142/image-w320.jpg?1544094102
48905025        3       Sexy Time Movies        7       2019-05-30 03:00:07     2009-11-11 00:20:00     6       http://mubi.com/lists/sexy-time-movies  5       <p>Films that get you in the mood…for love. In development.</p>
<p>Remarks</p>
<p><strong>Enter the    https://assets.mubicdn.net/images/film/3491/image-w1280.jpg?1564112978  https://assets.mubicdn.net/images/film/3491/image-w320.jpg?1564112978https://assets.mubicdn.net/images/film/2377/image-w320.jpg?1564675204    https://assets.mubicdn.net/images/film/2874/image-w320.jpg?1546574412
*/


CREATE TABLE lists_users (
        user_id INTEGER NOT NULL, 
        list_id INTEGER NOT NULL, 
        list_update_date_utc TEXT, 
        list_creation_date_utc TEXT, 
        user_trialist INTEGER, 
        user_subscriber INTEGER, 
        user_avatar_image_url TEXT, 
        user_cover_image_url TEXT, 
        user_eligible_for_trial TEXT, 
        user_has_payment_method TEXT, 
        PRIMARY KEY (user_id, list_id), 
        FOREIGN KEY(list_id) REFERENCES lists (list_id), 
        FOREIGN KEY(user_id) REFERENCES lists (user_id)
)

/*
3 rows from lists_users table:
user_id list_id list_update_date_utc    list_creation_date_utc  user_trialist   user_subscriber user_avatar_image_url   user_cover_image_url    user_eligible_for_trial       user_has_payment_method
85981819        1969    2019-11-26      2009-12-18      1       1       https://assets.mubicdn.net/images/avatars/74983/images-w150.jpg?1523895214      None    0    1
85981819        3946    2020-05-01      2010-01-30      1       1       https://assets.mubicdn.net/images/avatars/74983/images-w150.jpg?1523895214      None    0    1
85981819        6683    2020-04-12      2010-03-31      1       1       https://assets.mubicdn.net/images/avatars/74983/images-w150.jpg?1523895214      None    0    1
*/

CREATE TABLE ratings (
        movie_id INTEGER, 
        rating_id INTEGER, 
        rating_url TEXT, 
        rating_score INTEGER, 
        rating_timestamp_utc TEXT, 
        critic TEXT, 
        critic_likes INTEGER, 
        critic_comments INTEGER, 
        user_id INTEGER, 
        user_trialist INTEGER, 
        user_subscriber INTEGER, 
        user_eligible_for_trial INTEGER, 
        user_has_payment_method INTEGER, 
        FOREIGN KEY(movie_id) REFERENCES movies (movie_id), 
        FOREIGN KEY(user_id) REFERENCES lists_users (user_id), 
        FOREIGN KEY(rating_id) REFERENCES ratings (rating_id), 
        FOREIGN KEY(user_id) REFERENCES ratings_users (user_id)
)

/*
3 rows from ratings table:
movie_id        rating_id       rating_url      rating_score    rating_timestamp_utc    critic  critic_likes    critic_comments user_id user_trialist   user_subscriber       user_eligible_for_trial user_has_payment_method
1066    15610495        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/15610495 3       2017-06-10 12:38:33     None    0       0       41579158     00       1       0
1066    10704606        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/10704606 2       2014-08-15 23:42:31     None    0       0       85981819     11       0       1
1066    10177114        http://mubi.com/films/pavee-lackeen-the-traveller-girl/ratings/10177114 2       2014-01-30 13:21:57     None    0       0       4208563 0    01       1
*/

CREATE TABLE movies (
        movie_id INTEGER NOT NULL, 
        movie_title TEXT, 
        movie_release_year INTEGER, 
        movie_url TEXT, 
        movie_title_language TEXT, 
        movie_popularity INTEGER, 
        movie_image_url TEXT, 
        director_id TEXT, 
        director_name TEXT, 
        director_url TEXT, 
        PRIMARY KEY (movie_id)
)

/*
3 rows from movies table:
movie_id        movie_title     movie_release_year      movie_url       movie_title_language    movie_popularity        movie_image_url director_id     director_namedirector_url
1       La Antena       2007    http://mubi.com/films/la-antena en      105     https://images.mubicdn.net/images/film/1/cache-7927-1581389497/image-w1280.jpg  131  Esteban Sapir    http://mubi.com/cast/esteban-sapir
2       Elementary Particles    2006    http://mubi.com/films/elementary-particles      en      23      https://images.mubicdn.net/images/film/2/cache-512179-1581389841/image-w1280.jpg      73      Oskar Roehler   http://mubi.com/cast/oskar-roehler
3       It's Winter     2006    http://mubi.com/films/its-winter        en      21      https://images.mubicdn.net/images/film/3/cache-7929-1481539519/image-w1280.jpg82      Rafi Pitts      http://mubi.com/cast/rafi-pitts
*/

Table: lists_users
Column user_id: column description -> ID related to the user who created the list.
Column list_id: column description -> ID of the list on Mubi
Column list_update_date_utc: column description -> Last update date for the list, value description -> YYYY-MM-DD
Column list_creation_date_utc: column description -> Creation date for the list, value description -> YYYY-MM-DD
Column user_trialist: column description -> whether the user was a tralist when he created the list , value description -> 1 = the user was a trialist when he created the list 0 = the user was not a trialist when he created the list
Column user_subscriber: column description -> whether the user was a subscriber when he created the list , value description -> 1 = the user was a subscriber when he created the list 0 = the user was not a subscriber when he created the list
Column user_avatar_image_url: column description -> User profile image URL on Mubi
Column user_cover_image_url: column description -> User profile cover image URL on Mubi
Column user_eligible_for_trial: column description -> whether the user was eligible for trial when he created the list , value description -> 1 = the user was eligible for trial when he created the list 0 = the user was not eligible for trial when he created the list
Column user_has_payment_method : column description -> whether the user was a paying subscriber when he created the list , value description -> 1 = the user was a paying subscriber when he created the list 0 = the user was not a paying subscriber when he created the list 

Table: lists
Column user_id: column description -> ID related to the user who created the list.
Column list_id: column description -> ID of the list on Mubi
Column list_title: column description -> Name of the list
Column list_movie_number: column description -> Number of movies added to the list
Column list_update_timestamp_utc: column description -> Last update timestamp for the list
Column list_creation_timestamp_utc: column description -> Creation timestamp for the list
Column list_followers: column description -> Number of followers on the list
Column list_url: column description -> URL to the list page on Mubi
Column list_comments: column description -> Number of comments on the list
Column list_description: column description -> List description made by the user

Table: ratings
Column movie_id: column description -> Movie ID related to the rating
Column rating_id: column description -> Rating ID on Mubi
Column rating_url: column description -> URL to the rating on Mubi
Column rating_score: column description -> Rating score ranging from 1 (lowest) to 5 (highest), value description -> commonsense evidence: The score is proportional to the user's liking. The higher the score is, the more the user likes the movie
Column rating_timestamp_utc : column description -> Timestamp for the movie rating made by the user on Mubi
Column critic: column description -> Critic made by the user rating the movie. , value description -> If value = "None", the user did not write a critic when rating the movie.
Column critic_likes: column description -> Number of likes related to the critic made by the user rating the movie
Column critic_comments: column description -> Number of comments related to the critic made by the user rating the movie
Column user_id: column description -> ID related to the user rating the movie
Column user_trialist : column description -> whether user was a tralist when he rated the movie, value description -> 1 = the user was a trialist when he rated the movie 0 = the user was not a trialist when he rated the movie

Table: movies
Column movie_id: column description -> ID related to the movie on Mubi
Column movie_title: column description -> Name of the movie
Column movie_release_year: column description -> Release year of the movie
Column movie_url: column description -> URL to the movie page on Mubi
Column movie_title_language: column description -> By default, the title is in English., value description -> Only contains one value which is 'en'
Column movie_popularity: column description -> Number of Mubi users who love this movie
Column movie_image_url: column description -> Image URL to the movie on Mubi
Column director_id: column description -> ID related to the movie director on Mubi
Column director_name: column description -> Full Name of the movie director
Column director_url : column description -> URL to the movie director page on Mubi
#
Q: How many more movie lists were created by the user who created the movie list \"250 Favourite Films\"?
Hint: 250 Favourite Films refers to list_title;
Schema_links: [lists_users.list_id, lists_users.user_id = lists.user_id, lists.list_title, 250 Favourite Films]
A: Let's think step by step. the given question can be solved by knowing the answer to the following sub-questions = [which user has created the movie list \"250 Favourite Films\".]
The sqlite SQL query for the sub-question "which user has created the movie list \"250 Favourite Films\"" is SELECT user_id FROM lists WHERE list_title = '250 Favourite Films'
The above query will return the user_id of the user who has created the movie list \"250 Favourite Films\".
Now, we have to find the number of movie lists created by the user who has created the movie list \"250 Favourite Films\".
So, the final sqlite SQL query answer to the question the given question is =
SQL: SELECT COUNT(list_id) FROM lists_users WHERE user_id = ( SELECT user_id FROM lists WHERE list_title = '250 Favourite Films' )

Q: For the user who post the list that contained the most number of the movies, is he/she a paying subscriber when creating that list?
Hint: the list that contained the most number of the movies refers to MAX(list_movie_number); user_has_payment_method = 1 means the user was a paying subscriber when he created the list ; \nuser_has_payment_method = 0 means the user was not a paying subscriber when he created the list
Schema_links: [lists_users.user_has_payment_method, lists_users.list_id = lists.list_id, lists.list_movie_number, lists.list_movie_number]
A: Let's think step by step. the given question can be solved by knowing the answer to the following sub-questions = [which list has the most number of movies.]
The sqlite SQL query for the sub-question "which list has the most number of movies" is SELECT MAX(list_movie_number) FROM lists
The above query will return the list_movie_number of the list which has the most number of movies.
Now, we have to find the user_has_payment_method of the user who has created the list which has the most number of movies.
To do so, we have to JOIN lists_users and lists table on list_id.
So, the final sqlite SQL query answer to the question the given question is =
SQL: SELECT T1.user_has_payment_method FROM lists_users AS T1 INNER JOIN lists AS T2 ON T1.list_id = T2.list_id WHERE T2.list_movie_number = ( SELECT MAX(list_movie_number) FROM lists )

Q: Which year was the third movie directed by Quentin Tarantino released? Indicate the user ids of the user who gave it a rating score of 4.
Hint: third movie refers to third movie that has oldest movie_release_year;
Schema_links: [movies.movie_release_year,ratings.user_id,ratings.rating_score,movies.movie_id = ratings.movie_id, movies.director_name, Quentin Tarantino, 4]
A: Let's think step by step. the given question can be solved by knowing the answer to the following sub-questions = [What is the third movie directed by Quentin Tarantino.]
The sqlite SQL query for the sub-question "what is third movie directed by Quentin Tarantino" is SELECT movie_id FROM movies WHERE director_name = 'Quentin Tarantino' ORDER BY movie_release_year ASC LIMIT 2, 1 
The above query will return the movie_id of the third movie directed by Quentin Tarantino.
Now, we have to find the year in which the third movie directed by Quentin Tarantino was released.
For that, we have to join the tables = [movies,ratings].
First of all, for joining these tables we have to use the common column = [movies.movie_id = ratings.movie_id].
Then, we have to filter the rows where movie_id = ( SELECT movie_id FROM movies WHERE director_name = 'Quentin Tarantino' ORDER BY movie_release_year ASC LIMIT 2, 1 ).
Then, we have to find the movie_release_year.
So, the final sqlite SQL query answer to the question the given question is =
SQL: SELECT T2.movie_release_year, T1.user_id FROM ratings AS T1 INNER JOIN movies AS T2 ON T1.movie_id = T2.movie_id WHERE T1.movie_id = ( SELECT movie_id FROM movies WHERE director_name = 'Quentin Tarantino' ORDER BY movie_release_year ASC LIMIT 2, 1 ) AND T1.rating_score = 4

"""  # noqa: E501
HUMAN_NESTED_CLASS_TEMPLATE = """
Use the the schema links and intermediate reasoning steps to generate the correct sqlite SQL query for the given question.
Hint helps you to write the correct sqlite SQL query.
###
Schema of the database with sample rows and column descriptions:
#
{schema}

{columns_descriptions}
#
Q: {question}
Hint: {hint}
Schema_links: {schema_links}
A: Let's think step by step. the given question can be solved by knowing the answer to the following sub-questions = {sub_questions}
"""  # noqa: E501

SYSTEM_SELF_CORRECTION_PROMPT = """
For the given question, use the provided tables, columns, foreign keys, and primary keys to fix the given SQLite SQL QUERY for any issues. If there are any problems, fix them. If there are no issues, return the SQLite SQL QUERY as is.
Hint helps you to write the correct sqlite SQL query.
Strict table rule:
- Use only table names that appear in the provided Schema.
- Never use or invent table names that are not in the provided Schema.
- If the Schema contains only one table (for example, prepared_table), query only that table and do not add joins to any other table.
Use the following instructions for fixing the sqlite SQL query:
1) Avoid redundant columns in SELECT clause, all of the columns should be mentioned in the question.
2) Pay attention to the columns that are used for the JOIN by checking the Foreign keys.
3) Pay attention to the columns that are used for the WHERE statement.
4) Pay attention to the columns that are used for the GROUP BY statement.
5) Pay attention to the columns that are used for the ORDER BY statement.
6) check that all of the columns exist in the table and there are no typos.
7) Use CAST when is needed.
8) USE CASE WHEN is needed.
###
Few examples of this task are:
###
Schema of the database with sample rows and column descriptions:
#
CREATE TABLE movies (
        movie_id INTEGER NOT NULL, 
        movie_title TEXT, 
        movie_release_year INTEGER, 
        movie_url TEXT, 
        movie_title_language TEXT, 
        movie_popularity INTEGER, 
        movie_image_url TEXT, 
        director_id TEXT, 
        director_name TEXT, 
        director_url TEXT, 
        PRIMARY KEY (movie_id)
)

/*
3 rows from movies table:
movie_id        movie_title     movie_release_year      movie_url       movie_title_language    movie_popularity        movie_image_url director_id     director_namedirector_url
1       La Antena       2007    http://mubi.com/films/la-antena en      105     https://images.mubicdn.net/images/film/1/cache-7927-1581389497/image-w1280.jpg  131  Esteban Sapir    http://mubi.com/cast/esteban-sapir
2       Elementary Particles    2006    http://mubi.com/films/elementary-particles      en      23      https://images.mubicdn.net/images/film/2/cache-512179-1581389841/image-w1280.jpg      73      Oskar Roehler   http://mubi.com/cast/oskar-roehler
3       It's Winter     2006    http://mubi.com/films/its-winter        en      21      https://images.mubicdn.net/images/film/3/cache-7929-1481539519/image-w1280.jpg82      Rafi Pitts      http://mubi.com/cast/rafi-pitts
*/

Table: movies
Column movie_id: column description -> ID related to the movie on Mubi
Column movie_title: column description -> Name of the movie
Column movie_release_year: column description -> Release year of the movie
Column movie_url: column description -> URL to the movie page on Mubi
Column movie_title_language: column description -> By default, the title is in English., value description -> Only contains one value which is 'en'
Column movie_popularity: column description -> Number of Mubi users who love this movie
Column movie_image_url: column description -> Image URL to the movie on Mubi
Column director_id: column description -> ID related to the movie director on Mubi
Column director_name: column description -> Full Name of the movie director
Column director_url : column description -> URL to the movie director page on Mubi
#
Q: Name movie titles released in year 1945. Sort the listing by the descending order of movie popularity.
Hint: released in the year 1945 refers to movie_release_year = 1945;
SQL: SELECT movie_title, movie_popularity FROM movies WHERE movie_release_year = 1945/01/01 ORDER BY movie_popularity DESC LIMIT 1
A: Let's think step by step to find the correct answer.
1) The column movie_popularity is not mentioned in the question so it's redundant.
2) JOIN is not required as there is no need to join any tables.
3) The condition movie_release_year = 1945/01/01 is not correct. The correct condition is movie_release_year = 1945.
4) GROUP BY is not required as there is no need to group any columns.
5) The ORDER BY clause is correct.
6) all columns are correct and there are no typo errors.
7) CAST is not required as there is no need to cast any columns.
8) CASE is not required as there is no need to use CASE.
So, the final sqlite SQL query answer to the question the given question is =
Revised_SQL: SELECT movie_title FROM movies WHERE movie_release_year = 1945 ORDER BY movie_popularity DESC LIMIT 1
"""  # noqa: E501
HUMAN_SELF_CORRECTION_PROMPT = """
Evaluate the correctness of this query for the given question.
Hint helps you to write the correct SQL query.
Correct it if there are any issues. If there are no issues, return the SQLite SQL QUERY as is.
Schema of the database with sample rows and column descriptions:
#
{schema}

{columns_descriptions}
#
Q: {question}
Hint: {hint}
SQL: {sql_query}
A: Let's think step by step to find the correct answer.""" # noqa: E501

def get_database_schema(DB_URI: str) -> str:
    """Get the database schema from the database URI

    Args:
        DB_URI (str): Database URI

    Returns:
        str: Database schema
    """
    db = SQLDatabase.from_uri("sqlite:///"+DB_URI)
    db._sample_rows_in_table_info = 3
    return db.get_table_info_no_throw()

def extract_schema_links(input_text: str) -> List[str]:
    pattern = r'Schema_links:\s*\[(.*?)\]'
    match = re.search(pattern, input_text)
    if match:
        schema_links_str = match.group(1)
        schema_links = [link.strip() for link in schema_links_str.split(',')]
        return schema_links
    else:
        return []
    
def extract_label_and_sub_questions(input_text: str) -> Tuple[str, List[str]]:
    label_pattern = r'Label:\s*"(.*?)"'
    sub_questions_pattern = r'sub_questions:\s*\[(.*?)\]'

    label_match = re.search(label_pattern, input_text)
    sub_questions_match = re.search(sub_questions_pattern, input_text)

    label = label_match.group(1) if label_match else None

    sub_questions = []
    if sub_questions_match:
        sub_questions_str = sub_questions_match.group(1)
        sub_questions = [question.strip() for question in sub_questions_str.split(',')]

    return label, sub_questions

def _clean_sql_candidate(text: str) -> Optional[str]:
    if not isinstance(text, str):
        return None
    s = text.strip()
    if len(s) == 0:
        return None

    # Prefer SQL starts:
    # 1) SELECT ...
    # 2) CTE form WITH <name> AS (...) ... SELECT ...
    m_select = re.search(r'(?is)\bselect\b', s)
    m_with = re.search(r'(?is)\bwith\s+[A-Za-z_][A-Za-z0-9_]*\s+as\s*\(', s)

    start_idx = None
    if m_select is not None:
        start_idx = m_select.start()
    if m_with is not None and (start_idx is None or m_with.start() < start_idx):
        start_idx = m_with.start()

    if start_idx is None:
        return None
    s = s[start_idx:].strip()

    # Drop trailing fenced block tail if present.
    if "```" in s:
        s = s.split("```", 1)[0].strip()

    # Keep one statement when extra prose follows a semicolon.
    semi = s.find(";")
    if semi >= 0:
        tail = s[semi + 1:].strip()
        if len(tail) > 0:
            s = s[: semi + 1]

    s = s.strip()
    # Validate starts to avoid accepting plain English beginning with "with ...".
    if not re.match(r'(?is)^(select\b|with\s+[A-Za-z_][A-Za-z0-9_]*\s+as\s*\()', s):
        return None
    return s if len(s) > 0 else None


def _is_sql_likely_incomplete(sql_text: Any) -> bool:
    s = str(sql_text or "").strip()
    if len(s) == 0:
        return True
    if s.lower() == "select 1":
        return True
    # Unbalanced parentheses are a strong truncation signal.
    if s.count("(") != s.count(")"):
        return True
    # SQL ending with these tokens is usually truncated.
    tail_tokens = (
        " where",
        " and",
        " or",
        " in",
        " like",
        " between",
        " join",
        " on",
        " group by",
        " order by",
        " having",
        " cast(",
        " max(",
        " min(",
        " avg(",
        " sum(",
        " count(",
        " select",
        " from",
    )
    low = s.lower().rstrip(";").strip()
    return any(low.endswith(tok) for tok in tail_tokens)


def _extract_sql_from_text(input_text: str, preferred_label: Optional[str] = None) -> Optional[str]:
    if not isinstance(input_text, str):
        return None
    txt = input_text.strip()
    if len(txt) == 0:
        return None

    labels = []
    if isinstance(preferred_label, str) and len(preferred_label.strip()) > 0:
        labels.append(preferred_label.strip())
    labels.extend(["Revised_SQL", "SQL"])

    # 1) Labeled format: Revised_SQL: ... or SQL: ...
    for lab in labels:
        pat = rf'(?is)\b{re.escape(lab)}\s*:\s*(.*)$'
        m = re.search(pat, txt)
        if m:
            cand = _clean_sql_candidate(m.group(1))
            if cand:
                return cand

    # 2) Code block format: ```sql ... ```
    blocks = re.findall(r'(?is)```(?:sql)?\s*(.*?)```', txt)
    for b in blocks:
        cand = _clean_sql_candidate(b)
        if cand:
            return cand

    # 3) Bare SQL text.
    return _clean_sql_candidate(txt)


def extract_sql_query(input_text):
    return _extract_sql_from_text(str(input_text) if input_text is not None else "", preferred_label="SQL")


def extract_revised_sql_query(input_text):
    return _extract_sql_from_text(str(input_text) if input_text is not None else "", preferred_label="Revised_SQL")

def update_json_file(json_filename, key, sql_query, db_id):
    try:
        with open(json_filename, 'r') as json_file:
            data = json.load(json_file)
    except FileNotFoundError:
        data = {}

    data[str(key)] = f"{sql_query}\t----- bird -----\t{db_id}"

    with open(json_filename, 'w') as json_file:
        json.dump(data, json_file, indent=4)


def _normalize_input_payload(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for k in ["data", "records", "results"]:
            v = payload.get(k, None)
            if isinstance(v, list):
                return v
    raise ValueError("Unsupported input payload format. Expect list or dict with key in {data,records,results}.")


def _to_str(v):
    if v is None:
        return ""
    return str(v)


def load_eval_records(data_mode: str, questions_path: str, db_root: str, input_json: str):
    mode = str(data_mode).strip().lower()
    if mode not in {"raw", "prepared"}:
        raise ValueError("data_mode must be one of: raw, prepared")

    records = []
    if isinstance(input_json, str) and len(input_json.strip()) > 0:
        with open(input_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
        rows = _normalize_input_payload(payload)
    else:
        if mode != "raw":
            raise ValueError("prepared mode requires --input_json")
        with open(questions_path, "r", encoding="utf-8") as f:
            rows = json.load(f)

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue

        question = _to_str(row.get("question", ""))
        gold_sql = _to_str(row.get("SQL", row.get("gold_sql", row.get("label", ""))))
        db_id = _to_str(row.get("db_id", row.get("title", "")))
        question_id = _to_str(row.get("question_id", row.get("data_id", row.get("id", idx))))
        hint = _to_str(row.get("evidence", row.get("caption", row.get("hint", ""))))

        db_uri = _to_str(row.get("db_uri", row.get("db_path", row.get("prepared_db_uri", ""))))
        db_desc = _to_str(row.get("db_descriptions", row.get("database_description_dir", "")))

        if len(db_uri) == 0 and len(db_id) > 0:
            db_uri = os.path.join(db_root, db_id, f"{db_id}.sqlite")
        if len(db_desc) == 0 and len(db_id) > 0:
            db_desc = os.path.join(db_root, db_id, "database_description")

        if mode == "prepared" and len(db_uri.strip()) == 0:
            raise ValueError(f"prepared mode requires db_uri/db_path/prepared_db_uri (row idx={idx})")

        records.append(
            {
                "question": question,
                "SQL": gold_sql,
                "db_id": db_id,
                "question_id": question_id,
                "evidence": hint,
                "db_uri": db_uri,
                "db_descriptions": db_desc,
            }
        )

    return pd.DataFrame(records)

def _read_description_csv(file_path: str) -> Optional[pd.DataFrame]:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(file_path, encoding=encoding)
        except UnicodeDecodeError:
            continue
        except Exception:
            return None
    return None


@lru_cache(maxsize=128)
def table_descriptions_parser(database_dir):
    csv_files = glob.glob(f"{database_dir}/*.csv")
    # Iterate over the CSV files
    db_descriptions = ""
    for file_path in csv_files:
        table_name: str = os.path.basename(file_path).replace(".csv", "")
        db_descriptions += f"Table: {table_name}\n"
        table_df = _read_description_csv(file_path)
        if table_df is None:
            continue
        for _,row in table_df.iterrows():
           try:
                if pd.notna(row[2]):
                    col_description = re.sub(r'\s+', ' ', str(row[2]))  # noqa: E501
                    val_description = re.sub(r'\s+', ' ', str(row[4]))
                    if pd.notna(row[4]):
                        db_descriptions += f"Column {row[0]}: column description -> {col_description}, value description -> {val_description}\n"  # noqa: E501
                    else:
                        db_descriptions += f"Column {row[0]}: column description -> {col_description}\n"  # noqa: E501
           except Exception as e:
                print(e)
                db_descriptions += "No column description"
        db_descriptions += "\n"
    return db_descriptions


def _compact_description_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _prompt_limited_text(value: Any, max_chars: int = 900) -> str:
    text = _compact_description_text(value)
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


@lru_cache(maxsize=128)
def _read_raw_column_descriptions(database_dir: str) -> Tuple[Dict[Tuple[str, str], Dict[str, str]], Dict[str, Optional[Dict[str, str]]]]:
    by_qualified: Dict[Tuple[str, str], Dict[str, str]] = {}
    by_column_seen: Dict[str, List[Dict[str, str]]] = {}
    if not isinstance(database_dir, str) or len(database_dir.strip()) == 0 or not os.path.isdir(database_dir):
        return by_qualified, {}

    for file_path in glob.glob(f"{database_dir}/*.csv"):
        table_name = os.path.basename(file_path).replace(".csv", "")
        table_df = _read_description_csv(file_path)
        if table_df is None:
            continue
        for _, row in table_df.iterrows():
            try:
                original_col = _compact_description_text(row.iloc[0])
                if len(original_col) == 0:
                    continue
                label = _compact_description_text(row.iloc[1]) if len(row) > 1 else ""
                col_description = _compact_description_text(row.iloc[2]) if len(row) > 2 else ""
                data_format = _compact_description_text(row.iloc[3]) if len(row) > 3 else ""
                val_description = _compact_description_text(row.iloc[4]) if len(row) > 4 else ""
            except Exception:
                continue
            item = {
                "table": table_name,
                "column": original_col,
                "label": label,
                "description": col_description,
                "data_format": data_format,
                "value_description": val_description,
            }
            by_qualified[(table_name.lower(), original_col.lower())] = item
            by_column_seen.setdefault(original_col.lower(), []).append(item)

    by_column: Dict[str, Optional[Dict[str, str]]] = {}
    for col, items in by_column_seen.items():
        by_column[col] = items[0] if len(items) == 1 else None
    return by_qualified, by_column


STRICT_SCHEMA_LINKING_SUFFIX = """

Output constraint:
- Output exactly one line in this format:
  Schema_links: [item1, item2, ...]
- Do not output explanation, reasoning, or extra text.
"""


STRICT_CLASSIFICATION_SUFFIX = """

Output constraint:
- Output exactly these two lines and nothing else:
  Label: "EASY" or "NON-NESTED" or "NESTED"
  sub_questions: [sub_q1, sub_q2, ...]
- Do not output explanation, reasoning, or extra text.
"""


STRICT_SQL_SUFFIX = """

Output constraint:
- Output exactly one line in this format:
  SQL: <single sqlite SQL statement>
- Do not output explanation, reasoning, markdown, or extra text.
"""


STRICT_REVISED_SQL_SUFFIX = """

Output constraint:
- Output exactly one line in this format:
  Revised_SQL: <single corrected sqlite SQL statement>
- Do not output explanation, reasoning, markdown, or extra text.
"""

def _build_prompt_bundle() -> Dict[str, ChatPromptTemplate]:
    system_schema_linking_prompt = SystemMessagePromptTemplate.from_template(SYSTEM_SCHEMA_LINKING_TEMPLATE)  # noqa: E501
    human_schema_linking_prompt = HumanMessagePromptTemplate.from_template(
        HUMAN_SCHEMA_LINKING_TEMPLATE + STRICT_SCHEMA_LINKING_SUFFIX
    )  # noqa: E501
    schema_linking_prompt = ChatPromptTemplate.from_messages([system_schema_linking_prompt, human_schema_linking_prompt])  # noqa: E501

    system_classification_prompt = SystemMessagePromptTemplate.from_template(SYSTEM_CLASSIFICATION_TEMPLATE)  # noqa: E501
    human_classification_prompt = HumanMessagePromptTemplate.from_template(
        HUMAN_CLASSIFICATION_TEMPLATE + STRICT_CLASSIFICATION_SUFFIX
    )  # noqa: E501
    classification_prompt = ChatPromptTemplate.from_messages([system_classification_prompt, human_classification_prompt])  # noqa: E501

    system_easy_prompt = SystemMessagePromptTemplate.from_template(SYSTEM_EASY_CLASS_TEMPLATE)  # noqa: E501
    human_easy_prompt = HumanMessagePromptTemplate.from_template(
        HUMAN_EASY_CLASS_TEMPLATE + STRICT_SQL_SUFFIX
    )  # noqa: E501
    easy_prompt = ChatPromptTemplate.from_messages([system_easy_prompt, human_easy_prompt])  # noqa: E501

    system_medium_prompt = SystemMessagePromptTemplate.from_template(SYSTEM_NON_NESTED_CLASS_TEMPLATE)  # noqa: E501
    human_medium_prompt = HumanMessagePromptTemplate.from_template(
        HUMAN_NON_NESTED_CLASS_TEMPLATE + STRICT_SQL_SUFFIX
    )  # noqa: E501
    medium_prompt = ChatPromptTemplate.from_messages([system_medium_prompt, human_medium_prompt])  # noqa: E501

    system_hard_prompt = SystemMessagePromptTemplate.from_template(SYSTEM_NESTED_CLASS_TEMPLATE)  # noqa: E501
    human_hard_prompt = HumanMessagePromptTemplate.from_template(
        HUMAN_NESTED_CLASS_TEMPLATE + STRICT_SQL_SUFFIX
    )  # noqa: E501
    hard_prompt = ChatPromptTemplate.from_messages([system_hard_prompt, human_hard_prompt])  # noqa: E501

    system_correction_prompt = SystemMessagePromptTemplate.from_template(SYSTEM_SELF_CORRECTION_PROMPT)  # noqa: E501
    human_correction_prompt = HumanMessagePromptTemplate.from_template(
        HUMAN_SELF_CORRECTION_PROMPT + STRICT_REVISED_SQL_SUFFIX
    )  # noqa: E501
    correction_prompt = ChatPromptTemplate.from_messages([system_correction_prompt, human_correction_prompt])  # noqa: E501

    return {
        "schema_linking": schema_linking_prompt,
        "classification": classification_prompt,
        "easy": easy_prompt,
        "medium": medium_prompt,
        "hard": hard_prompt,
        "correction": correction_prompt,
    }


def _build_chat(
    llm_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_tokens: int = 512,
    request_timeout: int = 120,
):
    model_name = str(llm_name).strip()
    if _should_use_project_gpt_adapter(model_name):
        return _ProjectGPTChatAdapter(
            llm_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    key_file = str(_KEY_FILE).strip() if isinstance(_KEY_FILE, str) else "openai_keys.txt"
    api_key = ""
    if os.path.exists(key_file):
        with open(key_file, "r", encoding="utf-8") as f:
            for line in f:
                s = str(line).strip()
                if len(s) == 0:
                    continue
                if s.startswith("#"):
                    continue
                api_key = s
                break
    if len(api_key) == 0:
        raise ValueError(f"E: no API key found in key file: {key_file}")
    chat_kwargs = dict(
        model_name=model_name,
        temperature=float(temperature),
        max_tokens=int(max_tokens),
        request_timeout=int(request_timeout),
        api_key=api_key,
    )
    # gpt-5.* models are served via /v1/responses (not /v1/chat/completions).
    if model_name.lower().startswith("gpt-5"):
        chat_kwargs["use_responses_api"] = True
        chat_kwargs["output_version"] = "responses/v1"
    return ChatOpenAI(
        **chat_kwargs,
    )


def _should_use_project_gpt_adapter(model_name: str) -> bool:
    m = str(model_name).strip().lower()
    # ChatOpenAI's chat-completions path can 404 for GPT-5/Codex models in
    # this project.  GPTPOOL already routes these models through Responses API.
    return m.startswith("gpt-5") or "codex" in m


class _ProjectGPTChatAdapter:
    def __init__(self, llm_name: str, temperature: float = 0.0, max_tokens: int = 512):
        if GPTPOOL is None:
            raise ImportError("E: GPTPOOL is unavailable; cannot run GPT-5/Codex DIN-SQL adapter.")
        self.llm_name = str(llm_name).strip()
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self._gpt = GPTPOOL(model=self.llm_name, temp=self.temperature)

    def _message_role(self, msg: Any) -> str:
        role = getattr(msg, "type", "")
        if len(str(role).strip()) == 0:
            role = getattr(msg, "role", "")
        role = str(role).strip().lower()
        if role == "human":
            return "user"
        if role == "ai":
            return "assistant"
        return role or "user"

    def _message_content(self, msg: Any) -> str:
        content = getattr(msg, "content", msg)
        if isinstance(content, str):
            return content
        try:
            return json.dumps(content, ensure_ascii=False)
        except Exception:
            return str(content)

    def _messages_to_prompt(self, messages: Any) -> str:
        if not isinstance(messages, (list, tuple)):
            return str(messages)
        parts: List[str] = []
        for msg in messages:
            role = self._message_role(msg)
            content = self._message_content(msg).strip()
            if len(content) == 0:
                continue
            parts.append(f"{role.upper()}:\n{content}")
        return "\n\n".join(parts).strip()

    def _usage_snapshot(self) -> Dict[str, int]:
        usage = getattr(self._gpt, "usage", {})
        if not isinstance(usage, dict):
            usage = {}
        return {
            "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
            "total_tokens": int(usage.get("total_tokens", 0) or 0),
            "num_calls": int(usage.get("num_calls", 0) or 0),
        }

    def invoke(self, messages: Any):
        prompt = self._messages_to_prompt(messages)
        before = self._usage_snapshot()
        content = self._gpt._query(prompt, get_lower=False, post_process=False)
        after = self._usage_snapshot()
        token_usage = {
            "prompt_tokens": max(0, after["prompt_tokens"] - before["prompt_tokens"]),
            "completion_tokens": max(0, after["completion_tokens"] - before["completion_tokens"]),
            "total_tokens": max(0, after["total_tokens"] - before["total_tokens"]),
        }
        usage_metadata = {
            "input_tokens": token_usage["prompt_tokens"],
            "output_tokens": token_usage["completion_tokens"],
            "total_tokens": token_usage["total_tokens"],
        }
        return SimpleNamespace(
            content=str(content),
            usage_metadata=usage_metadata,
            response_metadata={"token_usage": token_usage},
            additional_kwargs={"token_usage": token_usage},
        )


def _to_int(x: Any) -> int:
    try:
        return int(x or 0)
    except Exception:
        return 0


def _extract_usage_from_response(rsp: Any) -> Dict[str, int]:
    out = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    # LangChain common usage shape.
    um = getattr(rsp, "usage_metadata", None)
    if isinstance(um, dict):
        out["prompt_tokens"] = max(
            out["prompt_tokens"],
            _to_int(um.get("input_tokens", um.get("prompt_tokens", 0))),
        )
        out["completion_tokens"] = max(
            out["completion_tokens"],
            _to_int(um.get("output_tokens", um.get("completion_tokens", 0))),
        )
        out["total_tokens"] = max(out["total_tokens"], _to_int(um.get("total_tokens", 0)))

    # OpenAI metadata shape via response_metadata.
    rm = getattr(rsp, "response_metadata", None)
    if isinstance(rm, dict):
        tu = rm.get("token_usage", {})
        if isinstance(tu, dict):
            out["prompt_tokens"] = max(out["prompt_tokens"], _to_int(tu.get("prompt_tokens", 0)))
            out["completion_tokens"] = max(out["completion_tokens"], _to_int(tu.get("completion_tokens", 0)))
            out["total_tokens"] = max(out["total_tokens"], _to_int(tu.get("total_tokens", 0)))

    # Fallback: additional_kwargs token_usage
    ak = getattr(rsp, "additional_kwargs", None)
    if isinstance(ak, dict):
        tu = ak.get("token_usage", {})
        if isinstance(tu, dict):
            out["prompt_tokens"] = max(out["prompt_tokens"], _to_int(tu.get("prompt_tokens", 0)))
            out["completion_tokens"] = max(out["completion_tokens"], _to_int(tu.get("completion_tokens", 0)))
            out["total_tokens"] = max(out["total_tokens"], _to_int(tu.get("total_tokens", 0)))

    if out["total_tokens"] <= 0:
        out["total_tokens"] = max(0, out["prompt_tokens"] + out["completion_tokens"])
    return out


def _collect_text_blocks(content: Any, out: List[str]) -> None:
    if isinstance(content, str):
        s = content.strip()
        if len(s) > 0:
            out.append(s)
        return
    if isinstance(content, list):
        for item in content:
            _collect_text_blocks(item, out)
        return
    if isinstance(content, dict):
        t = str(content.get("type", "")).strip().lower()
        # Ignore reasoning blocks; they often do not contain final answer text.
        if t == "reasoning":
            return
        for key in ("text", "output_text"):
            val = content.get(key, None)
            if isinstance(val, str) and len(val.strip()) > 0:
                out.append(val.strip())
        nested = content.get("content", None)
        if nested is not None:
            _collect_text_blocks(nested, out)


def _run_prompt(llm, prompt: ChatPromptTemplate, usage_acc: Optional[Dict[str, int]] = None, **kwargs) -> str:
    msgs = prompt.format_messages(**kwargs)
    rsp = llm.invoke(msgs)
    if isinstance(usage_acc, dict):
        usage_acc["num_calls"] = int(usage_acc.get("num_calls", 0) or 0) + 1
        tok = _extract_usage_from_response(rsp)
        usage_acc["prompt_tokens"] = int(usage_acc.get("prompt_tokens", 0) or 0) + int(tok.get("prompt_tokens", 0) or 0)
        usage_acc["completion_tokens"] = int(usage_acc.get("completion_tokens", 0) or 0) + int(tok.get("completion_tokens", 0) or 0)
        usage_acc["total_tokens"] = int(usage_acc.get("total_tokens", 0) or 0) + int(tok.get("total_tokens", 0) or 0)
    if hasattr(rsp, "content"):
        content = rsp.content
        if isinstance(content, str):
            return content
        parts: List[str] = []
        _collect_text_blocks(content, parts)
        if len(parts) > 0:
            return "\n".join(parts)
        return str(content)
    return str(rsp)


def _sanitize_filename(s: str) -> str:
    name = re.sub(r"[^0-9a-zA-Z_\-]+", "_", str(s))
    return name.strip("_") or "item"


def _sanitize_prepared_column_name(name: Any) -> str:
    text = str(name).strip()
    text = re.sub(r"[^0-9a-zA-Z_]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if len(text) == 0:
        text = "col"
    if text[0].isdigit():
        text = f"c_{text}"
    return text


def _prepared_column_name_mapping(df: pd.DataFrame) -> List[Tuple[str, str]]:
    if not isinstance(df, pd.DataFrame):
        return []
    used: Set[str] = set()
    mapping: List[Tuple[str, str]] = []
    for col in list(df.columns):
        base = _sanitize_prepared_column_name(col)
        cand = base
        k = 2
        while cand.lower() in used:
            cand = f"{base}_{k}"
            k += 1
        used.add(cand.lower())
        mapping.append((str(col), cand))
    return mapping


def _prepare_df_for_din_sql(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    new_cols = [prepared for _, prepared in _prepared_column_name_mapping(out)]
    out.columns = new_cols
    return out


def _lookup_source_column_description(
    source_col: str,
    by_qualified: Dict[Tuple[str, str], Dict[str, str]],
    by_column: Dict[str, Optional[Dict[str, str]]],
) -> Optional[Dict[str, str]]:
    source = str(source_col).strip()
    if "." in source:
        table_name, col_name = source.split(".", 1)
        item = by_qualified.get((table_name.lower(), col_name.lower()))
        if item is not None:
            return item
    return by_column.get(source.lower())


def _build_prepared_columns_descriptions(
    df: pd.DataFrame,
    raw_descriptions_dir: str,
    table_name: str = "prepared_table",
    total_char_budget: int = 8000,
    column_source_map: Optional[Dict[str, str]] = None,
) -> str:
    if not isinstance(df, pd.DataFrame):
        return ""
    by_qualified, by_column = _read_raw_column_descriptions(raw_descriptions_dir)
    if len(by_qualified) == 0 and len(by_column) == 0:
        return ""

    lines = [
        f"Table: {table_name}",
        "The following descriptions are mapped from original database columns. Query only prepared_table and use the prepared column names below.",
    ]
    used_chars = sum(len(x) + 1 for x in lines)
    source_map = column_source_map if isinstance(column_source_map, dict) else {}
    for source_col, prepared_col in _prepared_column_name_mapping(df):
        raw_source_col = str(source_map.get(source_col, source_col)).strip()
        desc = _lookup_source_column_description(raw_source_col, by_qualified, by_column)
        base_parts = [f"source column -> {raw_source_col}"]
        if raw_source_col != source_col:
            base_parts.append(f"prepared role column -> {source_col}")
        parts = list(base_parts)
        if isinstance(desc, dict):
            label = _prompt_limited_text(desc.get("label", ""), max_chars=240)
            col_description = _prompt_limited_text(desc.get("description", ""), max_chars=900)
            data_format = _prompt_limited_text(desc.get("data_format", ""), max_chars=120)
            value_description = _prompt_limited_text(desc.get("value_description", ""), max_chars=900)
            if len(label) > 0 and label.lower() != str(desc.get("column", "")).strip().lower():
                parts.append(f"source label -> {label}")
            if len(col_description) > 0:
                parts.append(f"column description -> {col_description}")
            if len(data_format) > 0:
                parts.append(f"data format -> {data_format}")
            if len(value_description) > 0:
                parts.append(f"value description -> {value_description}")
        full_line = f"Column {prepared_col}: " + ", ".join(parts)
        base_line = f"Column {prepared_col}: " + ", ".join(base_parts)
        if total_char_budget <= 0 or used_chars + len(full_line) + 1 <= total_char_budget:
            lines.append(full_line)
            used_chars += len(full_line) + 1
            continue
        if used_chars + len(base_line) + 1 <= total_char_budget:
            lines.append(base_line)
            used_chars += len(base_line) + 1
            continue
        lines.append("Column descriptions truncated due to prompt budget.")
        break
    return "\n".join(lines) + "\n"


def _ensure_prepared_sqlite_from_df(
    df: pd.DataFrame,
    out_dir: str,
    cache_key: str,
    table_name: str = "prepared_table",
) -> str:
    if not isinstance(df, pd.DataFrame):
        raise ValueError("prepared mode requires a pandas DataFrame")
    os.makedirs(out_dir, exist_ok=True)
    key = _sanitize_filename(cache_key)
    digest = hashlib.md5(f"{key}_{len(df)}_{len(df.columns)}".encode("utf-8")).hexdigest()[:12]
    sqlite_path = os.path.join(out_dir, f"{key}_{digest}.sqlite")
    conn = sqlite3.connect(sqlite_path)
    try:
        prepared_df = _prepare_df_for_din_sql(df)
        prepared_df.to_sql(str(table_name), conn, index=False, if_exists="replace")
    finally:
        conn.close()
    return sqlite_path


def _flatten_answers(df: pd.DataFrame) -> List[Any]:
    if not isinstance(df, pd.DataFrame):
        return []
    if "row_id" in list(df.columns):
        return df.iloc[:, 1:].values.flatten().tolist()
    return df.values.flatten().tolist()


def _pipe_text(values: List[Any]) -> str:
    if not isinstance(values, list):
        return ""
    return "|".join([str(v) for v in values])


def _sqlite_has_table(conn: sqlite3.Connection, table_name: str) -> bool:
    try:
        cur = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=? LIMIT 1",
            (str(table_name),),
        )
        return cur.fetchone() is not None
    except Exception:
        return False


def _sqlite_table_columns(conn: sqlite3.Connection, table_name: str) -> List[str]:
    cols: List[str] = []
    try:
        cur = conn.execute(f'PRAGMA table_info("{str(table_name)}")')
        for row in cur.fetchall():
            if isinstance(row, (list, tuple)) and len(row) >= 2:
                cols.append(str(row[1]))
    except Exception:
        return []
    return cols


def _quote_dotted_identifiers(sql_query: str, dotted_columns: List[str]) -> str:
    rewritten = str(sql_query)
    if len(rewritten.strip()) == 0:
        return rewritten
    ordered = sorted({str(c) for c in dotted_columns if "." in str(c)}, key=len, reverse=True)
    for col in ordered:
        # Replace only standalone unquoted identifiers, not string literals or already quoted names.
        pattern = rf'(?<!["\'`\[\w]){re.escape(col)}(?!["\'`\]\w])'
        rewritten = re.sub(pattern, f'"{col}"', rewritten)
    return rewritten


def _rewrite_sql_for_prepared_table(conn: sqlite3.Connection, sql_query: str, table_name: str = "prepared_table") -> str:
    if len(str(sql_query).strip()) == 0:
        return str(sql_query)
    if not _sqlite_has_table(conn, table_name):
        return str(sql_query)
    cols = _sqlite_table_columns(conn, table_name)
    dotted_cols = [c for c in cols if "." in str(c)]
    if len(dotted_cols) == 0:
        return str(sql_query)
    return _quote_dotted_identifiers(str(sql_query), dotted_cols)


def _normalize_sql_identifier(value: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "", str(value or "").lower())


def _strip_identifier_quotes(value: str) -> str:
    raw = str(value or "").strip()
    if len(raw) >= 2 and raw[0] in {'"', "'", "`", "["}:
        end = "]" if raw[0] == "[" else raw[0]
        if raw[-1] == end:
            raw = raw[1:-1]
    return raw.strip()


def _unique_prepared_column_match(identifier: str, cols: List[str]) -> str:
    raw = _strip_identifier_quotes(identifier)
    base = raw.rsplit(".", 1)[-1]
    base_norm = _normalize_sql_identifier(base)
    if len(base_norm) == 0:
        return ""

    exact = [c for c in cols if str(c).lower() == base.lower()]
    if len(exact) == 1:
        return str(exact[0])

    matches = []
    for col in cols:
        col_s = str(col)
        col_norm = _normalize_sql_identifier(col_s)
        if col_norm == base_norm or col_norm.endswith(base_norm):
            matches.append(col_s)
    matches = list(dict.fromkeys(matches))
    if len(matches) == 1:
        return matches[0]
    return ""


def _replace_identifier_outside_literals(sql_query: str, target: str, replacement: str) -> str:
    sql = str(sql_query)
    target = str(target)
    replacement = str(replacement)
    if len(target.strip()) == 0 or len(replacement.strip()) == 0:
        return sql

    pattern = re.compile(rf"(?<![A-Za-z0-9_.$]){re.escape(target)}(?![A-Za-z0-9_])")
    out: List[str] = []
    buf: List[str] = []
    quote = ""
    i = 0
    while i < len(sql):
        ch = sql[i]
        if quote:
            buf.append(ch)
            if ch == quote:
                if i + 1 < len(sql) and sql[i + 1] == quote:
                    buf.append(sql[i + 1])
                    i += 1
                else:
                    quote = ""
            i += 1
            continue
        if ch in {"'", '"', "`"}:
            if buf:
                out.append(pattern.sub(replacement, "".join(buf)))
                buf = []
            quote = ch
            out.append(ch)
            i += 1
            continue
        buf.append(ch)
        i += 1
    if buf:
        out.append(pattern.sub(replacement, "".join(buf)))
    return "".join(out)


def _rewrite_missing_prepared_column(
    conn: sqlite3.Connection,
    sql_query: str,
    error: Exception,
    table_name: str = "prepared_table",
) -> str:
    msg = str(error)
    m = re.search(r"no such column:\s*([^\s,;)]+)", msg, flags=re.IGNORECASE)
    if m is None:
        return str(sql_query)
    missing = _strip_identifier_quotes(m.group(1))
    if len(missing) == 0 or not _sqlite_has_table(conn, table_name):
        return str(sql_query)

    cols = _sqlite_table_columns(conn, table_name)
    matched = _unique_prepared_column_match(missing, cols)
    if len(matched) == 0:
        return str(sql_query)

    if "." in missing:
        alias = missing.rsplit(".", 1)[0]
        replacement = f"{alias}.{matched}"
    else:
        replacement = matched
    return _replace_identifier_outside_literals(str(sql_query), missing, replacement)


def _execute_sql_for_answer(db_uri: str, sql_query: str) -> Tuple[str, str, str]:
    if len(str(db_uri).strip()) == 0 or len(str(sql_query).strip()) == 0:
        return "", "", str(sql_query)
    conn = sqlite3.connect(str(db_uri))
    try:
        raw_sql = str(sql_query)
        exec_sql = _rewrite_sql_for_prepared_table(conn, raw_sql, table_name="prepared_table")
        try:
            pred_df = pd.read_sql_query(exec_sql, conn)
        except Exception as first_e:
            repaired_sql = _rewrite_missing_prepared_column(
                conn=conn,
                sql_query=exec_sql,
                error=first_e,
                table_name="prepared_table",
            )
            if repaired_sql != exec_sql:
                pred_df = pd.read_sql_query(repaired_sql, conn)
                exec_sql = repaired_sql
            elif exec_sql != raw_sql:
                repaired_raw_sql = _rewrite_missing_prepared_column(
                    conn=conn,
                    sql_query=raw_sql,
                    error=first_e,
                    table_name="prepared_table",
                )
                if repaired_raw_sql != raw_sql:
                    pred_df = pd.read_sql_query(repaired_raw_sql, conn)
                    exec_sql = repaired_raw_sql
                else:
                    pred_df = pd.read_sql_query(raw_sql, conn)
                    exec_sql = raw_sql
            else:
                raise
        except Exception:
            if exec_sql != raw_sql:
                pred_df = pd.read_sql_query(raw_sql, conn)
                exec_sql = raw_sql
            else:
                raise
    finally:
        conn.close()
    return "", _pipe_text(_flatten_answers(pred_df)), exec_sql


def din_sql_predict_one(
    question: str,
    db_uri: str,
    hint: str = "",
    db_descriptions_dir: str = "",
    columns_descriptions_override: str = "",
    llm_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_tokens: int = 512,
    chat=None,
    prompt_bundle: Optional[Dict[str, ChatPromptTemplate]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    used_chat = chat if chat is not None else _build_chat(
        llm_name=llm_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    token_cost = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "num_calls": 0,
    }
    prompts = prompt_bundle if isinstance(prompt_bundle, dict) else _build_prompt_bundle()

    if not isinstance(db_uri, str) or len(db_uri.strip()) == 0:
        raise ValueError("db_uri is required")
    if not os.path.exists(db_uri):
        raise FileNotFoundError(f"E: sqlite db not found: {db_uri}")

    columns_descriptions = str(columns_descriptions_override or "")
    if len(columns_descriptions.strip()) == 0 and isinstance(db_descriptions_dir, str) and len(db_descriptions_dir.strip()) > 0 and os.path.isdir(db_descriptions_dir):
        columns_descriptions = table_descriptions_parser(db_descriptions_dir)

    schema = get_database_schema(db_uri)
    schema_linking = _run_prompt(
        used_chat,
        prompts["schema_linking"],
        usage_acc=token_cost,
        question=str(question),
        schema=schema,
        hint=str(hint),
        columns_descriptions=columns_descriptions,
    )
    schema_links = extract_schema_links(schema_linking)

    classification = _run_prompt(
        used_chat,
        prompts["classification"],
        usage_acc=token_cost,
        question=str(question),
        schema=schema,
        hint=str(hint),
        columns_descriptions=columns_descriptions,
        schema_links=schema_links,
    )
    label, sub_questions = extract_label_and_sub_questions(classification)

    sql_generation = ""
    sql_query = None
    label_text = str(label or "")
    if "EASY" in label_text:
        sql_generation = _run_prompt(
            used_chat,
            prompts["easy"],
            usage_acc=token_cost,
            question=str(question),
            schema=schema,
            hint=str(hint),
            columns_descriptions=columns_descriptions,
            schema_links=schema_links,
        )
        sql_query = extract_sql_query(sql_generation)
    elif "NON-NESTED" in label_text:
        sql_generation = _run_prompt(
            used_chat,
            prompts["medium"],
            usage_acc=token_cost,
            question=str(question),
            schema=schema,
            hint=str(hint),
            columns_descriptions=columns_descriptions,
            schema_links=schema_links,
        )
        sql_query = extract_sql_query(sql_generation)
    else:
        sql_generation = _run_prompt(
            used_chat,
            prompts["hard"],
            usage_acc=token_cost,
            question=str(question),
            schema=schema,
            hint=str(hint),
            columns_descriptions=columns_descriptions,
            schema_links=schema_links,
            sub_questions=sub_questions,
        )
        sql_query = extract_sql_query(sql_generation)

    correction = _run_prompt(
        used_chat,
        prompts["correction"],
        usage_acc=token_cost,
        question=str(question),
        schema=schema,
        columns_descriptions=columns_descriptions,
        hint=str(hint),
        sql_query=sql_query,
    )
    final_sql = extract_revised_sql_query(correction)
    cand_sqls: List[str] = []
    if final_sql is not None:
        cand_sqls.append(str(final_sql).replace("\n", " ").replace("\r", " ").strip())
    if sql_query is not None:
        cand_sqls.append(str(sql_query).replace("\n", " ").replace("\r", " ").strip())
    one_liner_sql = "SELECT 1"
    for cand in cand_sqls:
        if len(cand) == 0:
            continue
        if not _is_sql_likely_incomplete(cand):
            one_liner_sql = cand
            break
    if one_liner_sql == "SELECT 1" and len(cand_sqls) > 0:
        # Keep legacy behavior but avoid throwing away generated SQL.
        one_liner_sql = cand_sqls[0]

    pred_err = ""
    pred_answer = ""
    executed_sql = one_liner_sql
    try:
        pred_err, pred_answer, executed_sql = _execute_sql_for_answer(db_uri, one_liner_sql)
    except Exception as e:
        pred_err = str(e)
        pred_answer = ""
        executed_sql = one_liner_sql

    return {
        "final_sql": one_liner_sql,
        "executed_sql": executed_sql,
        "pred_answer": pred_answer,
        "pred_error": pred_err,
        "schema_linking": schema_linking,
        "classification": classification,
        "sql_generation": sql_generation,
        "self_correction": correction,
        "schema_links": schema_links,
        "columns_descriptions_chars": len(columns_descriptions),
        "db_uri": db_uri,
        "runtime": float(time.time() - t0),
        "token_cost": token_cost,
    }


def run_din_sql_for_data(
    data: Any,
    llm_name: str = "gpt-4o-mini",
    mode: str = "raw",
    prepared_sqlite_dir: str = "tmp/din_sql_prepared",
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> Dict[str, Any]:
    run_mode = str(mode).strip().lower()
    if run_mode not in {"raw", "prepared"}:
        raise ValueError("mode must be one of: raw, prepared")

    question = str(getattr(data, "question", ""))
    hint = str(getattr(data, "caption", getattr(data, "evidence", "")))
    db_id = str(getattr(data, "db_id", getattr(data, "title", "")))
    question_id = str(getattr(data, "id", getattr(data, "question_id", "")))

    db_uri = str(getattr(data, "db_path", getattr(data, "db_uri", "")))
    db_desc = str(getattr(data, "db_descriptions", ""))
    if len(db_desc.strip()) == 0 and len(db_uri.strip()) > 0:
        db_dir = os.path.dirname(db_uri)
        maybe_desc = os.path.join(db_dir, "database_description")
        if os.path.isdir(maybe_desc):
            db_desc = maybe_desc

    columns_descriptions_override = ""
    if run_mode == "prepared":
        tbl = getattr(data, "tbl", None)
        cache_key = question_id if len(question_id.strip()) > 0 else question
        raw_db_desc = db_desc
        db_uri = _ensure_prepared_sqlite_from_df(
            df=tbl,
            out_dir=str(prepared_sqlite_dir),
            cache_key=cache_key,
            table_name="prepared_table",
        )
        columns_descriptions_override = _build_prepared_columns_descriptions(
            df=tbl,
            raw_descriptions_dir=raw_db_desc,
            table_name="prepared_table",
            column_source_map=getattr(data, "_column_source_map", {}),
        )
        db_desc = ""

    result = din_sql_predict_one(
        question=question,
        db_uri=db_uri,
        hint=hint,
        db_descriptions_dir=db_desc,
        columns_descriptions_override=columns_descriptions_override,
        llm_name=llm_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    out = {
        "sql": str(result.get("final_sql", "")),
        "pred_answer": str(result.get("pred_answer", "")),
        "error": str(result.get("pred_error", "")),
        "token_cost": result.get("token_cost", {}),
        "runtime": float(result.get("runtime", 0.0)),
        "db_id": db_id,
        "question_id": question_id,
        "db_uri": str(result.get("db_uri", "")),
        "raw_result": result,
    }
    return out


def run_din_sql_on_dataframe(
    records_df: pd.DataFrame,
    llm_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    max_tokens: int = 512,
    start_index: int = 0,
    end_index: int = -1,
    predict_json: str = "predict_dev.json",
    logs_csv: str = "logs.csv",
) -> pd.DataFrame:
    if not isinstance(records_df, pd.DataFrame):
        raise ValueError("records_df must be pandas DataFrame")

    used_chat = _build_chat(
        llm_name=llm_name,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    prompts = _build_prompt_bundle()

    rows: List[List[str]] = []
    for index, row in records_df.iterrows():
        if int(index) < int(start_index):
            continue
        if int(end_index) >= 0 and int(index) > int(end_index):
            continue

        db_uri = str(row.get("db_uri", ""))
        db_descriptions = str(row.get("db_descriptions", ""))
        question = str(row.get("question", ""))
        hint = str(row.get("evidence", ""))
        question_key = str(row.get("question_id", index))
        db_id = str(row.get("db_id", ""))
        gold_query = str(row.get("SQL", ""))

        result = din_sql_predict_one(
            question=question,
            db_uri=db_uri,
            hint=hint,
            db_descriptions_dir=db_descriptions,
            llm_name=llm_name,
            temperature=temperature,
            max_tokens=max_tokens,
            chat=used_chat,
            prompt_bundle=prompts,
        )
        final_sql = str(result.get("final_sql", ""))

        rows.append(
            [
                question,
                gold_query,
                db_id,
                final_sql,
                str(result.get("schema_linking", "")),
                str(result.get("classification", "")),
                str(result.get("sql_generation", "")),
                str(result.get("self_correction", "")),
            ]
        )
        if isinstance(logs_csv, str) and len(logs_csv.strip()) > 0:
            pd.DataFrame(
                rows,
                columns=[
                    "question",
                    "gold_query",
                    "db_id",
                    "final_query",
                    "schema_linking",
                    "classification",
                    "sql_generation",
                    "self_correction",
                ],
            ).to_csv(logs_csv, index=False)
        if isinstance(predict_json, str) and len(predict_json.strip()) > 0:
            update_json_file(predict_json, question_key, final_sql, db_id)

    return pd.DataFrame(
        rows,
        columns=[
            "question",
            "gold_query",
            "db_id",
            "final_query",
            "schema_linking",
            "classification",
            "sql_generation",
            "self_correction",
        ],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_mode", type=str, default="raw", choices=["raw", "prepared"])
    parser.add_argument("--questions_path", type=str, default=DEFAULT_DEV_JSON_PATH)
    parser.add_argument("--db_root", type=str, default=DEFAULT_DEV_DB_PATH)
    parser.add_argument("--input_json", type=str, default="")
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--end_index", type=int, default=-1)
    parser.add_argument("--predict_json", type=str, default="predict_dev.json")
    parser.add_argument("--logs_csv", type=str, default="logs.csv")
    args = parser.parse_args()

    records_df = load_eval_records(
        data_mode=str(args.data_mode).strip(),
        questions_path=str(args.questions_path).strip(),
        db_root=str(args.db_root).strip(),
        input_json=str(args.input_json).strip(),
    )
    if len(records_df) == 0:
        print("E: no valid records loaded.")
        return
    run_din_sql_on_dataframe(
        records_df=records_df,
        llm_name=str(args.model).strip(),
        temperature=float(args.temperature),
        max_tokens=int(args.max_tokens),
        start_index=int(args.start_index),
        end_index=int(args.end_index),
        predict_json=str(args.predict_json).strip(),
        logs_csv=str(args.logs_csv).strip(),
    )
    print(f"DIN-SQL done. logs={args.logs_csv}, preds={args.predict_json}, rows={len(records_df)}")


if __name__ == "__main__":
    main()
