# A Two-Stage, Time-Aware Hybrid System for Movie Recommendation

🚧 CHANGE IF NEEDED 🚧

This project proposes a two-stage, time-aware hybrid recommender system designed to address common challenges in movie recommendation, such as the cold start problem and data sparsity. By leveraging the MovieLens-32M and IMDb datasets, the system first generates potential movie candidates through a combination of matrix completion, session-based GRU, and GNN propagation with temporal weighting. In the second stage, these candidates are re-ranked using a Neural Matrix Factorization (NeuMF) model to produce a final list of top-N suggestions. The ultimate goal is to enhance the user experience by providing more accurate and personalized movie recommendations that adapt to a user's evolving tastes.

## 📂 Cleaned Datasets

The cleaned MovieLens + IMDb data used for this project are available here:

👉 [Download from Google Drive](https://drive.google.com/drive/folders/1M43_FJGeb_XhqQzpxeLr1cmhoit7beT4?usp=sharing)

Files:
📦 hybrid_ratings_movies.parquet
Description:
This file combines user–movie interaction data (processed_ratings.parquet)
with movie-level metadata (merged_movie_metadata_with_names.parquet)
to create a single, unified dataset for hybrid recommender models.

Each row represents one user–movie rating, enriched with content features about the movie.

Shape: ~32 million rows × 30+ columns (depends on available metadata)

| Category                                           | Column                 | Description                                               |
| -------------------------------------------------- | ---------------------- | --------------------------------------------------------- |
| **User–Item Interaction (Collaborative Features)** | `userId`               | Unique identifier for each user                           |
|                                                    | `movieId`              | Unique identifier for each movie (links MovieLens ↔ IMDb) |
|                                                    | `rating`               | User rating (0.5 – 5.0 scale)                             |
|                                                    | `timestamp`            | Datetime when rating was made                             |
|                                                    | `rating_year`          | Year of rating                                            |
|                                                    | `rating_month`         | Month of rating                                           |
|                                                    | `rating_dayofweek`     | Day of week (0 = Monday)                                  |
|                                                    | `rating_hour`          | Hour of rating (0–23)                                     |
| **Movie Metadata (Content Features)**              | `title`                | Movie title                                               |
|                                                    | `year`                 | Movie release year (from MovieLens)                       |
|                                                    | `genres_list`          | List of genres (e.g. `['Action','Adventure']`)            |
|                                                    | `rating_count`         | Number of user ratings for this movie                     |
|                                                    | `rating_mean`          | Average user rating for this movie                        |
|                                                    | `imdb_startYear`       | Release year (from IMDb)                                  |
|                                                    | `imdb_runtimeMinutes`  | Runtime in minutes                                        |
|                                                    | `imdb_genres`          | Genres from IMDb (string format)                          |
|                                                    | `imdb_directors_names` | List of directors’ names                                  |
|                                                    | `imdb_writers_names`   | List of writers’ names                                    |
|                                                    | `imdb_top_cast_names`  | Top 10 cast members (actors/actresses)                    |
| **Linking & Matching Info**                        | `tconst`               | IMDb movie identifier (`tt######`)                        |
|                                                    | `match_source`         | How movie was linked (`links.csv`, etc.)                  |
|                                                    | `match_score`          | Matching confidence (100 for exact links)                 |

🎯 Intended Use

This dataset is meant for hybrid recommender systems that combine:
- Collaborative filtering signals (user–movie ratings)
- Content-based features (movie genres, directors, cast, runtime, etc.)

⚙️ How to Load
Pandas
```py
import pandas as pd
hybrid = pd.read_parquet("cleaned_output/hybrid_ratings_movies.parquet")
print(hybrid.shape)
hybrid.head()
```

PySpark
```py
from pyspark.sql import SparkSession
spark = SparkSession.builder.appName("HybridData").getOrCreate()
hybrid = spark.read.parquet("cleaned_output/hybrid_ratings_movies.parquet")
hybrid.printSchema()
```

- `merged_movie_metadata_with_names.parquet` – merged MovieLens & IMDb metadata
Each row represents one movie.
Shape: 87 585 rows × 28 columns

- `processed_ratings.parquet` – user–movie rating interactions
User–movie interaction data (MovieLens 32M).
Each row represents one user rating.
Shape: 32 000 204 rows × 8 columns