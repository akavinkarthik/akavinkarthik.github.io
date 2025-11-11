# A Two-Stage, Time-Aware Hybrid System for Movie Recommendation

🚧 CHANGE IF NEEDED 🚧

This project proposes a two-stage, time-aware hybrid recommender system designed to address common challenges in movie recommendation, such as the cold start problem and data sparsity. By leveraging the MovieLens-32M and IMDb datasets, the system first generates potential movie candidates through a combination of matrix completion, session-based GRU, and GNN propagation with temporal weighting. In the second stage, these candidates are re-ranked using a Neural Matrix Factorization (NeuMF) model to produce a final list of top-N suggestions. The ultimate goal is to enhance the user experience by providing more accurate and personalized movie recommendations that adapt to a user's evolving tastes.

## 📂 Cleaned Datasets

The cleaned MovieLens + IMDb data used for this project are available here:

👉 [Download from Google Drive](https://drive.google.com/drive/folders/1M43_FJGeb_XhqQzpxeLr1cmhoit7beT4?usp=sharing)

Files:
- `merged_movie_metadata_with_names.parquet` – merged MovieLens & IMDb metadata
Each row represents one movie.

Shape: 87 585 rows × 28 columns
| Column                 | Description                                                        |       |       |
| ---------------------- | ------------------------------------------------------------------ | ----- | ----- |
| `movieId`              | Unique MovieLens movie identifier                                  |       |       |
| `title`                | Original MovieLens title (may include year)                        |       |       |
| `genres`               | Original genre string from MovieLens (`Action                      | Drama | ...`) |
| `genres_list`          | Parsed list of genres                                              |       |       |
| `year`                 | Year extracted from `title`                                        |       |       |
| `clean_title`          | Lower-cased title with punctuation and year removed (for matching) |       |       |
| `rating_count`         | Number of user ratings for this movie                              |       |       |
| `rating_mean`          | Average user rating                                                |       |       |
| `tags`                 | List of unique user-generated tags (if any)                        |       |       |
| `tconst`               | IMDb movie identifier (e.g. `tt0111161`)                           |       |       |
| `match_score`          | Confidence score for link to IMDb (100 for `links.csv` mapping)    |       |       |
| `match_source`         | How the match was found (`links`, etc.)                            |       |       |
| `imdb_tconst`          | Duplicate of `tconst` from IMDb data                               |       |       |
| `imdb_titleType`       | IMDb title type (usually `movie`)                                  |       |       |
| `imdb_primaryTitle`    | IMDb canonical title                                               |       |       |
| `imdb_originalTitle`   | Original-language title                                            |       |       |
| `imdb_isAdult`         | 0 = non-adult (filtered)                                           |       |       |
| `imdb_startYear`       | Release year from IMDb                                             |       |       |
| `imdb_endYear`         | End year (if series; mostly null)                                  |       |       |
| `imdb_runtimeMinutes`  | Runtime in minutes                                                 |       |       |
| `imdb_genres`          | IMDb-reported genres                                               |       |       |
| `imdb_clean_title`     | IMDb title normalized for matching                                 |       |       |
| `imdb_directors`       | Raw IMDb director IDs (`nconst`)                                   |       |       |
| `imdb_writers`         | Raw IMDb writer IDs (`nconst`)                                     |       |       |
| `imdb_top_cast`        | Raw IMDb top cast IDs (list of `nconst`)                           |       |       |
| `imdb_directors_names` | Human-readable director names                                      |       |       |
| `imdb_writers_names`   | Human-readable writer names                                        |       |       |
| `imdb_top_cast_names`  | Human-readable top cast names (up to 10 actors)                    |       |       |

- `processed_ratings.parquet` – user–movie rating interactions
User–movie interaction data (MovieLens 32M).
Each row represents one user rating.

Shape: 32 000 204 rows × 8 columns
| Column             | Description                                                                   |
| ------------------ | ----------------------------------------------------------------------------- |
| `userId`           | Unique user identifier                                                        |
| `movieId`          | Unique movie identifier (links to `merged_movie_metadata_with_names.parquet`) |
| `rating`           | User rating (0.5 – 5.0 scale)                                                 |
| `timestamp`        | Datetime of the rating                                                        |
| `rating_year`      | Year extracted from `timestamp`                                               |
| `rating_month`     | Month extracted from `timestamp`                                              |
| `rating_dayofweek` | Day of week (0 = Monday)                                                      |
| `rating_hour`      | Hour of day (0 – 23)                                                          |
