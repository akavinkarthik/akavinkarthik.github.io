# A Two-Stage, Time-Aware Hybrid System for Movie Recommendation

🚧 CHANGE IF NEEDED 🚧

This project proposes a two-stage, time-aware hybrid recommender system designed to address common challenges in movie recommendation, such as the cold start problem and data sparsity. By leveraging the MovieLens-32M and IMDb datasets, the system first generates potential movie candidates through a combination of matrix completion, session-based GRU, and GNN propagation with temporal weighting. In the second stage, these candidates are re-ranked using a Neural Matrix Factorization (NeuMF) model to produce a final list of top-N suggestions. The ultimate goal is to enhance the user experience by providing more accurate and personalized movie recommendations that adapt to a user's evolving tastes.

# Pre-requisites
- Python 3.12

# How to Run
The main code pipeline to execute is `main.py`. 

0. (Recommended) Make a virtual environment:
```bash
python -m venv venv
```

1. Install required libraries/dependencies
```bash
pip install -r requirements.txt
```

2. Download train-test split data
[Download from Google Drive](https://drive.google.com/drive/folders/1M43_FJGeb_XhqQzpxeLr1cmhoit7beT4?usp=sharing)

2a. Location of train-test split data
The default location is in `data/`, however it can be changed in `main.py`.

3. Run main code pipeline
```bash
python main.py
```


## 🧩 Train / Validation / Test Splits (80 / 10 / 10)

👉 [Download from Google Drive](https://drive.google.com/drive/folders/1M43_FJGeb_XhqQzpxeLr1cmhoit7beT4?usp=sharing)

Description:
These files contain the 80 / 10 / 10 temporal splits of the merged hybrid dataset
hybrid_ratings_movies.parquet
.
Each split contains user–movie interactions enriched with metadata features.
All systems — Spark ALS (collaborative baseline) and the Hybrid recommender — should use the same splits to ensure fair comparison.

📂 Split Files

| File                            | Description                                                          |
| ------------------------------- | -------------------------------------------------------------------- |
| `train.parquet`                 | 80 % of interactions (earliest timestamps) — used for model training |
| `validation.parquet`            | 10 % (middle timestamps) — used for hyper-parameter tuning           |
| `test.parquet`                  | 10 % (most recent timestamps) — used for final evaluation            |

⚙️ How the Splits Were Created

- Split method: Temporal quantile split based on the timestamp column
- Cut-offs: 80th and 90th timestamp quantiles → 80 % / 10 % / 10 % split
- Script used: make_splits_temporal.py
- Consistency: All teammates should use these exact files; do not re-split locally.

🚀 How to Load
Python / Pandas
```py
import pandas as pd
train = pd.read_parquet("output_data/train.parquet")
val   = pd.read_parquet("output_data/validation.parquet")
test  = pd.read_parquet("output_data/test.parquet")

print(train.shape, val.shape, test.shape)
```

PySpark
```py
from pyspark.sql import SparkSession
spark = SparkSession.builder.appName("HybridSplits").getOrCreate()

train = spark.read.parquet("output_data/train.parquet")
val   = spark.read.parquet("output_data/validation.parquet")
test  = spark.read.parquet("output_data/test.parquet")

train.printSchema()
```

## 📂 Cleaned Datasets

The cleaned MovieLens + IMDb data used for this project are available here:

👉 [Download from Google Drive](https://drive.google.com/drive/folders/1M43_FJGeb_XhqQzpxeLr1cmhoit7beT4?usp=sharing)

Files:
📦 hybrid_ratings_movies.parquet
Description:
This file merges the MovieLens 32M ratings dataset (processed_ratings.parquet) with rich IMDb movie metadata (merged_movie_metadata_with_names.parquet) to create a single dataset for hybrid recommender systems.

Each row represents one user–movie interaction, enriched with content-based movie features.

Shape: ~32 million rows × 13 columns
(Depending on your sampling or filtering)

| Category                                | Column                 | Description                                                            |
| --------------------------------------- | ---------------------- | ---------------------------------------------------------------------- |
| **User–Item Interaction**               | `userId`               | Unique user identifier                                                 |
|                                         | `movieId`              | Unique movie identifier (links MovieLens ↔ IMDb)                       |
|                                         | `rating`               | Explicit user rating (0.5–5.0 scale)                                   |
|                                         | `timestamp`            | Datetime when the rating was made                                      |
| **Movie Attributes (Content Features)** | `genres_list`          | List of genres (e.g. `['Action', 'Sci-Fi']`)                           |
|                                         | `year`                 | Original release year from MovieLens title                             |
|                                         | `rating_count`         | Number of user ratings for this movie (popularity measure)             |
|                                         | `rating_mean`          | Average rating for this movie (quality indicator)                      |
|                                         | `movie_age`            | Age of the movie at dataset creation (`current_year - imdb_startYear`) |
|                                         | `imdb_runtimeMinutes`  | Runtime in minutes (converted to numeric)                              |
|                                         | `imdb_directors_names` | List of directors’ names                                               |
|                                         | `imdb_top_cast_names`  | Top 10 cast members (actors/actresses)                                 |
|                                         | `imdb_writers_names`   | List of writers’ names                                                 |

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