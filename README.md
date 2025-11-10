# A Two-Stage, Time-Aware Hybrid System for Movie Recommendation

🚧 CHANGE IF NEEDED 🚧

This project proposes a two-stage, time-aware hybrid recommender system designed to address common challenges in movie recommendation, such as the cold start problem and data sparsity. By leveraging the MovieLens-32M and IMDb datasets, the system first generates potential movie candidates through a combination of matrix completion, session-based GRU, and GNN propagation with temporal weighting. In the second stage, these candidates are re-ranked using a Neural Matrix Factorization (NeuMF) model to produce a final list of top-N suggestions. The ultimate goal is to enhance the user experience by providing more accurate and personalized movie recommendations that adapt to a user's evolving tastes.

## 📂 Cleaned Datasets

The cleaned MovieLens + IMDb data used for this project are available here:

👉 [Download from Google Drive](https://drive.google.com/drive/folders/1M43_FJGeb_XhqQzpxeLr1cmhoit7beT4?usp=sharing)

Files:
- `merged_movie_metadata_with_names.parquet` – merged MovieLens & IMDb metadata
- `processed_ratings.parquet` – user–movie rating interactions
