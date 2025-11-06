# Resources
All these should be in Python. Links to github repos. Should be plug and play. Combine these in implementation.

#### Note:
These are NOT tested if they work, it just says they work.

# Matrix Completion
https://github.com/NicolasHug/Surprise

- very simple to run, runs on MovieLens dataset


# Session-based GRU
https://github.com/hidasib/GRU4Rec_PyTorch_Official
https://github.com/hidasib/GRU4Rec_Tensorflow_Official

- one is pytorch one is tensorflow


# GNN propagation with temporal weighting
https://github.com/benedekrozemberczki/pytorch_geometric_temporal


# Neural Collaborative Filtering
https://github.com/hexiangnan/neural_collaborative_filtering

- docker support
- quite outdated (2018)
- need to add our features ourselves by changing the codebase, more effort

https://github.com/oyounis19/NCF-Recommender-System

- the whole system actually, so need to be careful not to just copy all
- adjusted NCF, use additional features we need
- add the features with a few tweaks, less effort I believe

# Recommender System Baseline

## from Google

https://github.com/dhk3136/spark-als-recommender

Pros
- Already Spark-based: you don’t need to rework non-Spark code.
- Clean, focused project (less extra overhead).
- Good starting point / baseline implementation, especially to adapt to your environment.

Cons / risks for your scale
- Not optimized for 25M; likely missing partitioning strategies, memory tuning, shuffles, etc.
- May not include full evaluation metrics (ranking metrics, top-K) or rigorous train/val/test splits.
- Probably limited error handling, logging, etc.

https://github.com/mickeykedia/Matrix-Factorization-ALS

Pros
- Flexibility: you can try lightweight implementation first, then scale up to Spark version.
- The presence of `run_jobs.sh` hints at some automated orchestration you could leverage.
- Probably better balance between demonstration and real-code than purely toy repo.

Cons / risks for your scale
- The Spark implementation might still be minimal; might require tuning for 25M.
- The non-Spark parts may not scale at all; if you accidentally pick those you may hit memory/time blowups.
- Documentation may not explicitly show how it handles very large datasets, partitioning, caching, etc.

## from GPT search with prior prompt
[joshlingy/Movie-Recommendation-Engine-in-Apache-Spark](https://github.com/joshlingy/Movie-Recommendation-Engine-in-Apache-Spark?utm_source=chatgpt.com) — a deeper notebook with data exploration, preprocessing, ALS training and evaluation on MovieLens. Good learning repo. 
GitHub

Pros:
- Very easy to follow. The notebook structure lets you step through logic and see outputs inline.
- Good as a learning or prototype baseline.

Cons:
- Might not be optimized for memory / performance with 25M.
- You’ll need to scale / refactor if you want to run it in production or for benchmarking large scale.

[Suriya-18/Movie-Recommendation-System-using-Apache-Spark](https://github.com/Suriya-18/Movie-Recommendation-System-using-Apache-Spark) — includes ETL, collaborative filtering, and an example of deploying an ALS model (claims to use a larger dataset ~25M ratings). Good if you want to scale.
Pros:
- More “production minded” scaffolding (Flask API) out of the box, which you can reuse.
- Already targeted at handling large datasets — you may find more of the scaling requisite already in place.

Cons:
- Possibly more complexity / more “moving parts” (API, integration code) which might make it heavier to adapt just for benchmarking.

