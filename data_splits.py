# make_splits_temporal.py
import pandas as pd
from pathlib import Path

# CHANGE PATH AS NEEDDED
DATA = Path("./Data/cleaned_output/hybrid_ratings_movies.parquet")   # input hybrid file
OUT = Path("output_data")                                     # output folder for splits
OUT.mkdir(exist_ok=True, parents=True)

df = pd.read_parquet(DATA)
df['timestamp'] = pd.to_datetime(df['timestamp'])

# compute 80% and 90% time cutoffs
t80 = df['timestamp'].quantile(0.80)
t90 = df['timestamp'].quantile(0.90)
print("Temporal cutoffs:", t80, t90)

train = df[df['timestamp'] <= t80].copy()
val   = df[(df['timestamp'] > t80) & (df['timestamp'] <= t90)].copy()
test  = df[df['timestamp'] > t90].copy()

print("rows:", len(train), len(val), len(test))

# Save splits: parquet (preferred) + compressed CSV (optional)
for d, name in [(train, "train"), (val, "validation"), (test, "test")]:
    # keep a consistent column order (ratings first)
    cols = ['userId','movieId','rating','timestamp'] + [c for c in d.columns if c not in {'userId','movieId','rating','timestamp'}]
    d = d[cols]
    d.to_parquet(OUT / f"{name}.parquet", index=False, engine='pyarrow')
    #d.to_csv(OUT / f"{name}.csv.gz", index=False, compression='gzip')
    print(f"Saved {name}: rows={len(d):,}, users={d['userId'].nunique():,}, movies={d['movieId'].nunique():,}")

# Basic integrity checks
print("Users in test but not in train:", len(set(test['userId']) - set(train['userId'])))
print("Movies in test but not in train:", len(set(test['movieId']) - set(train['movieId'])))

print("Saved splits to", OUT)
