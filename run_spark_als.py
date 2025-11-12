# run_spark_als_eval_all_metrics.py
# Modified from original run_spark_als.py (user provided). :contentReference[oaicite:1]{index=1}
from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql.functions import from_unixtime
import itertools
from pyspark.sql.window import Window
from pyspark.sql import functions as F
from pyspark.sql.functions import col, expr
import argparse
import math

def load_data(spark, folder="output_data_spark_compat"):
    """
    Read train/val/test Parquet. If files include `timestamp_ms` (int64, epoch ms),
    create a Spark `timestamp` column from it. If `timestamp` already exists, try to cast it.
    """
    train = spark.read.parquet(f"{folder}/train.parquet")
    val   = spark.read.parquet(f"{folder}/validation.parquet")
    test  = spark.read.parquet(f"{folder}/test.parquet")

    def ensure_ts(df):
        cols = df.columns
        if "timestamp_ms" in cols:
            # timestamp_ms is epoch milliseconds (int)
            # convert to seconds and cast to timestamp
            return df.withColumn("timestamp", from_unixtime(col("timestamp_ms") / 1000).cast("timestamp"))
        elif "timestamp" in cols:
            # ensure timestamp column is of timestamp type (try cast)
            return df.withColumn("timestamp", col("timestamp").cast("timestamp"))
        else:
            # no timestamp available; return dataframe unchanged
            return df

    train = ensure_ts(train)
    val = ensure_ts(val)
    test = ensure_ts(test)

    return train, val, test


def cast_types(df):
    return df.withColumn("userId", col("userId").cast("int")) \
             .withColumn("movieId", col("movieId").cast("int")) \
             .withColumn("rating", col("rating").cast("float"))

def evaluate_rmse(model, df, label_col="rating"):
    preds = model.transform(df).na.drop()
    evaluator = RegressionEvaluator(metricName="rmse", labelCol=label_col, predictionCol="prediction")
    return evaluator.evaluate(preds), preds.count()


def precision_recall_f1_at_k(model, test_df, train_df, k=10, relevance_threshold=4.0, sample_users=None):
    """
    Compute Precision@K, Recall@K, F1@K averaged over users.
    - relevance_threshold: rating >= threshold considered relevant
    - only evaluates users present in both train and test (so ALS can recommend)
    - sample_users: optional integer to limit number of users evaluated
    Returns: (avg_precision, avg_recall, avg_f1, n_users)
    """
    # users present in both
    test_users = test_df.select("userId").distinct()
    train_users = train_df.select("userId").distinct()
    users_common = test_users.join(train_users, on="userId", how="inner")

    if sample_users:
        users_common = users_common.limit(sample_users)

    # recommendations for users
    recs = model.recommendForUserSubset(users_common, k)
    # explode with positions (pos is 0-based)
    recs_exp = recs.selectExpr("userId", "posexplode(recommendations) as (pos, rec)") \
                   .selectExpr("userId", "pos", "rec.movieId as movieId")
    # rec rank (1-based)
    recs_exp = recs_exp.withColumn("rank", col("pos") + F.lit(1))

    # relevant items in test
    test_pos = test_df.filter(col("rating") >= relevance_threshold).select("userId", "movieId").distinct()

    # hits: recommended & relevant
    hits = recs_exp.join(test_pos, on=["userId", "movieId"], how="inner") \
                   .groupBy("userId").agg(F.count("*").alias("hits"))

    # recommended count per user (may be <= k)
    rec_counts = recs_exp.groupBy("userId").agg(F.count("*").alias("rec_count"))

    # relevant count per user in test (denominator for recall)
    relevant_counts = test_pos.groupBy("userId").agg(F.count("*").alias("relevant_count"))

    # join to compute precision and recall per user
    per_user = rec_counts.join(hits, on="userId", how="left").na.fill(0) \
                         .join(relevant_counts, on="userId", how="left").na.fill(0)

    # avoid division by zero
    per_user = per_user.withColumn("precision", F.when(col("rec_count") > 0, col("hits") / col("rec_count")).otherwise(F.lit(0.0)))
    per_user = per_user.withColumn("recall", F.when(col("relevant_count") > 0, col("hits") / col("relevant_count")).otherwise(F.lit(0.0)))
    per_user = per_user.withColumn("f1", F.when((col("precision") + col("recall")) > 0,
                                               2 * col("precision") * col("recall") / (col("precision") + col("recall"))).otherwise(F.lit(0.0)))

    # average metrics
    agg = per_user.agg(F.avg("precision").alias("avg_precision"),
                       F.avg("recall").alias("avg_recall"),
                       F.avg("f1").alias("avg_f1"),
                       F.count("userId").alias("n_users")).collect()[0]

    return float(agg["avg_precision"] or 0.0), float(agg["avg_recall"] or 0.0), float(agg["avg_f1"] or 0.0), int(agg["n_users"] or 0)


def time_aware_ndcg_at_k(model, test_df, train_df, k=10, decay_lambda=0.01, sample_users=None):
    """
    Compute Time-aware NDCG@K.
    See previous docstring for details.
    """
    # users common to train and test
    test_users = test_df.select("userId").distinct()
    train_users = train_df.select("userId").distinct()
    users_common = test_users.join(train_users, on="userId", how="inner")

    if sample_users:
        users_common = users_common.limit(sample_users)

    # recommendations for users
    recs = model.recommendForUserSubset(users_common, k)
    recs_exp = recs.selectExpr("userId", "posexplode(recommendations) as (pos, rec)") \
                   .selectExpr("userId", "pos", "rec.movieId as movieId")
    recs_exp = recs_exp.withColumn("rank", col("pos") + F.lit(1))

    # prepare test relevance + timestamp by user-item
    test_rel = test_df.select("userId", "movieId", "rating", "timestamp")

    # compute latest timestamp per user in test (for recency baseline)
    user_latest_ts = test_rel.groupBy("userId").agg(F.max("timestamp").alias("latest_ts"))

    # join recs with test_rel (left join — items not in test will have nulls -> rel 0)
    recs_with_rel = recs_exp.join(test_rel, on=["userId", "movieId"], how="left") \
                            .join(user_latest_ts, on="userId", how="left")

    # compute delta days and time weight
    recs_with_rel = recs_with_rel.withColumn(
        "delta_days",
        F.when(F.col("timestamp").isNotNull() & F.col("latest_ts").isNotNull(),
               F.datediff(F.col("latest_ts"), F.col("timestamp"))).otherwise(F.lit(0))
    )

    recs_with_rel = recs_with_rel.withColumn(
        "time_weight",
        F.exp(-F.lit(decay_lambda) * F.col("delta_days"))
    )

    # treat missing rating as 0 relevance
    recs_with_rel = recs_with_rel.withColumn("rating_f", F.when(F.col("rating").isNotNull(), F.col("rating")).otherwise(F.lit(0.0)))

    # weighted relevance
    recs_with_rel = recs_with_rel.withColumn("weighted_rel", F.col("rating_f") * F.col("time_weight"))

    # compute DCG per user
    recs_with_rel = recs_with_rel.withColumn("dcg_term", F.col("weighted_rel") / (F.log(F.col("rank") + F.lit(1.0)) / F.log(F.lit(2.0))))
    dcg_per_user = recs_with_rel.groupBy("userId").agg(F.sum("dcg_term").alias("dcg"))

    # compute IDCG per user: ideal ranking is user's test items sorted by weighted_rel descending
    test_with_user_weight = test_rel.join(user_latest_ts, on="userId", how="left") \
        .withColumn("delta_days", F.when(F.col("timestamp").isNotNull() & F.col("latest_ts").isNotNull(),
                                         F.datediff(F.col("latest_ts"), F.col("timestamp"))).otherwise(F.lit(0))) \
        .withColumn("time_weight", F.exp(-F.lit(decay_lambda) * F.col("delta_days"))) \
        .withColumn("rating_f", F.when(F.col("rating").isNotNull(), F.col("rating")).otherwise(F.lit(0.0))) \
        .withColumn("weighted_rel", F.col("rating_f") * F.col("time_weight"))

    # Rank test items per user by weighted_rel descending and compute ideal DCG terms
    user_window = Window.partitionBy("userId").orderBy(F.col("weighted_rel").desc())
    test_ranked = test_with_user_weight.select("userId", "movieId", "weighted_rel") \
        .withColumn("pos", F.row_number().over(user_window) - 1) \
        .filter(F.col("pos") < k) \
        .withColumn("rank", F.col("pos") + F.lit(1)) \
        .withColumn("idcg_term", F.col("weighted_rel") / (F.log(F.col("rank") + F.lit(1.0)) / F.log(F.lit(2.0))))

    idcg_per_user = test_ranked.groupBy("userId").agg(F.sum("idcg_term").alias("idcg"))

    # combine dcg and idcg; compute ndcg per user
    ndcg = dcg_per_user.join(idcg_per_user, on="userId", how="left").na.fill(0.0) \
        .withColumn("ndcg", F.when(F.col("idcg") > 0, F.col("dcg") / F.col("idcg")).otherwise(F.lit(0.0)))

    # average ndcg and number of users
    agg = ndcg.agg(F.avg("ndcg").alias("avg_ndcg"), F.count("userId").alias("n_users")).collect()[0]
    return float(agg["avg_ndcg"] or 0.0), int(agg["n_users"] or 0)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_folder", type=str, default="output_data_spark_compat", help="folder containing train/validation/test parquet files")
    parser.add_argument("--driver_memory", type=str, default="12g", help="Spark driver memory")
    parser.add_argument("--topk", type=int, default=10, help="K for Precision@K / Recall@K / F1@K / NDCG@K")
    parser.add_argument("--sample_eval_users", type=int, default=2000, help="sample number of users to evaluate ranking metrics (None means all common users)")
    parser.add_argument("--decay_lambda", type=float, default=0.01, help="decay lambda for time-aware weighting in NDCG (higher -> stronger recency bias)")
    args = parser.parse_args()

    spark = SparkSession.builder \
        .appName("ALS-Baseline-EvalAll") \
        .config("spark.driver.memory", args.driver_memory) \
        .getOrCreate()

    train, val, test = load_data(spark, args.data_folder)
    print("Loaded splits:", train.count(), val.count(), test.count())

    # cast types
    train = cast_types(train)
    val = cast_types(val)
    test = cast_types(test)

    # Optional: cache to speed up repeated access (careful with RAM)
    train.cache()
    val.cache()
    test.cache()

    # Simple grid (expand as needed)
    ranks = [16, 32]
    regs = [0.05, 0.1]
    iters = [10]

    best_rmse = float("inf")
    best_model = None
    best_params = None

    for rank, reg, it in itertools.product(ranks, regs, iters):
        print(f"Training ALS rank={rank}, reg={reg}, iter={it}")
        als = ALS(userCol="userId", itemCol="movieId", ratingCol="rating",
                  rank=rank, regParam=reg, maxIter=it,
                  coldStartStrategy="drop", nonnegative=True, implicitPrefs=False)
        model = als.fit(train)
        val_rmse, val_count = evaluate_rmse(model, val)
        print(f"Validation RMSE: {val_rmse:.4f} (predictions used: {val_count})")
        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_model = model
            best_params = (rank, reg, it)

    print("Best params:", best_params, "val RMSE:", best_rmse)

    # Evaluate best model on test set (RMSE)
    test_rmse, test_pred_count = evaluate_rmse(best_model, test)
    print(f"Test RMSE: {test_rmse:.4f} (predictions used: {test_pred_count})")

    # Compute Precision/Recall/F1@K
    print("Computing Precision/Recall/F1@K (this may be slow on large user sets)...")
    prec_k, rec_k, f1_k, n_users_pr = precision_recall_f1_at_k(best_model, test, train, k=args.topk, sample_users=args.sample_eval_users)
    print(f"Precision@{args.topk}: {prec_k:.4f}")
    print(f"Recall@{args.topk}:    {rec_k:.4f}")
    print(f"F1@{args.topk}:        {f1_k:.4f} (avg over {n_users_pr} users)")

    # Compute time-aware NDCG@K
    print("Computing Time-aware NDCG@K...")
    ndcg_k, n_users_ndcg = time_aware_ndcg_at_k(best_model, test, train, k=args.topk, decay_lambda=args.decay_lambda, sample_users=args.sample_eval_users)
    print(f"Time-aware NDCG@{args.topk}: {ndcg_k:.4f} (avg over {n_users_ndcg} users)")

    # --- Persist metrics to a log file ---
    import json
    from datetime import datetime

    metrics = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "data_folder": args.data_folder,
        "best_params": best_params,
        "val_rmse": best_rmse,
        "test_rmse": test_rmse,
        "test_pred_count": test_pred_count,
        "precision_at_k": prec_k,
        "recall_at_k": rec_k,
        "f1_at_k": f1_k,
        "precision_eval_users": n_users_pr,
        "ndcg_at_k": ndcg_k,
        "ndcg_eval_users": n_users_ndcg,
        "sample_eval_users_arg": args.sample_eval_users,
        "topk": args.topk,
        "decay_lambda": args.decay_lambda
    }

    # write human-readable line + JSON for easy parsing later
    metrics_file = "als_metrics.txt"
    with open(metrics_file, "a", encoding="utf-8") as f:
        f.write("==== Experiment ====\n")
        f.write(f"Recorded at: {metrics['timestamp']}\n")
        f.write(f"Data folder: {metrics['data_folder']}\n")
        f.write(f"Best params (rank, reg, iters): {metrics['best_params']}\n")
        f.write(f"Validation RMSE (best): {metrics['val_rmse']}\n")
        f.write(f"Test RMSE: {metrics['test_rmse']} (predictions used: {metrics['test_pred_count']})\n")
        f.write(f"Precision@{metrics['topk']}: {metrics['precision_at_k']} (avg over {metrics['precision_eval_users']} users)\n")
        f.write(f"Recall@{metrics['topk']}: {metrics['recall_at_k']}\n")
        f.write(f"F1@{metrics['topk']}: {metrics['f1_at_k']}\n")
        f.write(f"Time-aware NDCG@{metrics['topk']}: {metrics['ndcg_at_k']} (avg over {metrics['ndcg_eval_users']} users; decay_lambda={metrics['decay_lambda']})\n")
        f.write("\nJSON:\n")
        f.write(json.dumps(metrics) + "\n")
        f.write("\n")
    print(f"Saved metrics to {metrics_file}")

    spark.stop()
