import pandas as pd
import time
import gc
import sys
from pathlib import Path

# Suppress warnings during import
import warnings
warnings.filterwarnings('ignore')

import matrix_completion as mc
from data_loader import load_large_dataset, LargeDatasetLoader

# Optional modules (loaded on demand)
HAVE_GRU = False
try:
    import session_gru as sgru
    HAVE_GRU = True
except Exception:
    pass


def main():
    """
    Movie Recommender Pipeline - Three-stage candidate generation.
    
    DEMO_MODE (default):
    - Uses first 100K rows only to avoid OOM crashes
    - Completes in ~60 seconds
    
    Production mode (DEMO_MODE = False):
    - Requires 20+ GB RAM for full 1.37GB dataset
    - All three models (SVD, GRU, T-GNN) run on complete dataset
    """
    
    # Configuration
    TRAIN_FILE = "data/train.parquet"
    DEMO_MODE = True  # Set to False for full dataset
    
    # *** EDIT THESE TO MATCH YOUR DATA ***
    USER_COL = 'userId'
    ITEM_COL = 'movieId'
    RATING_COL = 'rating'
    N_CANDIDATES = 100
    
    # --- STEP 1: Load and Validate Data ---
    print(f"\n[Main] Loading training data from {TRAIN_FILE}...")
    
    loader = LargeDatasetLoader(chunk_size=100000)
    info = loader.get_data_info(TRAIN_FILE)
    print(f"[Main] File: {info['file_size_gb']:.2f} GB, {info['total_rows']:,} rows, {len(info['columns'])} columns")
    
    # Validate file exists
    if not Path(TRAIN_FILE).exists():
        print(f"ERROR: {TRAIN_FILE} not found!")
        return
    
    # Load first chunk for validation
    chunks_iter = load_large_dataset(TRAIN_FILE, method='chunked', chunk_size=100000)
    first_chunk = next(chunks_iter, None)
    
    if first_chunk is None:
        print("ERROR: No data in file!")
        return
    
    print(f"[Main] Loaded first chunk: {len(first_chunk):,} rows")
    
    # Validate required columns
    required_cols = [USER_COL, ITEM_COL, RATING_COL]
    missing = [c for c in required_cols if c not in first_chunk.columns]
    if missing:
        print(f"ERROR: Missing columns: {missing}")
        print(f"Available columns: {first_chunk.columns.tolist()}")
        return
    
    print("[Main] ✓ Data validated")

    # --- STEP 2: Select Training Data ---
    if DEMO_MODE:
        print("[Main] DEMO MODE: Using first chunk only")
        df_train = first_chunk.copy()
    else:
        print("[Main] Loading full dataset...")
        try:
            from data_loader import concatenate_chunks
            chunks_full = load_large_dataset(TRAIN_FILE, method='chunked', chunk_size=50000)
            df_train = concatenate_chunks(chunks_full)
            gc.collect()
        except Exception as e:
            print(f"[Main] Failed to load full dataset: {e}")
            print("[Main] Falling back to first chunk")
            df_train = first_chunk.copy()
    
    print(f"[Main] Training data: {len(df_train):,} rows")

    # --- STEP 3: Train Models ---
    print("\n--- STAGE 1: Candidate Generation ---")
    
    svd_model = None
    svd_trainset = None
    gru_state = None
    tgnn_model = None
    
    # 3a. SVD (Matrix Completion)
    try:
        print("[Main] Training SVD (Matrix Completion)...")
        svd_model, svd_trainset = mc.train_svd_model(df_train, USER_COL, ITEM_COL, RATING_COL)
        print("[Main] SVD training complete")
    except Exception as e:
        print(f"[Main] SVD failed: {e}")

    # 3b. GRU (Session-based)
    if HAVE_GRU and ("timestamp" in first_chunk.columns):
        try:
            print("[Main] Training GRU (Session-based)...")
            gru_epochs = 1 if DEMO_MODE else 3
            start = time.time()
            gru_state = sgru.train_gru_model(
                df_train,
                user_col=USER_COL, item_col=ITEM_COL, time_col="timestamp",
                max_len=50, emb_dim=64, hidden_dim=128, batch_size=256,
                epochs=gru_epochs, lr=1e-3, device="cpu"
            )
            elapsed = time.time() - start
            print(f"[Main] ✓ GRU training complete ({elapsed:.1f}s)")
        except Exception as e:
            print(f"[Main] ✗ GRU failed: {e}")
    else:
        reason = "module not available" if not HAVE_GRU else "'timestamp' column missing"
        print(f"[Main] ⊘ GRU skipped: {reason}")

    # 3c. T-GNN (Temporal Graph)
    try:
        import tgnn
        print("[Main] Training T-GNN (Temporal Graph)...")
        tgnn_model = tgnn.train_tgnn_model(
            df_train, user_col=USER_COL, item_col=ITEM_COL, rating_col=RATING_COL,
            demo_mode=DEMO_MODE
        )
        print("[Main] ✓ T-GNN training complete")
        HAVE_TGNN = True
    except ImportError:
        print("[Main] ⊘ T-GNN skipped: dependencies not installed")
    except Exception as e:
        print(f"[Main] ✗ T-GNN failed: {e}")

    # --- STEP 4: Generate Candidate Recommendations ---
    print("\n--- STAGE 2: Candidate Recommendations ---")
    
    test_user = first_chunk[USER_COL].iloc[0]
    print(f"[Main] Test User: {test_user}")
    
    # SVD candidates
    if svd_model is not None:
        print(f"\n[Main] SVD Top 10 Candidates:")
        try:
            svd_candidates = mc.get_top_n_candidates(svd_model, svd_trainset, test_user, n=N_CANDIDATES)
            if svd_candidates:
                for i, (item_id, rating) in enumerate(svd_candidates[:10], 1):
                    print(f"  {i:2d}. Item {item_id:6d}: {rating:.2f}")
        except Exception as e:
            print(f"  Error: {e}")
    
    # GRU candidates
    if gru_state is not None:
        print(f"\n[Main] GRU Top 10 Candidates:")
        try:
            seen = set(df_train.loc[df_train[USER_COL] == test_user, ITEM_COL].astype(int).tolist())
            gru_candidates = sgru.get_top_n_candidates(
                gru_state, raw_user_id=int(test_user),
                seen_items_train=seen, n=N_CANDIDATES
            )
            for i, (item_id, score) in enumerate(gru_candidates[:10], 1):
                print(f"  {i:2d}. Item {item_id:6d}: {score:.3f}")
        except Exception as e:
            print(f"  Error: {e}")
    
    # T-GNN candidates
    if tgnn_model is not None and HAVE_TGNN:
        print(f"\n[Main] T-GNN Top 10 Candidates:")
        try:
            import tgnn
            tgnn_candidates = tgnn.get_top_n_candidates(tgnn_model, test_user, n=N_CANDIDATES)
            if tgnn_candidates:
                for i, (item_id, score) in enumerate(tgnn_candidates[:10], 1):
                    print(f"  {i:2d}. Item {item_id:6d}: {score:.3f}")
        except Exception as e:
            print(f"  Error: {e}")
    
    # --- STAGE 3: Aggregate Candidates (Future) ---
    # print("\n--- STAGE 3: Candidate Aggregation ---")
    # if svd_candidates or gru_candidates or tgnn_candidates:
    #     combined = set()
    #     if svd_candidates:
    #         combined.update(c[0] for c in svd_candidates)
    #     if gru_candidates:
    #         combined.update(c[0] for c in gru_candidates)
    #     if tgnn_candidates:
    #         combined.update(c[0] for c in tgnn_candidates)
    #     print(f"[Main] Total unique candidates: {len(combined):,}")
    
    # --- STAGE 4: Re-Ranking with Neural Collaborative Filtering (Future) ---
    # print("\n--- STAGE 4: Re-Ranking (NCF) ---")
    # Example placeholder for future NCF model integration:
    # try:
    #     import ncf
    #     ncf_model = ncf.load_pretrained_model()
    #     final_recommendations = ncf.rerank(ncf_model, test_user, list(combined_candidates), top_k=10)
    #     print(f"[Main] Final Top 10 Recommendations (re-ranked):")
    #     for i, (item_id, score) in enumerate(final_recommendations, 1):
    #         print(f"  {i:2d}. Item {item_id:6d}: {score:.3f}")
    # except Exception as e:
    #     print(f"[Main] Re-ranking failed: {e}")
    
    print("\n[Main] Pipeline complete")


if __name__ == "__main__":
    main()
