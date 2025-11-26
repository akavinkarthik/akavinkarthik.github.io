import pandas as pd
import time
import matrix_completion as mc
import tgnn
from data_loader import load_large_dataset, LargeDatasetLoader
import gc

# optional GRU (Step 4). if session_gru/torch aren't available, we'll skip it gracefully.
try:
    import session_gru as sgru
    HAVE_GRU = True
except Exception as e:
    print("[Main] GRU disabled:", e)
    HAVE_GRU = False


def main():
    """
    Main control unit.
    """
        
    # --- 1. Configuration ---
    TRAIN_FILE = "data/train.parquet"
    TEST_FILE = "data/test.parquet"
    VALIDATION_FILE = "data/validation.parquet"
    
    # *** YOU MUST EDIT THESE TO MATCH YOUR DATAFRAME ***
    USER_COL = 'userId'   # <-- REPLACE with your user ID column
    ITEM_COL = 'movieId'  # <-- REPLACE with your item ID column
    RATING_COL = 'rating' # <-- REPLACE with your rating column
    
    N_CANDIDATES = 100 # Number of candidates to generate from each model
    
    # --- 2. Load Main Data (Memory-Efficient Streaming) ---
    print(f"\n[Main] Loading training data from {TRAIN_FILE}...")
    
    # Show file info before loading
    loader = LargeDatasetLoader(chunk_size=100000)
    info = loader.get_data_info(TRAIN_FILE)
    print(f"[Main] File size: {info['file_size_gb']:.2f} GB, Rows: {info['total_rows']:,}, Columns: {len(info['columns'])}")
    print(f"[Main] Columns: {info['columns']}")
    print(f"[Main] Reading in chunks of {loader.chunk_size:,} rows...")
    
    # Get file path and validate
    from pathlib import Path
    train_path = Path(TRAIN_FILE)
    if not train_path.exists():
        print(f"\n--- ERROR ---")
        print(f"[Main] Data file not found: {TRAIN_FILE}")
        print("[Main] Please check the file path.")
        print("-------------")
        return
    
    # Load a small sample for validation (first chunk)
    chunks_iter = load_large_dataset(TRAIN_FILE, method='chunked', chunk_size=100000)
    first_chunk = next(chunks_iter, None)
    
    if first_chunk is None:
        print("[Main] ERROR: No data in file!")
        return
    
    print(f"[Main] Loaded first chunk with {len(first_chunk):,} rows for validation")
    
    # --- 3. Validate Columns ---
    required_cols = [USER_COL, ITEM_COL, RATING_COL]
    if not all(col in first_chunk.columns for col in required_cols):
        print("\n--- ERROR ---")
        print(f"[Main] One or more required columns {required_cols} were not found in the DataFrame.")
        print(f"[Main] Your DataFrame columns are: {first_chunk.columns.tolist()}")
        print("[Main] Please update the USER_COL, ITEM_COL, and RATING_COL variables in main.py.")
        print("-------------")
        return
        
    print("[Main] Data and configuration validated.")

    # --- 4. STAGE 1: Candidate Generation ---
    print("\n--- STAGE 1: Candidate Generation ---")
    
    # --- 4a. Matrix Completion (SVD) ---
    print("[Main] Calling Matrix Completion (SVD) module...")
    
    # Reload chunks from file for SVD training
    chunks_for_svd = load_large_dataset(TRAIN_FILE, method='chunked', chunk_size=100000)
    svd_model, svd_trainset = mc.train_svd_model(chunks_for_svd, USER_COL, ITEM_COL, RATING_COL)

    print("[Main] SVD model training complete.")

    # --- 4b. Session-based GRU (Step 4) ---
    print("[Main] Training session-based GRU model (Step 4)...")
    start = time.time()
    df_train_gru = None
    gru_state = None
    
    if HAVE_GRU and ("timestamp" in first_chunk.columns):
        # For GRU, concatenate all chunks
        print("[Main] Concatenating chunks for GRU training...")
        from data_loader import concatenate_chunks
        chunks_for_gru = load_large_dataset(TRAIN_FILE, method='chunked', chunk_size=100000)
        df_train_gru = concatenate_chunks(chunks_for_gru)
        gc.collect()
        
        gru_state = sgru.train_gru_model(
            df_train_gru,
            user_col=USER_COL, item_col=ITEM_COL, time_col="timestamp",
            max_len=50, emb_dim=64, hidden_dim=128, batch_size=256, epochs=3, lr=1e-3, device="cpu"
        )
        print(f"[Main] GRU model trained in {time.time()-start:.1f}s.")
    else:
        if not HAVE_GRU:
            print("[Main] Skipping GRU: module not available.")
        elif "timestamp" not in first_chunk.columns:
            print("[Main] Skipping GRU: 'timestamp' column missing.")

    # --- 5. Run Example: Generate Candidates for a Test User ---
    print("\n--- Example: Generating Candidates for One User ---")
    
    # Get the first user from the first chunk as a test case
    test_user = first_chunk[USER_COL].iloc[0]
    
    print(f"[Main] Test User ID: {test_user}")
    
    # --- Get candidates from SVD ---
    print(f"[Main] Generating {N_CANDIDATES} candidates from SVD model...")
    svd_candidates = mc.get_top_n_candidates(svd_model, svd_trainset, test_user, n=N_CANDIDATES)
    
    if svd_candidates:
        print(f"[Main] SVD: Generated {len(svd_candidates)} candidates.")
        print("[Main] Top 10 SVD candidates (from unrated items):")
        for i, (item_id, predicted_rating) in enumerate(svd_candidates[:10]):
            print(f"  {i+1}. Item: {item_id}, Predicted Rating: {predicted_rating:.2f}")
    else:
        print(f"[Main] Could not generate SVD candidates for user {test_user}.")

    # --- Get candidates from GRU (Future) ---
    # print(f"[Main] Generating {N_CANDIDATES} candidates from GRU model...")
    # gru_candidates = session_gru.get_top_n_candidates(gru_model, test_user, n=N_CANDIDATES)
    if gru_state is not None and df_train_gru is not None:
        seen = set(df_train_gru.loc[df_train_gru[USER_COL] == test_user, ITEM_COL].astype(int).tolist())
        gru_candidates = sgru.get_top_n_candidates(gru_state, raw_user_id=int(test_user),
                                                   seen_items_train=seen, n=N_CANDIDATES)
        print("[Main] Top 10 GRU candidates:")
        for i, (item_id, score) in enumerate(gru_candidates[:10]):
            print(f"  {i+1}. Item: {item_id}, Score: {score:.3f}")
    
    # --- Get candidates from T-GNN ---
    print("[Main] Calling T-GNN module...")
    try:
        # For T-GNN, use GRU dataframe if available, else load chunks
        if df_train_gru is not None:
            df_for_tgnn = df_train_gru
        else:
            from data_loader import concatenate_chunks
            print("[Main] Concatenating chunks for T-GNN training...")
            chunks_for_tgnn = load_large_dataset(TRAIN_FILE, method='chunked', chunk_size=100000)
            df_for_tgnn = concatenate_chunks(chunks_for_tgnn)
            gc.collect()
        
        tgnn_model = tgnn.train_tgnn_model(df_for_tgnn, user_col=USER_COL, item_col=ITEM_COL, rating_col=RATING_COL)
        print("[Main] T-GNN model training complete.")
    except Exception as e:
        print(f"[Main] T-GNN training failed: {e}")
        tgnn_model = None
    print(f"[Main] Generating {N_CANDIDATES} candidates from T-GNN model...")
    if tgnn_model is not None:
        tgnn_candidates = tgnn.get_top_n_candidates(tgnn_model, test_user, n=N_CANDIDATES)
        if tgnn_candidates:
            print("[Main] Top 10 T-GNN candidates:")
            for i, (item_id, score) in enumerate(tgnn_candidates[:10]):
                print(f"  {i+1}. Item: {item_id}, Score: {score:.3f}")
        else:
            print(f"[Main] No T-GNN candidates for user {test_user}.")
    else:
        print("[Main] Skipping T-GNN candidate generation: model not available.")

    # --- 6. STAGE 1 Aggregation (Future) ---
    # print("\n[Main] Aggregating all candidates...")
    # combined_candidates = set(c[0] for c in svd_candidates)
    # combined_candidates.update(c[0] for c in gru_candidates)
    # combined_candidates.update(c[0] for c in tgnn_candidates)
    # print(f"[Main] Total unique candidates for re-ranking: {len(combined_candidates)}")

    # --- 7. STAGE 2: Re-Ranking (Future) ---
    # print("\n--- STAGE 2: Re-Ranking ---")
    # print("[Main] Calling Re-Ranking (NCF) module...")
    # ncf_model = ncf.load_ncf_model()
    # final_recommendations = ncf.re_rank(ncf_model, test_user, list(combined_candidates))
    
    # print("\n[Main] --- Final Top 10 Recommendations ---")
    # for i, item in enumerate(final_recommendations[:10]):
    #     print(f"  {i+1}. {item}")
        
    print("\n[Main] Pipeline execution finished.")

if __name__ == "__main__":
    main()
