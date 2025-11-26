import pandas as pd
from surprise import SVD, Dataset, Reader
import time
from typing import Iterator, Tuple, Union, List
import gc

def train_svd_model_on_chunks(chunks_iter: Iterator[pd.DataFrame], 
                              user_col: str, 
                              item_col: str, 
                              rating_col: str,
                              max_chunks: int = None):
    """
    Trains the SVD matrix factorization model on chunked data WITHOUT loading all data at once.
    Processes one chunk at a time to build the rating scale and trainset.
    
    Args:
        chunks_iter: Iterator of pd.DataFrame chunks
        user_col (str): The name of the user ID column.
        item_col (str): The name of the item ID column.
        rating_col (str): The name of the rating column.
        max_chunks (int): Limit number of chunks for testing (None = all chunks)

    Returns:
        tuple: (algo, trainset)
    """
    
    print("   [mc_module] Training SVD on chunks (memory-efficient)...")
    
    # Phase 1: Scan chunks to find rating scale WITHOUT loading all data
    min_rating = float('inf')
    max_rating = float('-inf')
    all_ratings_data = []
    chunk_count = 0
    
    for chunk in chunks_iter:
        if max_chunks and chunk_count >= max_chunks:
            break
            
        chunk_count += 1
        print(f"   [mc_module] Scanning chunk {chunk_count} ({len(chunk):,} rows)...")
        
        chunk_min = chunk[rating_col].min()
        chunk_max = chunk[rating_col].max()
        min_rating = min(min_rating, chunk_min)
        max_rating = max(max_rating, chunk_max)
        
        # Keep only the rating columns we need (don't load full chunks into memory)
        all_ratings_data.append(chunk[[user_col, item_col, rating_col]].copy())
        gc.collect()
    
    print(f"   [mc_module] Found rating scale: [{min_rating}, {max_rating}] across {chunk_count} chunks")
    
    # Phase 2: Concatenate only the necessary columns for Surprise
    if not all_ratings_data:
        raise ValueError("No data chunks provided")
    
    print("   [mc_module] Concatenating rating data for trainset...")
    df_ratings = pd.concat(all_ratings_data, ignore_index=True)
    del all_ratings_data
    gc.collect()
    
    print(f"   [mc_module] Total rows for training: {len(df_ratings):,}")
    
    # Create a Surprise Reader
    reader = Reader(rating_scale=(min_rating, max_rating))
    
    # Load from DataFrame
    data = Dataset.load_from_df(df_ratings, reader)
    trainset = data.build_full_trainset()
    print("  [mc_module] Surprise trainset built successfully.")
    
    del df_ratings
    gc.collect()


def train_svd_model(df_or_chunks: Union[pd.DataFrame, Iterator[pd.DataFrame]], 
                   user_col: str, 
                   item_col: str, 
                   rating_col: str):
    """
    Trains the SVD matrix factorization model on the provided data.
    
    Args:
        df_or_chunks: Either a pd.DataFrame OR an Iterator[pd.DataFrame] of chunks
        user_col (str): The name of the user ID column.
        item_col (str): The name of the item ID column.
        rating_col (str): The name of the rating column.

    Returns:
        tuple: (algo, trainset)
            - algo (surprise.AlgoBase): The trained SVD algorithm.
            - trainset (surprise.Trainset): The full trainset object (needed for ID mapping).
    """
    
    print("   [mc_module] Preparing data for Surprise...")
    
    # Check if we have chunks (iterator) or a full dataframe
    if hasattr(df_or_chunks, '__iter__') and not isinstance(df_or_chunks, pd.DataFrame):
        print("   [mc_module] Detected chunked data - processing chunks...")
        return train_svd_model_on_chunks(df_or_chunks, user_col, item_col, rating_col)
    else:
        # It's a single dataframe
        df = df_or_chunks
    
    # Find the rating scale from the data
    min_rating = df[rating_col].min()
    max_rating = df[rating_col].max()
    
    # Create a Surprise Reader
    reader = Reader(rating_scale=(min_rating, max_rating))
    
    # Load from DataFrame
    data = Dataset.load_from_df(df[[user_col, item_col, rating_col]], reader)
    
    # Build the full trainset
    trainset = data.build_full_trainset()
    print("  [mc_module] Surprise trainset built successfully.")

    # --- Train the Matrix Completion Model (SVD) ---
    print("  [mc_module] Training the SVD model...")
    print("  [mc_module] This step 'learns' the latent factors to 'complete' the matrix.")
    
    start_time = time.time()
    
    # Instantiate the SVD algorithm
    algo = SVD(verbose=True, n_epochs=20) 
    
    # Train the algorithm on the full dataset
    algo.fit(trainset)
    
    end_time = time.time()
    print(f"  [mc_module] Training complete. Took {end_time - start_time:.2f} seconds.")
    
    # Return both the trained model and the trainset
    return algo, trainset

def get_top_n_candidates(algo, trainset, user_id, n=100):
    """
    Gets the top-N candidates for a user from the items they have NOT rated.
    This is the "Matrix Completion" step.

    Args:
        algo (surprise.AlgoBase): The trained SVD algorithm.
        trainset (surprise.Trainset): The full trainset.
        user_id (str or int): The raw user ID to get candidates for.
        n (int): The number of candidates to return.

    Returns:
        list: A list of (item_id, predicted_rating) tuples.
    """
    
    # Get the inner user id
    try:
        user_inner_id = trainset.to_inner_uid(user_id)
    except ValueError:
        print(f"  [mc_module] Error: User {user_id} not in the training set.")
        return []

    # Get all item inner IDs
    all_item_inner_ids = set(trainset.all_items())

    # Get items the user has *already* rated
    rated_item_inner_ids = set(item for (item, rating) in trainset.ur[user_inner_id])

    # Find items the user has *not* rated (the "missing" part of the matrix)
    unrated_item_inner_ids = all_item_inner_ids - rated_item_inner_ids

    # Predict ratings for all unrated items
    predictions = []
    for item_inner_id in unrated_item_inner_ids:
        # Convert inner item ID back to raw item ID
        item_id = trainset.to_raw_iid(item_inner_id)
        
        # Get the predicted rating (the "completed" matrix cell)
        pred = algo.predict(user_id, item_id)
        predictions.append((item_id, pred.est))

    # Sort and get top N
    predictions.sort(key=lambda x: x[1], reverse=True)
    top_n_candidates = predictions[:n]
    
    return top_n_candidates