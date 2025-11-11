import pandas as pd
from surprise import SVD, Dataset, Reader
import time

def train_svd_model(df, user_col, item_col, rating_col):
    """
    Trains the SVD matrix factorization model on the provided data.
    
    Args:
        df (pd.DataFrame): The DataFrame containing user-item-rating data.
        user_col (str): The name of the user ID column.
        item_col (str): The name of the item ID column.
        rating_col (str): The name of the rating column.

    Returns:
        tuple: (algo, trainset)
            - algo (surprise.AlgoBase): The trained SVD algorithm.
            - trainset (surprise.Trainset): The full trainset object (needed for ID mapping).
    """
    
    print("   [mc_module] Preparing data for Surprise...")
    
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