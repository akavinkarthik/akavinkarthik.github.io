"""
Streaming utilities for training models on large datasets.
Allows processing data in chunks without loading everything into memory.
"""

import pandas as pd
from typing import Callable, List, Any, Iterator
import gc
from data_loader import LargeDatasetLoader


def train_model_on_chunks(file_path: str,
                         training_func: Callable,
                         chunk_size: int = 100000,
                         **kwargs) -> Any:
    """
    Train a model by processing data in chunks.
    Useful for incremental training or memory-constrained environments.
    
    Args:
        file_path (str): Path to the parquet file
        training_func (Callable): Function that takes a chunk and returns/updates model state
        chunk_size (int): Size of each chunk
        **kwargs: Additional arguments passed to training_func
        
    Returns:
        Any: Final model state or results from training_func
        
    Example:
        def process_chunk(chunk, model_state=None):
            # Update model with this chunk
            return updated_model_state
        
        model = train_model_on_chunks('data/train.parquet', process_chunk)
    """
    loader = LargeDatasetLoader(chunk_size=chunk_size)
    model_state = None
    chunk_count = 0
    
    print(f"[Streaming] Starting chunked training from {file_path}")
    print(f"[Streaming] Chunk size: {chunk_size:,} rows")
    
    for chunk in loader.read_parquet_chunked(file_path):
        chunk_count += 1
        print(f"[Streaming] Processing chunk {chunk_count} ({len(chunk):,} rows)...")
        
        # Call the training function with the chunk
        model_state = training_func(chunk, model_state=model_state, **kwargs)
        
        # Force garbage collection to free memory
        del chunk
        gc.collect()
    
    print(f"[Streaming] Completed training with {chunk_count} chunks.")
    return model_state


def aggregate_chunks(file_path: str,
                    aggregation_func: Callable,
                    chunk_size: int = 100000,
                    initial_state: Any = None,
                    **kwargs) -> Any:
    """
    Aggregate statistics or features across chunks.
    
    Args:
        file_path (str): Path to the parquet file
        aggregation_func (Callable): Function that takes (state, chunk) and returns updated state
        chunk_size (int): Size of each chunk
        initial_state (Any): Initial state (e.g., empty dict, zero, etc.)
        **kwargs: Additional arguments passed to aggregation_func
        
    Returns:
        Any: Final aggregated state
        
    Example:
        def aggregate_stats(state, chunk):
            if state is None:
                state = {'count': 0, 'sum': 0}
            state['count'] += len(chunk)
            state['sum'] += chunk['rating'].sum()
            return state
        
        stats = aggregate_chunks('data/train.parquet', aggregate_stats)
    """
    loader = LargeDatasetLoader(chunk_size=chunk_size)
    state = initial_state
    chunk_count = 0
    
    print(f"[Aggregation] Starting aggregation from {file_path}")
    print(f"[Aggregation] Chunk size: {chunk_size:,} rows")
    
    for chunk in loader.read_parquet_chunked(file_path):
        chunk_count += 1
        print(f"[Aggregation] Processing chunk {chunk_count} ({len(chunk):,} rows)...")
        
        # Call the aggregation function
        state = aggregation_func(state, chunk, **kwargs)
        
        # Force garbage collection
        del chunk
        gc.collect()
    
    print(f"[Aggregation] Completed aggregation with {chunk_count} chunks.")
    return state


def filter_and_save_chunks(input_file: str,
                          output_file: str,
                          filter_func: Callable,
                          chunk_size: int = 100000) -> int:
    """
    Filter data and save to a new parquet file in a memory-efficient way.
    
    Args:
        input_file (str): Path to input parquet file
        output_file (str): Path to output parquet file
        filter_func (Callable): Function that takes a chunk and returns filtered chunk
        chunk_size (int): Size of each chunk
        
    Returns:
        int: Total rows written
        
    Example:
        def filter_ratings(chunk):
            return chunk[chunk['rating'] >= 4.0]
        
        count = filter_and_save_chunks('input.parquet', 'output.parquet', filter_ratings)
    """
    loader = LargeDatasetLoader(chunk_size=chunk_size)
    first_chunk = True
    total_rows = 0
    chunk_count = 0
    
    print(f"[Filter] Reading from {input_file}")
    print(f"[Filter] Writing to {output_file}")
    
    for chunk in loader.read_parquet_chunked(input_file):
        chunk_count += 1
        print(f"[Filter] Processing chunk {chunk_count} ({len(chunk):,} rows)...")
        
        # Apply filter
        filtered_chunk = filter_func(chunk)
        
        if len(filtered_chunk) > 0:
            # Save chunk (append mode after first chunk)
            if first_chunk:
                filtered_chunk.to_parquet(output_file, engine='pyarrow', index=False)
                first_chunk = False
            else:
                # Append to existing file
                existing_df = pd.read_parquet(output_file)
                combined_df = pd.concat([existing_df, filtered_chunk], ignore_index=True)
                combined_df.to_parquet(output_file, engine='pyarrow', index=False)
                del existing_df, combined_df
            
            total_rows += len(filtered_chunk)
        
        del chunk, filtered_chunk
        gc.collect()
    
    print(f"[Filter] Completed. Total rows written: {total_rows:,} (from {chunk_count} chunks)")
    return total_rows
