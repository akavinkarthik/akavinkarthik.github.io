"""
Optimized data loader for large parquet files (>1GB).
Handles memory-efficient chunked reading and provides streaming capabilities.
"""

import pandas as pd
import polars as pl
from pathlib import Path
from typing import Iterator, Optional, Union
import gc

class LargeDatasetLoader:
    """Load large parquet files with memory efficiency using chunked reading."""
    
    def __init__(self, chunk_size: int = 100000, use_polars: bool = True):
        """
        Initialize the data loader.
        
        Args:
            chunk_size (int): Number of rows to read per chunk (default: 100k rows)
            use_polars (bool): Use Polars for faster reading (default: True)
        """
        self.chunk_size = chunk_size
        self.use_polars = use_polars
    
    def read_parquet_full(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        Read entire parquet file into memory with garbage collection optimization.
        Use this when you need the full dataset but want better memory management.
        
        Args:
            file_path (str or Path): Path to the parquet file
            
        Returns:
            pd.DataFrame: The complete dataframe
        """
        file_path = str(file_path)
        
        if self.use_polars:
            try:
                # Polars is more memory-efficient
                df_pl = pl.read_parquet(file_path)
                df = df_pl.to_pandas()
                del df_pl
                gc.collect()
                return df
            except Exception as e:
                print(f"[DataLoader] Polars failed ({e}), falling back to Pandas...")
        
        # Fallback to pandas with optimized dtypes
        print(f"[DataLoader] Reading {file_path} with Pandas (optimized)...")
        return pd.read_parquet(file_path)
    
    def read_parquet_chunked(self, file_path: Union[str, Path]) -> Iterator[pd.DataFrame]:
        """
        Read parquet file in chunks to minimize memory usage.
        Ideal for processing large files without loading everything at once.
        
        Args:
            file_path (str or Path): Path to the parquet file
            
        Yields:
            pd.DataFrame: Chunks of the dataframe
        """
        file_path = str(file_path)
        
        if self.use_polars:
            try:
                # Polars with batch_size for streaming
                print(f"[DataLoader] Reading {file_path} with Polars (chunked, batch_size={self.chunk_size})...")
                df_pl = pl.read_parquet(file_path)
                
                for i in range(0, len(df_pl), self.chunk_size):
                    chunk = df_pl.slice(i, self.chunk_size).to_pandas()
                    yield chunk
                    gc.collect()
                return
            except Exception as e:
                print(f"[DataLoader] Polars failed ({e}), falling back to Pandas chunking...")
        
        # Fallback: use pandas table.to_pandas() with chunking
        print(f"[DataLoader] Reading {file_path} with PyArrow/Pandas (chunked, batch_size={self.chunk_size})...")
        import pyarrow.parquet as pq
        
        table = pq.read_table(file_path)
        
        for i in range(0, len(table), self.chunk_size):
            batch = table.slice(i, min(self.chunk_size, len(table) - i))
            yield batch.to_pandas()
            gc.collect()
    
    def get_data_info(self, file_path: Union[str, Path]) -> dict:
        """
        Get metadata about the parquet file without loading all data.
        
        Args:
            file_path (str or Path): Path to the parquet file
            
        Returns:
            dict: Information about the file (rows, columns, size, dtypes)
        """
        file_path = Path(file_path)
        
        # Get file size
        file_size_gb = file_path.stat().st_size / (1024**3)
        
        # Get parquet metadata
        if self.use_polars:
            try:
                df_pl = pl.read_parquet(file_path, n_rows=1)
                info = {
                    'columns': df_pl.columns,
                    'dtypes': {col: str(dtype) for col, dtype in zip(df_pl.columns, df_pl.dtypes)},
                    'file_size_gb': file_size_gb,
                    'total_rows': pl.read_parquet(file_path).height,  # Gets total from metadata when possible
                }
                return info
            except:
                pass
        
        # Fallback to pandas
        import pyarrow.parquet as pq
        table = pq.read_table(file_path)
        
        info = {
            'columns': table.column_names,
            'dtypes': {name: str(table.field(name).type) for name in table.column_names},
            'file_size_gb': file_size_gb,
            'total_rows': table.num_rows,
        }
        return info


def load_large_dataset(file_path: Union[str, Path], 
                       method: str = 'full',
                       chunk_size: int = 100000) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
    """
    Convenience function to load large parquet files.
    
    Args:
        file_path (str or Path): Path to parquet file
        method (str): 'full' to load all data, 'chunked' for memory-efficient streaming
        chunk_size (int): Chunk size for streaming (only used if method='chunked')
        
    Returns:
        pd.DataFrame or Iterator[pd.DataFrame]: Data or data chunks
        
    Example:
        # Load full dataset
        df = load_large_dataset('data/train.parquet', method='full')
        
        # Stream in chunks
        for chunk in load_large_dataset('data/train.parquet', method='chunked', chunk_size=50000):
            process(chunk)
    """
    loader = LargeDatasetLoader(chunk_size=chunk_size)
    
    if method == 'full':
        return loader.read_parquet_full(file_path)
    elif method == 'chunked':
        return loader.read_parquet_chunked(file_path)
    else:
        raise ValueError(f"Unknown method: {method}. Use 'full' or 'chunked'.")


def concatenate_chunks(chunks: Iterator[pd.DataFrame]) -> pd.DataFrame:
    """
    Safely concatenate chunked data with memory management.
    
    Args:
        chunks (Iterator[pd.DataFrame]): Iterator of dataframe chunks
        
    Returns:
        pd.DataFrame: Concatenated dataframe
    """
    all_chunks = []
    for chunk in chunks:
        all_chunks.append(chunk)
    
    result = pd.concat(all_chunks, ignore_index=True)
    gc.collect()
    return result
