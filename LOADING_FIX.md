# Large Dataset Loading Fix

## Problem

The training dataset (`train.parquet`) is 1.5GB in size. Using
`pd.read_parquet()` attempts to load the entire file into memory at once, which
can exceed CPU memory limits and cause failures.

## Solution

This fix implements **memory-efficient chunked reading** for large parquet files
with the following improvements:

### 1. **New Data Loading Module** (`data_loader.py`)

- `LargeDatasetLoader` class with two reading methods:
  - **`read_parquet_full()`**: Loads complete file with optimized memory
    management
  - **`read_parquet_chunked()`**: Streams file in 100K-row chunks
- Uses **Polars** as primary reader (3-5x faster, more memory-efficient)
- Falls back to PyArrow + Pandas if Polars unavailable
- Automatic garbage collection between chunks

### 2. **Streaming Utilities** (`streaming_utils.py`)

For advanced use cases:

- `train_model_on_chunks()`: Incremental model training on chunks
- `aggregate_chunks()`: Compute statistics across chunks
- `filter_and_save_chunks()`: Filter and save large datasets

### 3. **Updated Main Script**

- `main.py` now uses the optimized loader
- Shows file metadata before loading (size, row count, columns)
- Automatically handles memory optimization

## Usage

### Basic Usage (Load Full Dataset)

```python
from data_loader import load_large_dataset

# Load entire dataset with optimized memory management
df = load_large_dataset('data/train.parquet', method='full')
```

### Streaming Mode (For Very Large Files)

```python
from data_loader import load_large_dataset, concatenate_chunks

# Process in chunks without loading everything at once
chunks = load_large_dataset('data/train.parquet', method='chunked', chunk_size=100000)

for chunk in chunks:
    process_chunk(chunk)

# Or concatenate if you eventually need the full dataset
df = concatenate_chunks(
    load_large_dataset('data/train.parquet', method='chunked', chunk_size=100000)
)
```

### Advanced: Get File Info Without Loading

```python
from data_loader import LargeDatasetLoader

loader = LargeDatasetLoader()
info = loader.get_data_info('data/train.parquet')
print(f"Size: {info['file_size_gb']} GB, Rows: {info['total_rows']}")
```

### Advanced: Incremental Training

```python
from streaming_utils import train_model_on_chunks

def update_model(chunk, model_state=None):
    if model_state is None:
        model_state = create_model()

    # Train on this chunk
    model_state.fit(chunk)
    return model_state

model = train_model_on_chunks('data/train.parquet', update_model, chunk_size=50000)
```

## Performance Improvements

| Metric          | Before             | After                           |
| --------------- | ------------------ | ------------------------------- |
| Memory Usage    | Full file (1.5GB+) | 100K rows (~50-100MB per chunk) |
| Load Time       | Depends on I/O     | Faster with Polars backend      |
| CSV Limitations | ❌ Not applicable  | ✅ Handles large parquet files  |

## Installation

```bash
pip install -r requirements.txt
```

**New Dependencies Added:**

- `polars==1.15.0` - Fast, memory-efficient DataFrame library

## Configuration

### Adjust Chunk Size

```python
# Smaller chunks = less memory but more I/O operations
loader = LargeDatasetLoader(chunk_size=50000)  # Default: 100,000

# Larger chunks = more memory but faster processing
loader = LargeDatasetLoader(chunk_size=200000)
```

### Switch to Pandas-Only Mode

```python
# If Polars not available or causes issues
loader = LargeDatasetLoader(use_polars=False)
```

## Troubleshooting

### "Not enough memory" error

- Reduce `chunk_size`: `LargeDatasetLoader(chunk_size=50000)`
- Use streaming mode instead of loading full dataset
- Ensure no other memory-intensive processes running

### Polars import fails

- Install: `pip install polars`
- Or use pandas-only: `LargeDatasetLoader(use_polars=False)`

### Parquet read is slow

- Try: `pip install --upgrade polars pyarrow`
- Ensure SSD storage (not HDD) for parquet file
- Check disk I/O is not bottleneck

## Files Modified/Created

- ✅ **data_loader.py** (NEW) - Optimized data loading
- ✅ **streaming_utils.py** (NEW) - Streaming utilities for advanced use
- ✅ **main.py** (MODIFIED) - Uses new data loader
- ✅ **requirements.txt** (MODIFIED) - Added polars dependency
