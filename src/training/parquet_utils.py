import pandas as pd
import h5py
import os
import numpy as np
import logging
import pyarrow as pa
import pyarrow.ipc as ipc
import torch.distributed as dist
import math
from typing import List, Union, Optional


def pd_to_arrow_ipc(df: pd.DataFrame, arrow_filename: str, chunk_size: int = 1024*1024, 
                    file_format: str = 'file') -> None:
    """
    Blocked write DataFrame to Arrow IPC format, avoid occupying too much memory at once, and output writing progress.
    
    Args:
        df: Input DataFrame
        arrow_filename: Output Arrow file path
        chunk_size: Number of rows per chunk
        file_format: 'file' for RecordBatchFileFormat (.arrows), 'stream' for RecordBatchStreamFormat (.arrow)
    """
    num_rows = len(df)
    num_chunks = math.ceil(num_rows / chunk_size)

    logging.info(f"Rank 0: Start writing DataFrame to Arrow IPC: {arrow_filename}")
    logging.info(f"Rank 0: Total rows={num_rows}, chunk_size={chunk_size}, chunks={num_chunks}")

    writer: Optional[Union[ipc.RecordBatchFileWriter, ipc.RecordBatchStreamWriter]] = None

    for i in range(num_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, num_rows)

        chunk_df = df.iloc[start:end]
        # Convert to RecordBatch (more efficient for IPC than Table)
        record_batch = pa.RecordBatch.from_pandas(chunk_df, preserve_index=False)

        if writer is None:
            # Create writer based on format
            output_file = pa.OSFile(arrow_filename, 'wb')
            if file_format == 'file':
                writer = ipc.RecordBatchFileWriter(output_file, record_batch.schema)
            elif file_format == 'stream':
                writer = ipc.RecordBatchStreamWriter(output_file, record_batch.schema)
            else:
                raise ValueError(f"Unsupported file format: {file_format}. Choose 'file' or 'stream'")

        writer.write(record_batch)

        logging.info(f"Rank 0: Written chunk {i+1}/{num_chunks} rows [{start}:{end}]")

    if writer is not None:
        writer.close()

    logging.info("Rank 0: Finished writing DataFrame → Arrow IPC")


def np_array_to_arrow_ipc(np_array: np.ndarray, arrow_filename: str, chunk_size: int = 1024*1024,
                          file_format: str = 'file', column_names: Optional[List[str]] = None) -> None:
    """
    Blocked write Numpy array to Arrow IPC format, avoid occupying too much memory at once, and output writing progress.
    
    Args:
        np_array: Input numpy array with shape (N, D)
        arrow_filename: Output Arrow file path
        chunk_size: Number of rows per chunk
        file_format: 'file' for RecordBatchFileFormat (.arrows), 'stream' for RecordBatchStreamFormat (.arrow)
        column_names: Optional list of column names. If None, uses 'col0', 'col1', ...
    """
    if len(np_array.shape) != 2:
        raise ValueError(f"Expected 2D numpy array, got {len(np_array.shape)}D")
    
    num_rows = np_array.shape[0]
    num_cols = np_array.shape[1]
    num_chunks = math.ceil(num_rows / chunk_size)

    # Set default column names
    if column_names is None:
        column_names = [f"col{j}" for j in range(num_cols)]
    elif len(column_names) != num_cols:
        raise ValueError(f"column_names length ({len(column_names)}) must match number of columns ({num_cols})")

    logging.info(f"Rank 0: Start writing numpy array to Arrow IPC: {arrow_filename}")
    logging.info(f"Rank 0: Total rows={num_rows}, columns={num_cols}, chunk_size={chunk_size}, chunks={num_chunks}")

    writer: Optional[Union[ipc.RecordBatchFileWriter, ipc.RecordBatchStreamWriter]] = None

    for i in range(num_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, num_rows)

        chunk = np_array[start:end]
        
        # Create Arrow arrays with zero-copy (if possible)
        arrow_arrays = [pa.array(chunk[:, j]) for j in range(num_cols)]
        record_batch = pa.RecordBatch.from_arrays(arrow_arrays, names=column_names)

        if writer is None:
            # Create writer based on format
            output_file = pa.OSFile(arrow_filename, 'wb')
            if file_format == 'file':
                writer = ipc.RecordBatchFileWriter(output_file, record_batch.schema)
            elif file_format == 'stream':
                writer = ipc.RecordBatchStreamWriter(output_file, record_batch.schema)
            else:
                raise ValueError(f"Unsupported file format: {file_format}. Choose 'file' or 'stream'")

        writer.write(record_batch)

        logging.info(f"Rank 0: Written chunk {i+1}/{num_chunks} rows [{start}:{end}]")

    if writer is not None:
        writer.close()

    logging.info("Rank 0: Finished writing numpy array → Arrow IPC")


def csvs_to_arrow_file(csv_filenames: List[str], arrow_filename: str, chunk_size: int = 1024*1024,
                       file_format: str = 'file') -> None:
    """Convert multiple CSV files to Arrow IPC format (rank 0 only)"""
    # If the Arrow file already exists, skip
    if os.path.exists(arrow_filename):
        return
    
    # Only do reading on rank 0
    if dist.get_rank() != 0:
        dist.barrier()
        return

    try:
        csv_pds = []
        for f in csv_filenames:
            logging.info(f"Rank 0: Reading CSV file: {f}")
            with open(f, 'r') as file_handle:
                csv_pds.append(pd.read_csv(file_handle))
        
        df = pd.concat(csv_pds, axis=0, ignore_index=True)
        logging.info(f"Rank 0: Concatenated DataFrame shape: {df.shape}")
        
        # Store to the same dir as the first CSV
        arrow_filename = os.path.join(os.path.dirname(csv_filenames[0]), os.path.basename(arrow_filename))
        pd_to_arrow_ipc(df, arrow_filename, chunk_size, file_format)
        
    except Exception as e:
        logging.error(f"Rank 0: Error converting CSVs to Arrow: {str(e)}", exc_info=True)
        raise
    finally:
        dist.barrier()


def topk_h5s_to_arrow_file(h5_filenames: List[str], arrow_filename: str, k: Optional[int] = None,
                           chunk_size: int = 1024*1024, file_format: str = 'file') -> None:
    """Convert multiple H5 files (top_k_indices) to Arrow IPC format (rank 0 only)"""
    # If the Arrow file already exists, skip
    if os.path.exists(arrow_filename):
        return
    
    # Only do reading on rank 0
    if dist.get_rank() != 0:
        dist.barrier()
        return

    try:
        h5_arrays = []
        for f in h5_filenames:
            logging.info(f"Rank 0: Reading H5 file: {f}")
            with h5py.File(f, 'r') as file_handle:
                if 'top_k_indices' not in file_handle:
                    raise KeyError(f"H5 file {f} does not contain 'top_k_indices' dataset")
                
                if k is None:
                    h5_arrays.append(file_handle['top_k_indices'][:])
                else:
                    h5_arrays.append(file_handle['top_k_indices'][:, :k])
        
        np_array = np.concatenate(h5_arrays, axis=0)
        logging.info(f"Rank 0: Concatenated numpy array shape: {np_array.shape}")
        
        # Store to the same dir as the first H5
        arrow_filename = os.path.join(os.path.dirname(h5_filenames[0]), os.path.basename(arrow_filename))
        np_array_to_arrow_ipc(np_array, arrow_filename, chunk_size, file_format)
        
    except Exception as e:
        logging.error(f"Rank 0: Error converting H5s (top_k_indices) to Arrow: {str(e)}", exc_info=True)
        raise
    finally:
        dist.barrier()


def assist_features_to_arrow_file(h5_filenames: List[str], arrow_filename: str,
                                  chunk_size: int = 1024*1024, file_format: str = 'file') -> None:
    """Convert multiple H5 files (features) to Arrow IPC format (rank 0 only)"""
    # If the Arrow file already exists, skip
    if os.path.exists(arrow_filename):
        return
    
    # Only do reading on rank 0
    if dist.get_rank() != 0:
        logging.info(f"Rank {dist.get_rank()}: waiting for rank 0 to finish")
        dist.barrier()
        return

    try:
        h5_arrays = []
        for f in h5_filenames:
            logging.info(f"Rank 0: Reading H5 file: {f}")
            with h5py.File(f, 'r') as file_handle:
                if 'features' not in file_handle:
                    raise KeyError(f"H5 file {f} does not contain 'features' dataset")
                
                h5_arrays.append(file_handle['features'][:])
        
        np_array = np.concatenate(h5_arrays, axis=0)
        logging.info(f"Rank 0: Concatenated numpy array shape: {np_array.shape}")
        
        # Store to the same dir as the first H5
        arrow_filename = os.path.join(os.path.dirname(h5_filenames[0]), os.path.basename(arrow_filename))
        logging.info(f"Rank 0: Writing Arrow IPC file: {arrow_filename}")
        np_array_to_arrow_ipc(np_array, arrow_filename, chunk_size, file_format)
        logging.info(f"Rank 0: Wrote Arrow IPC file: {arrow_filename}")
        
    except Exception as e:
        logging.error(f"Rank 0: Error converting H5s (features) to Arrow: {str(e)}", exc_info=True)
        raise
    finally:
        dist.barrier()


class ArrowColumnView:
    """A view on a single column of an Arrow IPC file. Does not load entire column."""
    def __init__(self, reader: Union[ipc.RecordBatchFileReader, ipc.RecordBatchStreamReader], 
                 colname: str):
        self.reader = reader
        self.colname = colname
        self.schema = reader.schema
        
        # Validate column exists
        if colname not in self.schema.names:
            raise KeyError(f"Column '{colname}' not found in Arrow file. Available columns: {self.schema.names}")
        
        # Precompute row group (record batch) offsets for fast lookup
        self.batch_offsets = [0]
        for i in range(reader.num_record_batches):
            batch = reader.get_batch(i)
            self.batch_offsets.append(self.batch_offsets[-1] + batch.num_rows)
        
        self.num_rows = self.batch_offsets[-1]
        self.col_idx = self.schema.get_field_index(colname)

    def __len__(self) -> int:
        return self.num_rows

    def __getitem__(self, idx: int) -> Union[int, float, str, np.ndarray]:
        """Get value at specific index without loading entire column"""
        if idx < 0 or idx >= self.num_rows:
            raise IndexError(f"Index {idx} out of bounds for column with {self.num_rows} rows")
        
        # Find which record batch contains the index
        batch_idx = np.searchsorted(self.batch_offsets, idx, side='right') - 1
        local_idx = idx - self.batch_offsets[batch_idx]
        
        # Read only the needed record batch and column
        batch = self.reader.get_batch(batch_idx)
        column = batch.column(self.col_idx)
        
        # Convert to Python object (handles all Arrow types)
        return column[local_idx].as_py()

    def get_batch(self, batch_idx: int) -> pa.Array:
        """Get entire column batch for efficient batch processing"""
        if batch_idx < 0 or batch_idx >= self.reader.num_record_batches:
            raise IndexError(f"Batch index {batch_idx} out of bounds")
        
        batch = self.reader.get_batch(batch_idx)
        return batch.column(self.col_idx)

    def get_slice(self, start: int, end: int) -> pa.Array:
        """Get slice of column [start:end] without loading entire column"""
        if start < 0 or end > self.num_rows or start >= end:
            raise ValueError(f"Invalid slice [{start}:{end}] for column with {self.num_rows} rows")
        
        # Find all batches that overlap with the slice
        start_batch = np.searchsorted(self.batch_offsets, start, side='right') - 1
        end_batch = np.searchsorted(self.batch_offsets, end, side='right') - 1
        
        slices = []
        for batch_idx in range(start_batch, end_batch + 1):
            batch = self.reader.get_batch(batch_idx)
            col = batch.column(self.col_idx)
            
            # Calculate local slice within this batch
            batch_start = self.batch_offsets[batch_idx]
            batch_end = self.batch_offsets[batch_idx + 1]
            
            slice_start = max(start - batch_start, 0)
            slice_end = min(end - batch_start, batch.num_rows)
            
            slices.append(col.slice(slice_start, slice_end - slice_start))
        
        # Concatenate slices if needed
        if len(slices) == 1:
            return slices[0]
        return pa.chunked_array(slices).combine_chunks()


class ArrowDataset:
    """Dataset for Arrow IPC file with per-column view and per-row random access. Memory efficient."""
    def __init__(self, arrow_file: str):
        """
        Args:
            arrow_file: Path to Arrow IPC file (.arrow for stream format, .arrows for file format)
        """
        if not os.path.exists(arrow_file):
            raise FileNotFoundError(f"Arrow file not found: {arrow_file}")
        
        # Auto-detect file format (stream vs file)
        try:
            # Try file format first
            self.reader = ipc.RecordBatchFileReader(pa.memory_map(arrow_file, 'r'))
            self.format = 'file'
        except:
            try:
                # Then try stream format
                self.reader = ipc.RecordBatchStreamReader(pa.memory_map(arrow_file, 'r'))
                self.format = 'stream'
            except Exception as e:
                raise ValueError(f"Could not read Arrow file. Not a valid IPC format: {str(e)}")
        
        self.schema = self.reader.schema
        self.columns = self.schema.names
        
        # Precompute batch offsets for fast row lookup
        self.batch_offsets = [0]
        for i in range(self.reader.num_record_batches):
            batch = self.reader.get_batch(i)
            self.batch_offsets.append(self.batch_offsets[-1] + batch.num_rows)
        
        self.num_rows = self.batch_offsets[-1]
        self.num_columns = len(self.columns)
        self.shape = (self.num_rows, self.num_columns)

    # def __del__(self):
    #     """Clean up reader resources"""
    #     pass
    #     # if hasattr(self, 'reader'):
    #     #     self.reader.close()

    def __len__(self) -> int:
        return self.num_rows

    def __getitem__(self, key: Union[str, int]) -> Union[ArrowColumnView, np.ndarray]:
        """
        Dual-purpose indexing:
        - str: Return column view (memory efficient)
        - int: Return row as numpy array
        """
        if isinstance(key, str):
            # Return column view
            return ArrowColumnView(self.reader, key)
        
        elif isinstance(key, int):
            # Return single row as numpy array
            idx = key
            if idx < 0 or idx >= self.num_rows:
                raise IndexError(f"Row index {idx} out of bounds for dataset with {self.num_rows} rows")
            
            # Find which record batch contains the row
            batch_idx = np.searchsorted(self.batch_offsets, idx, side='right') - 1
            local_idx = idx - self.batch_offsets[batch_idx]
            
            # Read only the needed record batch
            batch = self.reader.get_batch(batch_idx)
            
            # Convert row to numpy array (preserves data types)
            row_data = []
            for col_idx in range(self.num_columns):
                col = batch.column(col_idx)
                row_data.append(col[local_idx].as_py())
            
            return np.array(row_data, dtype=self._get_numpy_dtype())
        
        else:
            raise TypeError(f"Index must be str (column name) or int (row index), got {type(key)}")

    def _get_numpy_dtype(self) -> np.dtype:
        """Infer common numpy dtype for the dataset (handles mixed types by using object dtype)"""
        dtypes = [field.type.to_pandas_dtype() for field in self.schema]
        if all(dtype == dtypes[0] for dtype in dtypes):
            return dtypes[0]
        return np.object_

    def get_batch(self, batch_idx: int) -> pa.RecordBatch:
        """Get entire record batch for efficient batch processing"""
        if batch_idx < 0 or batch_idx >= self.reader.num_record_batches:
            raise IndexError(f"Batch index {batch_idx} out of bounds. Total batches: {self.reader.num_record_batches}")
        
        return self.reader.get_batch(batch_idx)

    def get_row_slice(self, start: int, end: int) -> pd.DataFrame:
        """Get slice of rows [start:end] as DataFrame (memory efficient)"""
        if start < 0 or end > self.num_rows or start >= end:
            raise ValueError(f"Invalid row slice [{start}:{end}] for dataset with {self.num_rows} rows")
        
        # Collect all batches that overlap with the slice
        start_batch = np.searchsorted(self.batch_offsets, start, side='right') - 1
        end_batch = np.searchsorted(self.batch_offsets, end, side='right') - 1
        
        batches = []
        for batch_idx in range(start_batch, end_batch + 1):
            batch = self.reader.get_batch(batch_idx)
            batch_start = self.batch_offsets[batch_idx]
            batch_end = self.batch_offsets[batch_idx + 1]
            
            # Calculate slice within this batch
            slice_start = max(start - batch_start, 0)
            slice_end = min(end - batch_start, batch.num_rows)
            
            sliced_batch = batch.slice(slice_start, slice_end - slice_start)
            batches.append(sliced_batch)
        
        # Combine batches and convert to DataFrame
        table = pa.Table.from_batches(batches)
        return table.to_pandas()

    def get_column_dtype(self, colname: str) -> pa.DataType:
        """Get Arrow data type of a column"""
        return self.schema.field(colname).type

    def close(self):
        """Explicitly close the reader"""
        # self.reader.close()
        pass
