"""Compact HDF5 feature encoding shared by extraction and FAISS scripts."""

from __future__ import annotations

import numpy as np
import torch


def tensor_to_storage(features: torch.Tensor, storage_dtype: str) -> np.ndarray:
    """Move a feature batch to CPU in an HDF5-compatible representation."""

    if storage_dtype == "bfloat16":
        encoded = features.detach().to(torch.bfloat16).view(torch.int16).cpu().numpy()
        return encoded.view(np.uint16)
    if storage_dtype == "float16":
        return features.detach().to(torch.float16).cpu().numpy()
    if storage_dtype == "float32":
        return features.detach().float().cpu().numpy()
    raise ValueError(f"unsupported feature storage dtype: {storage_dtype}")


def feature_block_to_float32(dataset, start: int, stop: int) -> np.ndarray:
    """Read a feature block, including packed uint16 bfloat16 files."""

    block = np.asarray(dataset[start:stop])
    storage_dtype = dataset.attrs.get("storage_dtype", "")
    if isinstance(storage_dtype, bytes):
        storage_dtype = storage_dtype.decode("ascii")
    if storage_dtype == "bfloat16" or block.dtype == np.uint16:
        bits = np.ascontiguousarray(block).astype(np.uint32) << 16
        return bits.view(np.float32)
    return np.asarray(block, dtype=np.float32)
