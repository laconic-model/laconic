"""Batched GPU FAISS retrieval into a rank-preserving HDF5 matrix."""

from __future__ import annotations

import argparse
import time

import h5py

from data_prepare.feature_io import feature_block_to_float32


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query-features-h5", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--output-h5", required=True)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--use-float16", action="store_true")
    parser.add_argument("--store-distances", action="store_true")
    return parser.parse_args()


def _load_faiss():
    try:
        import faiss
    except ImportError as error:
        raise RuntimeError(
            "FAISS is required for retrieval; install a server-compatible build"
        ) from error
    return faiss


def _move_to_gpu(faiss, index, gpu_id: int, use_float16: bool):
    resources = faiss.StandardGpuResources()
    options = faiss.GpuClonerOptions()
    options.useFloat16 = use_float16
    return faiss.index_cpu_to_gpu(resources, gpu_id, index, options), resources


def main():
    args = parse_args()
    if args.k < 1:
        raise ValueError("k must be positive")
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    faiss = _load_faiss()
    started = time.perf_counter()
    index = faiss.read_index(args.index)
    if args.k > index.ntotal:
        raise ValueError("k exceeds the number of indexed anchor features")
    resources = None
    if args.device.startswith("cuda"):
        index, resources = _move_to_gpu(faiss, index, args.gpu_id, args.use_float16)

    with (
        h5py.File(args.query_features_h5, "r") as source,
        h5py.File(args.output_h5, "w") as output,
    ):
        features = source["features"]
        rows = len(features)
        if rows == 0:
            raise ValueError("query feature file is empty")
        indices_output = output.create_dataset(
            "top_k_indices",
            shape=(rows, args.k),
            dtype="int32",
            chunks=(min(args.batch_size, rows), args.k),
            compression="lzf",
        )
        distances_output = None
        if args.store_distances:
            distances_output = output.create_dataset(
                "top_k_distances",
                shape=(rows, args.k),
                dtype="float32",
                chunks=(min(args.batch_size, rows), args.k),
                compression="lzf",
            )

        for start in range(0, rows, args.batch_size):
            stop = min(start + args.batch_size, rows)
            block = feature_block_to_float32(features, start, stop)
            faiss.normalize_L2(block)
            distances, indices = index.search(block, args.k)
            indices_output[start:stop] = indices
            if distances_output is not None:
                distances_output[start:stop] = distances

        output.attrs["k"] = args.k
        output.attrs["metric"] = "cosine_inner_product"

    del resources
    elapsed = time.perf_counter() - started
    print(f"queried_rows={rows} k={args.k} elapsed_seconds={elapsed:.1f}")


if __name__ == "__main__":
    main()
