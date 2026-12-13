"""Build an exact cosine FAISS index from chunked HDF5 features."""

from __future__ import annotations

import argparse
import time

import h5py

from data_prepare.feature_io import feature_block_to_float32


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-h5", required=True)
    parser.add_argument("--output-index", required=True)
    parser.add_argument("--batch-size", type=int, default=65536)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--use-float16", action="store_true")
    return parser.parse_args()


def _load_faiss():
    try:
        import faiss
    except ImportError as error:
        raise RuntimeError(
            "FAISS is required to build the retrieval index; install a server-compatible build"
        ) from error
    return faiss


def _gpu_index(faiss, cpu_index, gpu_id: int, use_float16: bool):
    resources = faiss.StandardGpuResources()
    options = faiss.GpuClonerOptions()
    options.useFloat16 = use_float16
    return faiss.index_cpu_to_gpu(resources, gpu_id, cpu_index, options), resources


def main():
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    faiss = _load_faiss()
    started = time.perf_counter()
    using_gpu = args.device.startswith("cuda")
    resources = None
    with h5py.File(args.features_h5, "r") as handle:
        features = handle["features"]
        if len(features) == 0:
            raise ValueError("feature file is empty")
        dimension = features.shape[1]
        index = faiss.IndexFlatIP(dimension)
        if using_gpu:
            index, resources = _gpu_index(faiss, index, args.gpu_id, args.use_float16)

        for start in range(0, len(features), args.batch_size):
            block = feature_block_to_float32(features, start, start + args.batch_size)
            faiss.normalize_L2(block)
            index.add(block)

    if using_gpu:
        index = faiss.index_gpu_to_cpu(index)
    del resources
    faiss.write_index(index, args.output_index)
    elapsed = time.perf_counter() - started
    print(
        f"indexed_rows={index.ntotal} dimension={index.d} elapsed_seconds={elapsed:.1f}"
    )


if __name__ == "__main__":
    main()
