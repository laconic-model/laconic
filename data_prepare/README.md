# Offline retrieval-data preparation

This directory creates the aligned artifacts consumed by LACONIC training:

1. memory-mapped manifests for large CSV collections;
2. frozen UNI2-h features for the captioned anchor manifest;
3. frozen UNI2-h features for the unlabeled manifest;
4. top-32 anchor indices for every unlabeled image.

The scripts use the standard Hugging Face client configuration and accept data locations as command-line arguments.

## Environment

Install the root requirements, then install a FAISS build appropriate for the server. The retrieval scripts use `faiss.StandardGpuResources` when `--device` is a CUDA device and otherwise fall back to the CPU index.

## 1. Convert large CSV shards to Arrow IPC

Small CSV files remain supported directly. For the full corpus, convert each CSV shard to Arrow IPC file format without loading all rows into memory:

```bash
python -m data_prepare.csv_to_arrow \
  --input-csv "$MANIFEST_SHARD_PATTERN" \
  --output-dir "$MANIFEST_ARROW_DIR" \
  --columns filepath caption \
  --chunk-rows 1000000
```

For an unlabeled manifest without a caption column, pass only `filepath`. Training and feature extraction accept either one `.arrows` file or `shards:<arrow-directory>:all`. Arrow stream files are not used because they do not support efficient record-batch random access.

## 2. Extract frozen UNI2-h features

Run once for each side of the retrieval database:

```bash
python -m data_prepare.extract_uni2h_features \
  --input-manifest "$ANCHOR_MANIFEST" \
  --image-root "$ANCHOR_IMAGE_ROOT" \
  --output-h5 "$ANCHOR_FEATURES" \
  --batch-size 1024 --workers 8 --device cuda

python -m data_prepare.extract_uni2h_features \
  --input-manifest "$UNLABELED_MANIFEST" \
  --image-root "$UNLABELED_IMAGE_ROOT" \
  --output-h5 "$UNLABELED_FEATURES" \
  --batch-size 1024 --workers 8 --device cuda
```

Features are appended to a chunked HDF5 dataset instead of being retained in host memory. Manifest order is preserved exactly; this order defines the shared training index space.

The default HDF5 storage is bfloat16 encoded as `uint16`, because HDF5 has no native bfloat16 type. The FAISS scripts decode it to float32 by vectorized bit conversion. Use `--storage-dtype float32` only when the extra storage is acceptable.

For very large corpora, split the input CSV and produce `part_000.h5`, `part_001.h5`, and so on. Training accepts `shards:<feature-directory>:all`.

## 3. Build the anchor FAISS index

```bash
python -m data_prepare.build_faiss_index \
  --features-h5 "$ANCHOR_FEATURES" \
  --output-index "$ANCHOR_INDEX" \
  --device cuda --batch-size 65536
```

The script L2-normalizes each feature chunk and builds an exact inner-product index. Inner product over unit vectors gives cosine-similarity ordering.

## 4. Retrieve ranked top-32 captions

```bash
python -m data_prepare.retrieve_topk \
  --query-features-h5 "$UNLABELED_FEATURES" \
  --index "$ANCHOR_INDEX" \
  --output-h5 "$TOPK_H5" \
  --k 32 --batch-size 65536 --device cuda
```

Each FAISS call receives an entire feature block. The default output contains only rank-ordered int32 `top_k_indices`, which is the artifact used by training. Add `--store-distances` when similarity values are also needed. Training preserves FAISS rank order when concatenating captions; no random selection or permutation is performed.

## Integrity requirements

- Anchor feature rows must equal anchor manifest rows.
- Unlabeled feature and top-k rows must equal unlabeled manifest rows.
- Every top-k index must address the anchor manifest.
- The same UNI2-h checkpoint and preprocessing configuration must be used on both sides.
- Do not merge HDF5 shards in an order different from their manifest shards.
