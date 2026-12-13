#!/usr/bin/env bash
set -euo pipefail

: "${ANCHOR_MANIFEST:?Set ANCHOR_MANIFEST}"
: "${ANCHOR_IMAGE_ROOT:?Set ANCHOR_IMAGE_ROOT}"
: "${ANCHOR_FEATURES:?Set ANCHOR_FEATURES}"
: "${UNLABELED_MANIFEST:?Set UNLABELED_MANIFEST}"
: "${UNLABELED_IMAGE_ROOT:?Set UNLABELED_IMAGE_ROOT}"
: "${UNLABELED_FEATURES:?Set UNLABELED_FEATURES}"
: "${TOPK_H5:?Set TOPK_H5}"
: "${OPENAI_CLIP_CHECKPOINT:?Set OPENAI_CLIP_CHECKPOINT}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" --module training.main \
  --dataset-type csv \
  --train-data "$ANCHOR_MANIFEST" \
  --csv-img-key filepath \
  --csv-caption-key caption \
  --csv-separator , \
  --csv-suffix "$ANCHOR_IMAGE_ROOT" \
  --laconic \
  --laconic-image-manifest "$UNLABELED_MANIFEST" \
  --laconic-image-prefix "$UNLABELED_IMAGE_ROOT" \
  --laconic-topk-h5 "$TOPK_H5" \
  --assist-feature-h5 "$UNLABELED_FEATURES" \
  --assist-feature-h5-image-text-pairs "$ANCHOR_FEATURES" \
  --laconic-caption-neighbors 32 \
  --laconic-hrg-k 5 \
  --laconic-tau 0.8 \
  --laconic-lambda 1 \
  --laconic-gw-epsilon 0.05 \
  --laconic-gw-iterations 5 \
  --model ViT-B-16 \
  --pretrained "openai:${OPENAI_CLIP_CHECKPOINT}" \
  --epochs 15 \
  --batch-size "${BATCH_SIZE:-512}" \
  --workers "${WORKERS:-8}" \
  --lr 1e-5 \
  --lr-scheduler const \
  --warmup-ratio 0.03 \
  --beta1 0.9 \
  --beta2 0.98 \
  --wd 0.1 \
  --eps 1e-6 \
  --precision amp_bfloat16 \
  --gather-with-grad \
  --save-frequency 1 \
  --name "${RUN_NAME:-laconic_b16}"
