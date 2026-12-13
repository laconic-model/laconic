"""Streaming MI-Zero top-j evaluation for five WSI tasks."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data_prepare.feature_io import feature_block_to_float32

from .common import (
    autocast_context,
    build_zero_shot_classifier,
    load_open_clip_model,
    load_prompts,
    load_task_config,
    model_logit_scale,
    write_rows,
)

EXPECTED_WSI_TASKS = {"COAD", "RCC", "BRCA", "LUNG", "BRACS"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-config")
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--top-j", type=int, default=100)
    parser.add_argument("--feature-chunk-size", type=int, default=8192)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--output", default="wsi_zeroshot_results.csv")
    return parser.parse_args()


def merge_topj(
    current: torch.Tensor | None, logits: torch.Tensor, top_j: int
) -> torch.Tensor:
    """Retain only the largest j patch scores for every class."""

    candidates = logits if current is None else torch.cat((current, logits), dim=0)
    keep = min(top_j, candidates.shape[0])
    return candidates.topk(keep, dim=0, sorted=False).values


def stream_slide_scores(
    feature_path: Path,
    classifier: torch.Tensor,
    *,
    feature_key: str,
    top_j: int,
    chunk_size: int,
    device: torch.device,
    precision: str,
) -> torch.Tensor:
    """Read one slide in chunks and aggregate class-wise top-j scores on GPU."""

    top_values = None
    with h5py.File(feature_path, "r") as handle:
        if feature_key not in handle:
            raise KeyError(f"{feature_path} has no dataset {feature_key!r}")
        features = handle[feature_key]
        if features.ndim != 2 or len(features) == 0:
            raise ValueError(
                f"{feature_path} must contain a non-empty 2D feature matrix"
            )
        for start in range(0, len(features), chunk_size):
            stop = min(start + chunk_size, len(features))
            block = feature_block_to_float32(features, start, stop)
            tensor = torch.from_numpy(np.ascontiguousarray(block))
            if device.type == "cuda":
                tensor = tensor.pin_memory()
            tensor = tensor.to(device=device, non_blocking=True)
            tensor = F.normalize(tensor.float(), dim=1)
            with autocast_context(device, precision):
                logits = tensor @ classifier
            top_values = merge_topj(top_values, logits.float(), top_j)
    assert top_values is not None
    return top_values.mean(dim=0)


def _validate_label_map(name: str, label_map) -> dict[str, int]:
    if not isinstance(label_map, dict) or not label_map:
        raise ValueError(f"{name}: label_map must be a non-empty object")
    normalized = {str(key): int(value) for key, value in label_map.items()}
    expected = list(range(len(normalized)))
    if sorted(normalized.values()) != expected:
        raise ValueError(f"{name}: label_map values must be contiguous from zero")
    return normalized


def _roc_auc(target: np.ndarray, probability: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    try:
        if probability.shape[1] == 2:
            return float(roc_auc_score(target, probability[:, 1]))
        return float(
            roc_auc_score(
                target,
                probability,
                labels=np.arange(probability.shape[1]),
                multi_class="ovo",
                average="macro",
            )
        )
    except ValueError:
        return float("nan")


def evaluate_task(name, metadata, model, tokenizer, device, args):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    label_map = _validate_label_map(name, metadata.get("label_map"))
    index_col = metadata.get("index_col", "slide_id")
    target_col = metadata.get("target_col", "label")
    feature_key = metadata.get("feature_key", "features")
    frame = pd.read_csv(metadata["csv_file"], dtype={index_col: str})
    for column in (index_col, target_col):
        if column not in frame:
            raise ValueError(f"{name}: CSV is missing column {column!r}")

    prompt_map, templates = load_prompts(metadata["prompt_file"])
    class_keys = [key for key, _ in sorted(label_map.items(), key=lambda item: item[1])]
    missing_prompts = sorted(set(class_keys) - set(prompt_map))
    if missing_prompts:
        raise ValueError(f"{name}: prompt file is missing classes {missing_prompts}")
    classifier = build_zero_shot_classifier(
        model,
        tokenizer,
        [prompt_map[key] for key in class_keys],
        templates,
        device=device,
        precision=args.precision,
        text_batch_size=args.text_batch_size,
    )
    scale = model_logit_scale(model).cpu()

    scores = []
    targets = []
    for slide_value, label_value in frame[[index_col, target_col]].itertuples(
        index=False, name=None
    ):
        slide_id = str(slide_value)
        raw_label = str(label_value)
        if raw_label not in label_map:
            raise ValueError(
                f"{name}: unknown label {raw_label!r} for slide {slide_id!r}"
            )
        feature_path = metadata["feature_root"] / f"{slide_id}.h5"
        if not feature_path.is_file():
            raise FileNotFoundError(
                f"Missing feature file for task {name}, slide {slide_id}"
            )
        scores.append(
            stream_slide_scores(
                feature_path,
                classifier,
                feature_key=feature_key,
                top_j=args.top_j,
                chunk_size=args.feature_chunk_size,
                device=device,
                precision=args.precision,
            ).cpu()
        )
        targets.append(label_map[raw_label])

    score = torch.stack(scores) * scale
    probability = score.softmax(dim=1).numpy()
    target = np.asarray(targets, dtype=np.int64)
    prediction = score.argmax(dim=1).numpy()
    return {
        "task_name": name,
        "accuracy": float(accuracy_score(target, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(target, prediction)),
        "weighted_f1": float(f1_score(target, prediction, average="weighted")),
        "roc_auc": _roc_auc(target, probability),
        "top_j": int(args.top_j),
        "num_slides": len(frame),
    }


def main() -> None:
    args = parse_args()
    if args.top_j <= 0 or args.feature_chunk_size <= 0:
        raise ValueError("top-j and feature-chunk-size must be positive")
    device = torch.device(args.device)
    tasks = load_task_config(
        args.config,
        EXPECTED_WSI_TASKS,
        selected_tasks=args.tasks,
        path_fields=("feature_root", "prompt_file", "csv_file"),
    )
    model, tokenizer, _ = load_open_clip_model(
        args.model_name,
        args.checkpoint,
        device=device,
        precision=args.precision,
        model_config=args.model_config,
    )
    rows = []
    for name, metadata in tasks.items():
        row = evaluate_task(name, metadata, model, tokenizer, device, args)
        print(row)
        rows.append(row)
    write_rows(args.output, rows)


if __name__ == "__main__":
    main()
