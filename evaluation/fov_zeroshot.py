"""Prompt-ensemble zero-shot evaluation for 12 FOV tasks."""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from .common import (
    autocast_context,
    build_zero_shot_classifier,
    load_open_clip_model,
    load_prompts,
    load_task_config,
    model_logit_scale,
    write_rows,
)

EXPECTED_FOV_TASKS = {
    "CRC-100K",
    "CRC-MSI",
    "RenalCell",
    "Osteo",
    "TCGA-UT",
    "SICAP",
    "BACH",
    "SkinCancer",
    "Databiox",
    "PatchCamelyon",
    "ColonPath",
    "BRACS",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-config")
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--text-batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument("--output", default="fov_zeroshot_results.csv")
    return parser.parse_args()


def evaluate_task(
    name,
    metadata,
    model,
    tokenizer,
    preprocess,
    device,
    args,
) -> dict[str, float | int | str]:
    from sklearn.metrics import balanced_accuracy_score, f1_score

    dataset = ImageFolder(metadata["data_source"], transform=preprocess)
    prompt_map, templates = load_prompts(metadata["prompt_file"])
    missing_prompts = sorted(set(dataset.classes) - set(prompt_map))
    unused_prompts = sorted(set(prompt_map) - set(dataset.classes))
    if missing_prompts or unused_prompts:
        raise ValueError(
            f"{name}: prompt keys must match ImageFolder class directories; "
            f"missing={missing_prompts}, unused={unused_prompts}"
        )
    classifier = build_zero_shot_classifier(
        model,
        tokenizer,
        [prompt_map[class_key] for class_key in dataset.classes],
        templates,
        device=device,
        precision=args.precision,
        text_batch_size=args.text_batch_size,
    )
    loader_kwargs = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    if args.workers > 0:
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(dataset, **loader_kwargs)

    predictions = []
    targets = []
    scale = model_logit_scale(model)
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device=device, non_blocking=True)
            if device.type == "cuda":
                images = images.contiguous(memory_format=torch.channels_last)
            with autocast_context(device, args.precision):
                features = model.encode_image(images, normalize=True)
                logits = scale * (features @ classifier)
            predictions.append(logits.argmax(dim=1).cpu())
            targets.append(labels)

    target = torch.cat(targets).numpy()
    prediction = torch.cat(predictions).numpy()
    return {
        "task_name": name,
        "balanced_accuracy": float(balanced_accuracy_score(target, prediction)),
        "weighted_f1": float(f1_score(target, prediction, average="weighted")),
        "num_samples": len(dataset),
    }


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.workers < 0:
        raise ValueError("batch-size must be positive and workers must be non-negative")
    device = torch.device(args.device)
    tasks = load_task_config(
        args.config,
        EXPECTED_FOV_TASKS,
        selected_tasks=args.tasks,
        path_fields=("data_source", "prompt_file"),
    )
    model, tokenizer, preprocess = load_open_clip_model(
        args.model_name,
        args.checkpoint,
        device=device,
        precision=args.precision,
        model_config=args.model_config,
    )
    rows = []
    for name, metadata in tasks.items():
        row = evaluate_task(name, metadata, model, tokenizer, preprocess, device, args)
        print(row)
        rows.append(row)
    write_rows(args.output, rows)


if __name__ == "__main__":
    main()
