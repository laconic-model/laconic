"""Model, configuration, and prompt utilities for evaluation."""

from __future__ import annotations

import csv
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_UNRESOLVED_VARIABLE = re.compile(r"\$\{[^}]+\}|\$[A-Za-z_][A-Za-z0-9_]*|%[^%]+%")


def resolve_path(value: str, base_dir: Path) -> Path:
    """Resolve a config path while rejecting unresolved environment variables."""

    if not isinstance(value, str) or not value:
        raise ValueError("Configured paths must be non-empty strings")
    expanded = os.path.expandvars(value)
    if _UNRESOLVED_VARIABLE.search(expanded):
        raise ValueError(f"Unresolved environment variable in configured path: {value}")
    path = Path(expanded).expanduser()
    return path.resolve() if path.is_absolute() else (base_dir / path).resolve()


def load_task_config(
    config_path: str | Path,
    expected_tasks: Iterable[str],
    *,
    selected_tasks: Sequence[str] | None = None,
    path_fields: Sequence[str] = (),
) -> dict[str, dict[str, Any]]:
    """Load a task config and resolve its path fields."""

    path = Path(config_path).expanduser().resolve()
    with path.open(encoding="utf-8") as handle:
        config = json.load(handle)
    tasks = config.get("tasks")
    if not isinstance(tasks, dict):
        raise TypeError("Evaluation config must contain a 'tasks' object")

    expected = set(expected_tasks)
    supplied = set(tasks)
    missing = sorted(expected - supplied)
    unknown = sorted(supplied - expected)
    if missing or unknown:
        raise ValueError(
            f"Config task set does not match the paper; missing={missing}, unknown={unknown}"
        )

    selected = list(selected_tasks) if selected_tasks else list(tasks)
    invalid_selected = sorted(set(selected) - expected)
    if invalid_selected:
        raise ValueError(f"Unknown selected tasks: {invalid_selected}")

    resolved: dict[str, dict[str, Any]] = {}
    for name in selected:
        item = tasks[name]
        if not isinstance(item, dict):
            raise TypeError(f"Task {name!r} must be an object")
        item = dict(item)
        for field in path_fields:
            if field not in item:
                raise ValueError(f"Task {name!r} is missing required field {field!r}")
            item[field] = resolve_path(item[field], path.parent)
        resolved[name] = item
    return resolved


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def load_open_clip_model(
    model_name: str,
    checkpoint: str,
    *,
    device: torch.device,
    precision: str,
    model_config: str | None = None,
):
    """Load an OpenCLIP or LACONIC model."""

    import open_clip

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if not checkpoint:
        raise ValueError("A pretrained checkpoint path or OpenCLIP tag is required")
    if model_config:
        open_clip.add_model_config(Path(model_config).expanduser().resolve())
    factory_precision = {
        "fp32": "fp32",
        "fp16": "amp",
        "bf16": "amp_bfloat16",
    }[precision]
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=checkpoint,
        precision=factory_precision,
        device=device,
        deterministic_preprocess=True,
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    return model.eval(), tokenizer, preprocess


def load_prompts(prompt_path: str | Path) -> tuple[dict[str, list[str]], list[str]]:
    """Read a CONCH/MI-Zero prompt JSON file."""

    with Path(prompt_path).open(encoding="utf-8") as handle:
        content = json.load(handle)
    prompts = content.get("0", content)
    classnames = prompts.get("classnames")
    templates = prompts.get("templates")
    if not isinstance(classnames, dict) or not classnames:
        raise ValueError(f"Prompt file {prompt_path} has no classnames mapping")
    if not isinstance(templates, list) or not templates:
        raise ValueError(f"Prompt file {prompt_path} has no templates list")

    normalized: dict[str, list[str]] = {}
    for key, values in classnames.items():
        if isinstance(values, str):
            values = [values]
        if (
            not isinstance(values, list)
            or not values
            or not all(isinstance(value, str) and value for value in values)
        ):
            raise ValueError(f"Invalid prompt synonyms for class {key!r}")
        normalized[str(key)] = values
    if not all(isinstance(template, str) and template for template in templates):
        raise ValueError("Prompt templates must be non-empty strings")
    return normalized, templates


def _format_prompt(template: str, classname: str) -> str:
    if "CLASSNAME" in template:
        return template.replace("CLASSNAME", classname)
    if "{}" in template:
        return template.format(classname)
    raise ValueError(
        "Each prompt template must contain either 'CLASSNAME' or '{}' as a placeholder"
    )


def build_zero_shot_classifier(
    model,
    tokenizer,
    classnames: Sequence[Sequence[str]],
    templates: Sequence[str],
    *,
    device: torch.device,
    precision: str,
    text_batch_size: int = 256,
) -> torch.Tensor:
    """Encode prompts in batches and average them within each class."""

    if text_batch_size <= 0:
        raise ValueError("text_batch_size must be positive")
    prompts: list[str] = []
    spans: list[tuple[int, int]] = []
    for synonyms in classnames:
        if not synonyms:
            raise ValueError("Every class must contain at least one synonym")
        start = len(prompts)
        prompts.extend(
            _format_prompt(template, synonym)
            for synonym in synonyms
            for template in templates
        )
        spans.append((start, len(prompts)))

    encoded_batches = []
    with torch.inference_mode():
        for start in range(0, len(prompts), text_batch_size):
            tokens = tokenizer(prompts[start : start + text_batch_size])
            if not isinstance(tokens, torch.Tensor):
                raise TypeError("The OpenCLIP tokenizer must return a tensor")
            tokens = tokens.to(device=device, non_blocking=True)
            with autocast_context(device, precision):
                features = model.encode_text(tokens, normalize=True)
            encoded_batches.append(features.float())

    encoded = torch.cat(encoded_batches, dim=0)
    weights = [
        F.normalize(encoded[start:stop].mean(dim=0), dim=0) for start, stop in spans
    ]
    return torch.stack(weights, dim=1)


def model_logit_scale(model) -> torch.Tensor:
    scale = getattr(model, "logit_scale", None)
    if scale is None:
        return torch.tensor(1.0, device=next(model.parameters()).device)
    return scale.detach().float().exp().clamp(max=100.0)


def write_rows(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise ValueError("No evaluation rows to write")
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["task_name"]
    fieldnames.extend(
        sorted({key for row in rows for key in row if key != "task_name"})
    )
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
