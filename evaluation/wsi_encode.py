"""Encode configured WSI regions into incremental HDF5 feature files."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from data_prepare.feature_io import tensor_to_storage

from .common import autocast_context, load_open_clip_model, load_task_config
from .wsi_zeroshot import EXPECTED_WSI_TASKS


class SlideRegionsDataset(Dataset):
    """Open a slide lazily inside each DataLoader worker."""

    def __init__(self, coords, level, image_size, filepath, transform):
        self.coords = np.asarray(coords)
        self.level = int(level)
        self.image_size = int(image_size)
        self.filepath = str(filepath)
        self.transform = transform
        self._slide = None

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, index: int):
        if self._slide is None:
            import openslide

            self._slide = openslide.OpenSlide(self.filepath)
        x, y = (int(value) for value in self.coords[index])
        image = self._slide.read_region(
            (x, y), self.level, (self.image_size, self.image_size)
        ).convert("RGB")
        return index, self.transform(image)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_slide"] = None
        return state

    def __del__(self):
        if self._slide is not None:
            self._slide.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model-config")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--wsi-lookup-csv", required=True)
    parser.add_argument("--wsi-root")
    parser.add_argument("--region-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--lookup-slide-column", default="slide_id")
    parser.add_argument("--lookup-path-column", default="filepath")
    parser.add_argument("--task-slide-column", default="slide_id")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="bf16")
    parser.add_argument(
        "--storage-dtype",
        choices=("float32", "float16", "bfloat16"),
        default="float32",
    )
    parser.add_argument("--coordinate-scale", type=float, default=256.0)
    parser.add_argument("--shard-rank", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _resolve_data_path(value: str, base: Path) -> Path:
    path = Path(os.path.expandvars(value)).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _storage_numpy_dtype(name: str):
    return {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.uint16,
    }[name]


def encode_slide(
    model,
    preprocess,
    slide_path: Path,
    region_path: Path,
    output_path: Path,
    *,
    device: torch.device,
    args,
) -> int:
    with h5py.File(region_path, "r") as handle:
        for key in ("actual_coords", "virtual_coords", "level", "patch_step"):
            if key not in handle:
                raise KeyError(f"{region_path} has no dataset {key!r}")
        actual_coords = handle["actual_coords"][:]
        virtual_coords = handle["virtual_coords"][:]
        level = int(handle["level"][()])
        image_size = int(handle["patch_step"][()])
    if len(actual_coords) == 0:
        raise ValueError(f"No regions found in {region_path}")

    dataset = SlideRegionsDataset(
        actual_coords, level, image_size, slide_path, preprocess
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

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    written = 0
    try:
        with h5py.File(temporary, "w") as output:
            feature_dataset = None
            with torch.inference_mode():
                for indices, images in loader:
                    images = images.to(device=device, non_blocking=True)
                    if device.type == "cuda":
                        images = images.contiguous(memory_format=torch.channels_last)
                    with autocast_context(device, args.precision):
                        features = model.encode_image(images, normalize=False)
                    stored = tensor_to_storage(features.float(), args.storage_dtype)
                    if feature_dataset is None:
                        feature_dataset = output.create_dataset(
                            "features",
                            shape=(len(dataset), stored.shape[1]),
                            dtype=_storage_numpy_dtype(args.storage_dtype),
                            chunks=(
                                min(args.batch_size, len(dataset)),
                                stored.shape[1],
                            ),
                        )
                        feature_dataset.attrs["storage_dtype"] = args.storage_dtype
                    rows = indices.numpy()
                    feature_dataset[rows] = stored
                    written += len(rows)
            if feature_dataset is None or written != len(dataset):
                raise RuntimeError(
                    f"Encoded {written} of {len(dataset)} regions for {slide_path.name}"
                )
            output.create_dataset(
                "coords", data=virtual_coords / float(args.coordinate_scale)
            )
            output.attrs["model_name"] = args.model_name
            output.attrs["rows"] = written
        os.replace(temporary, output_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return written


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.workers < 0:
        raise ValueError("batch-size must be positive and workers must be non-negative")
    if not 0 <= args.shard_rank < args.num_shards:
        raise ValueError("shard-rank must be in [0, num-shards)")
    if args.coordinate_scale <= 0:
        raise ValueError("coordinate-scale must be positive")

    tasks = load_task_config(
        args.config,
        EXPECTED_WSI_TASKS,
        path_fields=("task_csv",),
    )
    lookup_path = Path(args.wsi_lookup_csv).expanduser().resolve()
    lookup = pd.read_csv(lookup_path, dtype={args.lookup_slide_column: str})
    for column in (args.lookup_slide_column, args.lookup_path_column):
        if column not in lookup:
            raise ValueError(f"WSI lookup CSV is missing column {column!r}")
    if lookup[args.lookup_slide_column].duplicated().any():
        raise ValueError("WSI lookup slide identifiers must be unique")
    wsi_base = (
        Path(args.wsi_root).expanduser().resolve()
        if args.wsi_root
        else lookup_path.parent
    )
    path_lookup = {
        str(slide_id): _resolve_data_path(str(filepath), wsi_base)
        for slide_id, filepath in lookup[
            [args.lookup_slide_column, args.lookup_path_column]
        ].itertuples(index=False, name=None)
    }

    device = torch.device(args.device)
    model, _, preprocess = load_open_clip_model(
        args.model_name,
        args.checkpoint,
        device=device,
        precision=args.precision,
        model_config=args.model_config,
    )
    region_root = Path(args.region_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    for task_name, metadata in tasks.items():
        frame = pd.read_csv(metadata["task_csv"], dtype={args.task_slide_column: str})
        if args.task_slide_column not in frame:
            raise ValueError(
                f"{task_name}: task CSV is missing {args.task_slide_column!r}"
            )
        frame = frame.iloc[args.shard_rank :: args.num_shards]
        started = time.perf_counter()
        for position, slide_id in enumerate(frame[args.task_slide_column], start=1):
            slide_id = str(slide_id)
            if slide_id not in path_lookup:
                raise KeyError(f"{task_name}: no WSI path for slide {slide_id!r}")
            region_path = region_root / f"{slide_id}.h5"
            output_path = output_root / task_name / args.run_name / f"{slide_id}.h5"
            if output_path.exists() and not args.overwrite:
                continue
            rows = encode_slide(
                model,
                preprocess,
                path_lookup[slide_id],
                region_path,
                output_path,
                device=device,
                args=args,
            )
            elapsed = time.perf_counter() - started
            print(
                f"{task_name} {position}/{len(frame)} slide={slide_id} "
                f"regions={rows} elapsed_seconds={elapsed:.1f}"
            )


if __name__ == "__main__":
    main()
