"""Stream UNI2-h image embeddings from a manifest into chunked HDF5."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import torch
from PIL import Image
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform
from torch.utils.data import DataLoader, Dataset

from data_prepare.feature_io import tensor_to_storage
from open_clip.hf_vision_model import load_uni2h_model
from training.laconic_data import open_manifest


class ManifestImageDataset(Dataset):
    def __init__(
        self,
        manifest_path: str,
        image_column: str,
        image_root: str | None,
        transform,
        separator: str,
    ):
        self.manifest = open_manifest(manifest_path, separator)
        if image_column not in self.manifest.columns:
            raise KeyError(f"manifest is missing required column: {image_column}")
        self.image_column = image_column
        self.image_root = Path(image_root) if image_root else None
        self.transform = transform

    def __len__(self):
        return len(self.manifest)

    def __getitem__(self, index: int):
        path = Path(str(self.manifest.get(index, self.image_column)))
        if not path.is_absolute() and self.image_root is not None:
            path = self.image_root / path
        try:
            with Image.open(path) as image:
                return self.transform(image.convert("RGB"))
        except Exception as error:
            raise RuntimeError(
                f"failed to decode image at manifest row {index}"
            ) from error


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-manifest", "--input-csv", dest="input_manifest", required=True
    )
    parser.add_argument("--image-column", default="filepath")
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--separator", default=",")
    parser.add_argument("--output-h5", required=True)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument(
        "--storage-dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )
    parser.add_argument("--compression", choices=("lzf", "gzip", "none"), default="lzf")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size <= 0 or args.workers < 0:
        raise ValueError("batch-size must be positive and workers must be non-negative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    model = load_uni2h_model(pretrained=True)
    transform = create_transform(
        **resolve_data_config(model.pretrained_cfg, model=model)
    )
    model.eval().to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)

    dataset = ManifestImageDataset(
        args.input_manifest,
        args.image_column,
        args.image_root,
        transform,
        args.separator,
    )
    loader_options = {
        "batch_size": args.batch_size,
        "shuffle": False,
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    if args.workers > 0:
        loader_options["prefetch_factor"] = 2
    loader = DataLoader(dataset, **loader_options)
    autocast_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[args.precision]
    compression = None if args.compression == "none" else args.compression

    written = 0
    started = time.perf_counter()
    output_dataset = None
    with h5py.File(args.output_h5, "w") as output:
        with torch.inference_mode():
            for images in loader:
                images = images.to(device, non_blocking=True)
                if device.type == "cuda":
                    images = images.contiguous(memory_format=torch.channels_last)
                with torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=args.precision != "fp32",
                ):
                    features = model(images)
                features = tensor_to_storage(features, args.storage_dtype)

                if output_dataset is None:
                    output_dataset = output.create_dataset(
                        "features",
                        shape=(0, features.shape[1]),
                        maxshape=(None, features.shape[1]),
                        chunks=(min(args.batch_size, len(features)), features.shape[1]),
                        dtype=features.dtype,
                        compression=compression,
                    )
                    output_dataset.attrs["storage_dtype"] = args.storage_dtype
                output_dataset.resize(written + len(features), axis=0)
                output_dataset[written : written + len(features)] = features
                written += len(features)

        output.attrs["model"] = "MahmoodLab/UNI2-h"
        output.attrs["storage_dtype"] = args.storage_dtype
        output.attrs["rows"] = written

    elapsed = time.perf_counter() - started
    print(f"encoded_rows={written} elapsed_seconds={elapsed:.1f}")


if __name__ == "__main__":
    main()
