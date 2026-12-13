"""Unified-index CSV, Arrow, and HDF5 dataset for LACONIC training."""

from __future__ import annotations

import bisect
from pathlib import Path
from typing import Iterable, Sequence

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.ipc as ipc
import torch
from PIL import Image
from torch.utils.data import Dataset


def _split_shard_spec(spec: str) -> tuple[Path, str]:
    directory_text, selection = spec[len("shards:") :].rsplit(":", 1)
    return Path(directory_text), selection


def _expand_h5_spec(spec: str) -> list[Path]:
    """Expand a file or ``shards:<directory>:all|1,2,...`` specification."""

    if not spec:
        raise ValueError("an HDF5 path is required")
    if not spec.startswith("shards:"):
        return [Path(spec)]

    directory, selection = _split_shard_spec(spec)
    if selection == "all":
        files = sorted(directory.glob("*.h5"))
    else:
        files = [directory / f"part_{int(index):03d}.h5" for index in selection.split(",")]
    if not files:
        raise ValueError("the HDF5 shard specification matched no files")
    return files


def _expand_arrow_spec(spec: str) -> list[Path]:
    """Expand an Arrow IPC file or ``shards:<directory>:...`` specification."""

    if not spec.startswith("shards:"):
        paths = [Path(spec)]
    else:
        directory, selection = _split_shard_spec(spec)
        if selection == "all":
            paths = sorted((*directory.glob("*.arrows"), *directory.glob("*.arrow")))
        else:
            paths = []
            for value in selection.split(","):
                stem = f"part_{int(value):03d}"
                matches = [path for suffix in (".arrows", ".arrow") if (path := directory / f"{stem}{suffix}").is_file()]
                if len(matches) != 1:
                    raise ValueError(f"expected exactly one Arrow shard for {stem}")
                paths.extend(matches)
    if not paths:
        raise ValueError("the Arrow shard specification matched no files")
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing[0])
    return paths


class CsvManifest:
    """In-memory reader for small CSV manifests."""

    def __init__(self, path: str, separator: str):
        self.table = pd.read_csv(path, sep=separator)
        self.columns = tuple(self.table.columns)

    def __len__(self) -> int:
        return len(self.table)

    def get(self, index: int, column: str):
        return self.table.iloc[index][column]

    def column_to_list(self, column: str) -> list[object]:
        return self.table[column].tolist()


class ArrowManifest:
    """Memory-mapped random access over one or more Arrow IPC file shards.

    Readers are opened lazily in every DataLoader worker. Only one most-recently
    used record batch is retained, so the unlabeled manifest can be much larger
    than host memory.
    """

    def __init__(self, spec: str):
        self.paths = _expand_arrow_spec(spec)
        self.columns: tuple[str, ...] | None = None
        self.file_offsets = [0]
        self.batch_offsets: list[list[int]] = []
        self._sources: dict[int, pa.MemoryMappedFile] = {}
        self._readers: dict[int, ipc.RecordBatchFileReader] = {}
        self._cached_batch_key: tuple[int, int] | None = None
        self._cached_batch: pa.RecordBatch | None = None

        for path in self.paths:
            source = pa.memory_map(str(path), "r")
            try:
                reader = ipc.open_file(source)
                columns = tuple(reader.schema.names)
                if self.columns is None:
                    self.columns = columns
                elif columns != self.columns:
                    raise ValueError("Arrow manifest shards have inconsistent schemas")
                offsets = [0]
                for batch_index in range(reader.num_record_batches):
                    offsets.append(offsets[-1] + reader.get_batch(batch_index).num_rows)
            finally:
                source.close()
            self.batch_offsets.append(offsets)
            self.file_offsets.append(self.file_offsets[-1] + offsets[-1])

        self.columns = self.columns or ()

    def __len__(self) -> int:
        return self.file_offsets[-1]

    def _open(self, file_index: int) -> ipc.RecordBatchFileReader:
        if file_index not in self._readers:
            source = pa.memory_map(str(self.paths[file_index]), "r")
            self._sources[file_index] = source
            self._readers[file_index] = ipc.open_file(source)
        return self._readers[file_index]

    def _locate(self, index: int) -> tuple[int, int, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        file_index = bisect.bisect_right(self.file_offsets, index) - 1
        local_index = index - self.file_offsets[file_index]
        offsets = self.batch_offsets[file_index]
        batch_index = bisect.bisect_right(offsets, local_index) - 1
        return file_index, batch_index, local_index - offsets[batch_index]

    def get(self, index: int, column: str):
        if column not in self.columns:
            raise KeyError(f"Arrow manifest is missing required column: {column}")
        file_index, batch_index, local_index = self._locate(index)
        cache_key = (file_index, batch_index)
        if self._cached_batch_key != cache_key:
            self._cached_batch = self._open(file_index).get_batch(batch_index)
            self._cached_batch_key = cache_key
        column_index = self.columns.index(column)
        return self._cached_batch.column(column_index)[local_index].as_py()

    def column_to_list(self, column: str) -> list[object]:
        if column not in self.columns:
            raise KeyError(f"Arrow manifest is missing required column: {column}")
        column_index = self.columns.index(column)
        values: list[object] = []
        for file_index in range(len(self.paths)):
            reader = self._open(file_index)
            for batch_index in range(reader.num_record_batches):
                values.extend(reader.get_batch(batch_index).column(column_index).to_pylist())
        return values

    def close(self):
        self._readers.clear()
        self._cached_batch = None
        self._cached_batch_key = None
        for source in self._sources.values():
            source.close()
        self._sources.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_sources"] = {}
        state["_readers"] = {}
        state["_cached_batch_key"] = None
        state["_cached_batch"] = None
        return state

    def __del__(self):  # pragma: no cover - interpreter shutdown is nondeterministic
        self.close()


def open_manifest(spec: str, separator: str = ",") -> CsvManifest | ArrowManifest:
    """Open a CSV or Arrow IPC manifest."""

    suffix = Path(spec).suffix.lower() if not spec.startswith("shards:") else ""
    if spec.startswith("shards:") or suffix in {".arrow", ".arrows"}:
        return ArrowManifest(spec)
    return CsvManifest(spec, separator)


class ShardedH5Array:
    """Lazy, worker-safe random access over one or more HDF5 arrays."""

    def __init__(self, spec: str, dataset_keys: Sequence[str]):
        self.paths = _expand_h5_spec(spec)
        self.dataset_keys = tuple(dataset_keys)
        self.keys: list[str] = []
        self.lengths: list[int] = []
        self.offsets = [0]
        self.trailing_shape = None
        self.dtype = None
        self._handles: dict[int, h5py.File] = {}

        for path in self.paths:
            with h5py.File(path, "r") as handle:
                key = next((candidate for candidate in self.dataset_keys if candidate in handle), None)
                if key is None:
                    raise KeyError(
                        f"HDF5 shard does not contain any supported dataset key: {self.dataset_keys}"
                    )
                dataset = handle[key]
                if self.trailing_shape is None:
                    self.trailing_shape = tuple(dataset.shape[1:])
                    self.dtype = dataset.dtype
                elif tuple(dataset.shape[1:]) != self.trailing_shape:
                    raise ValueError("HDF5 shards have inconsistent trailing dimensions")
                self.keys.append(key)
                self.lengths.append(len(dataset))
                self.offsets.append(self.offsets[-1] + len(dataset))

        self.shape = (self.offsets[-1],) + tuple(self.trailing_shape or ())

    def __len__(self) -> int:
        return self.offsets[-1]

    def _open(self, shard: int) -> h5py.File:
        if shard not in self._handles:
            self._handles[shard] = h5py.File(self.paths[shard], "r")
        return self._handles[shard]

    def __getitem__(self, index: int):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard = bisect.bisect_right(self.offsets, index) - 1
        local_index = index - self.offsets[shard]
        return self._open(shard)[self.keys[shard]][local_index]

    def close(self):
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def __del__(self):  # pragma: no cover - interpreter shutdown is nondeterministic
        self.close()


def feature_row_to_tensor(row) -> torch.Tensor:
    """Decode float arrays and packed uint16 bfloat16 arrays."""

    array = np.asarray(row)
    if array.dtype == np.uint16:
        tensor = torch.from_numpy(array.view(np.int16)).view(torch.bfloat16).float()
    else:
        tensor = torch.as_tensor(np.array(array, copy=True), dtype=torch.float32)
    return tensor


def aggregate_ranked_captions(
    captions: Sequence[object], indices: Iterable[int], k: int = 32
) -> str:
    """Concatenate captions in FAISS rank order."""

    selected = []
    for index in list(indices)[:k]:
        caption = captions[int(index)]
        if isinstance(caption, str) and caption.strip():
            selected.append(caption.strip())
    return "\n".join(selected)


def _image_path(value: object, prefix: str | None) -> Path:
    path = Path(str(value))
    if path.is_absolute() or not prefix:
        return path
    return Path(prefix) / path


class LaconicCsvDataset(Dataset):
    """Anchor and unlabeled samples sharing one deterministic index space."""

    def __init__(
        self,
        anchor_csv: str,
        unlabeled_csv: str,
        topk_h5: str,
        anchor_features_h5: str,
        unlabeled_features_h5: str,
        transform,
        tokenizer,
        *,
        image_key: str = "filepath",
        caption_key: str = "caption",
        separator: str = ",",
        anchor_image_prefix: str | None = None,
        unlabeled_image_prefix: str | None = None,
        caption_neighbors: int = 32,
    ) -> None:
        self.anchors = open_manifest(anchor_csv, separator)
        self.unlabeled = open_manifest(unlabeled_csv, separator)
        for column in (image_key, caption_key):
            if column not in self.anchors.columns:
                raise KeyError(f"anchor manifest is missing required column: {column}")
        if image_key not in self.unlabeled.columns:
            raise KeyError(f"unlabeled manifest is missing required column: {image_key}")
        if caption_neighbors < 1:
            raise ValueError("caption_neighbors must be positive")

        self.image_key = image_key
        self.caption_key = caption_key
        self.anchor_image_prefix = anchor_image_prefix
        self.unlabeled_image_prefix = unlabeled_image_prefix
        self.caption_neighbors = caption_neighbors
        self.transform = transform
        self.tokenizer = tokenizer
        self.anchor_captions = self.anchors.column_to_list(caption_key)
        if isinstance(self.anchors, ArrowManifest):
            self.anchors.close()

        self.anchor_features = ShardedH5Array(
            anchor_features_h5, ("features", "assist_features")
        )
        self.unlabeled_features = ShardedH5Array(
            unlabeled_features_h5, ("features", "assist_features")
        )
        self.topk = ShardedH5Array(topk_h5, ("top_k_indices",))

        if len(self.anchor_features) != len(self.anchors):
            raise ValueError("anchor feature rows do not match the anchor manifest")
        if len(self.unlabeled_features) != len(self.unlabeled):
            raise ValueError("unlabeled feature rows do not match the unlabeled manifest")
        if len(self.topk) != len(self.unlabeled):
            raise ValueError("top-k rows do not match the unlabeled manifest")
        if self.topk.shape[1] < caption_neighbors:
            raise ValueError("top-k file contains fewer neighbours than requested")

    def __len__(self) -> int:
        return len(self.anchors) + len(self.unlabeled)

    def _load_image(self, path: Path) -> torch.Tensor:
        with Image.open(path) as image:
            return self.transform(image.convert("RGB"))

    def __getitem__(self, index: int):
        if index < len(self.anchors):
            image_value = self.anchors.get(index, self.image_key)
            caption = self.anchors.get(index, self.caption_key)
            image = self._load_image(_image_path(image_value, self.anchor_image_prefix))
            text = self.tokenizer([str(caption)])[0]
            feature = feature_row_to_tensor(self.anchor_features[index])
            return image, text, feature

        unlabeled_index = index - len(self.anchors)
        image_value = self.unlabeled.get(unlabeled_index, self.image_key)
        image = self._load_image(
            _image_path(image_value, self.unlabeled_image_prefix)
        )
        pseudo_caption = aggregate_ranked_captions(
            self.anchor_captions,
            self.topk[unlabeled_index],
            self.caption_neighbors,
        )
        text = self.tokenizer([pseudo_caption])[0]
        feature = feature_row_to_tensor(self.unlabeled_features[unlabeled_index])
        return image, text, feature
