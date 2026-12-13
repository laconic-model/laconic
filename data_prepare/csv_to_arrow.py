"""Convert large CSV shards to memory-mapped Arrow IPC file shards."""

from __future__ import annotations

import argparse
import glob
import os
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
from pyarrow import ipc


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-csv",
        nargs="+",
        required=True,
        help="One or more CSV files or glob patterns.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--columns", nargs="+", default=None)
    parser.add_argument("--separator", default=",")
    parser.add_argument("--chunk-rows", type=int, default=1_000_000)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def expand_inputs(patterns: list[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(Path(path) for path in glob.glob(pattern))
        paths.extend(matches or [Path(pattern)])
    paths = list(dict.fromkeys(paths))
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing[0].name)
    return paths


def convert_csv(
    source: Path,
    destination: Path,
    *,
    columns: list[str] | None,
    separator: str,
    chunk_rows: int,
    overwrite: bool,
) -> int:
    if destination.exists() and not overwrite:
        raise FileExistsError(f"output already exists: {destination.name}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.stem}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    rows = 0
    sink = None
    writer = None
    schema = None
    try:
        for frame in pd.read_csv(
            source,
            sep=separator,
            usecols=columns,
            chunksize=chunk_rows,
        ):
            batch = pa.RecordBatch.from_pandas(frame, preserve_index=False)
            if writer is None:
                sink = pa.OSFile(str(temporary), "wb")
                writer = ipc.new_file(sink, batch.schema)
                schema = batch.schema
            elif batch.schema != schema:
                raise ValueError("CSV chunks produced inconsistent Arrow schemas")
            writer.write_batch(batch)
            rows += batch.num_rows
        if writer is None:
            raise ValueError(f"CSV shard is empty: {source.name}")
        writer.close()
        sink.close()
        writer = None
        sink = None
        os.replace(temporary, destination)
    finally:
        if writer is not None:
            writer.close()
        if sink is not None:
            sink.close()
        if temporary.exists():
            temporary.unlink()
    return rows


def main():
    args = parse_args()
    if args.chunk_rows < 1:
        raise ValueError("chunk-rows must be positive")
    sources = expand_inputs(args.input_csv)
    output_dir = Path(args.output_dir)
    for source in sources:
        destination = output_dir / f"{source.stem}.arrows"
        rows = convert_csv(
            source,
            destination,
            columns=args.columns,
            separator=args.separator,
            chunk_rows=args.chunk_rows,
            overwrite=args.overwrite,
        )
        print(f"converted={source.name} output={destination.name} rows={rows}")


if __name__ == "__main__":
    main()
