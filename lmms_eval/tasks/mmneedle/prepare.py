"""Prepare the published single-needle MMNeedle annotations and JPEGs for lmms-eval."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import IO, Any
from zipfile import ZipFile

DATASET = "Wang-ML-Lab/MMNeedle"
REVISION = "0d9dc814696356ebf5c640e57a1c66f165c2fd5f"
SETTINGS = {f"m{m}_{n}x{n}": (m, n) for m, sizes in [(1, (2, 4, 8)), (10, (1, 2, 4, 8))] for n in sizes}


def release_file(filename: str, source_dir: Path | None) -> Path:
    """Locate a release asset in the supplied directory or the pinned Hugging Face snapshot."""
    if source_dir is not None:
        return source_dir / filename

    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=DATASET, repo_type="dataset", filename=f"data/{filename}", revision=REVISION))


@contextmanager
def atomic_file(path: Path, mode: str) -> Iterator[IO[Any]]:
    """Replace a destination only after a complete write in the same directory."""
    out = tempfile.NamedTemporaryFile(mode=mode, encoding=None if "b" in mode else "utf-8", dir=path.parent, delete=False)
    temporary = Path(out.name)
    try:
        with out:
            yield out
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def extract_jpeg(archive: ZipFile, name: str, grid_size: int, output_dir: Path) -> str:
    """Materialize one published JPEG and return its absolute path for the manifest."""
    path = PurePosixPath(name)
    if len(path.parts) != 3 or path.parts[:2] != ("images_stitched", f"{grid_size}_{grid_size}") or path.suffix != ".jpg":
        raise ValueError(f"Unexpected image path in MMNeedle annotations: {name!r}")
    info = archive.getinfo(name)
    dest = output_dir / path
    if dest.is_file() and dest.stat().st_size == info.file_size:
        return str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(info) as image, atomic_file(dest, "wb") as out:
        shutil.copyfileobj(image, out)
    return str(dest)


def write_setting(
    setting: str,
    metadata: ZipFile,
    captions: dict[str, str],
    images: ZipFile,
    output_dir: Path,
    limit_per_polarity: int,
    extracted: dict[str, str],
) -> Path:
    """Write one balanced manifest in original annotation order using zero-based locations."""
    m, n = SETTINGS[setting]
    with metadata.open(f"metadata_stitched/annotations_{m}_{n}_{n}.json") as source:
        entries = json.load(source)
    counts = {True: 0, False: 0}
    out_path = output_dir / f"{setting}.jsonl"
    if len(entries) != 10_000:
        raise ValueError(f"Expected 10,000 single-needle annotations for {setting}")
    with atomic_file(out_path, "w") as manifest:
        for idx, entry in enumerate(entries):
            image_index, row, col = (entry[key] for key in ("index", "row", "col"))
            positive = idx < 5_000
            valid_location = (0 <= image_index < m and 0 <= row < n and 0 <= col < n) if positive else (image_index, row, col) == (-1, -1, -1)
            if entry["id"] != idx or not valid_location or len(entry["image_ids"]) != m:
                raise ValueError(f"Unexpected annotation for {setting}, row {idx}")
            if counts[positive] >= limit_per_polarity:
                continue
            paths = []
            for name in entry["image_ids"]:
                if name not in extracted:
                    extracted[name] = extract_jpeg(images, name, n, output_dir)
                paths.append(extracted[name])
            needle = PurePosixPath(entry["target"]).name
            example = {
                "id": f"1n_{m}seq_{n}x{n}_{idx}",
                "sequence_length": m,
                "grid_rows": n,
                "grid_cols": n,
                "needles_per_query": 1,
                "haystack_images": paths,
                "needle_locations": [{"image_index": image_index, "row": row, "col": col}],
                "needle_image_ids": [needle],
                "needle_captions": [captions[needle]],
                "has_needle": positive,
            }
            manifest.write(json.dumps(example, ensure_ascii=False) + "\n")
            counts[positive] += 1
        if counts != {True: limit_per_polarity, False: limit_per_polarity}:
            raise ValueError(f"Incomplete {setting} split: {counts}")
    return out_path


def main() -> None:
    """Prepare a set of single-needle manifests from the official release."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/mmneedle"), help="Directory for JSONL files and extracted images.")
    parser.add_argument("--source-dir", type=Path, help="Offline alternative: the data/ directory from the pinned HF snapshot, containing both ZIPs and file_to_caption.json.")
    parser.add_argument("--setting", choices=list(SETTINGS), action="append", help="Prepare this setting; repeat for more. Default: all seven.")
    parser.add_argument("--limit-per-polarity", type=int, default=1_000, help="First N positive and N negative IDs per setting. Default: 1,000 per polarity. Use 5,000 for the full release.")
    args = parser.parse_args()
    if not 1 <= args.limit_per_polarity <= 5_000:
        parser.error("--limit-per-polarity must be between 1 and 5,000")
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with release_file("file_to_caption.json", args.source_dir).open(encoding="utf-8") as source:
        captions = json.load(source)
    extracted = {}
    with ZipFile(release_file("metadata_stitched.zip", args.source_dir)) as metadata, ZipFile(release_file("images_stitched.zip", args.source_dir)) as images:
        for setting in dict.fromkeys(args.setting or SETTINGS):
            manifest = write_setting(setting, metadata, captions, images, output_dir, args.limit_per_polarity, extracted)
            print(f"{manifest}: {args.limit_per_polarity} positive + {args.limit_per_polarity} negative")


if __name__ == "__main__":
    main()
