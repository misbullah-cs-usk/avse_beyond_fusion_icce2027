#!/usr/bin/env python3
"""Convert TMSV_SE TMHINT .lst files into toolkit CSV manifests."""

import argparse
import csv
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--list-dir",
        default="/path/to/TMSV_SE/TMHINT_list",
        help="Directory containing train.lst, val.lst, and test.lst.",
    )
    parser.add_argument(
        "--data-root",
        default="/path/to/TMSV_SE/TMHINT",
        help="Actual local TMHINT dataset root. Overrides the root stored in each .lst.",
    )
    parser.add_argument(
        "--out-dir",
        default="data",
        help="Output egs/tmsv data directory.",
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Write manifests even when referenced files are missing.",
    )
    return parser.parse_args()


def resolve_path(root: Path, rel_path: str) -> Path:
    rel_path = rel_path.strip()
    candidates = [root / rel_path]
    if "/video/mouth/" in rel_path:
        candidates.append(root / rel_path.replace("/video/mouth/", "/mouth/"))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[-1]


def convert_split(split: str, list_dir: Path, data_root: Path, out_dir: Path):
    list_path = list_dir / f"{split}.lst"
    rows = []
    missing = []

    with list_path.open("r", encoding="utf-8") as handle:
        original_root = handle.readline().strip()
        for line_number, line in enumerate(handle, start=2):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 3:
                raise ValueError(f"{list_path}:{line_number}: expected 3 fields, got {len(parts)}")
            video_rel, clean_rel, noisy_rel = parts
            video_path = resolve_path(data_root, video_rel)
            clean_path = resolve_path(data_root, clean_rel)
            noisy_path = resolve_path(data_root, noisy_rel)
            for label, path in (
                ("video_path", video_path),
                ("clean_path", clean_path),
                ("noisy_path", noisy_path),
            ):
                if not path.exists():
                    missing.append((line_number, label, str(path)))
            rows.append(
                {
                    "clean_path": str(clean_path),
                    "noisy_path": str(noisy_path),
                    "video_path": str(video_path),
                }
            )

    split_name = "dev" if split == "val" else split
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{split_name}.csv"
    tmp_path = out_path.with_name(f".{out_path.name}.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["clean_path", "noisy_path", "video_path"])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, out_path)

    return {
        "split": split_name,
        "source": str(list_path),
        "original_root": original_root,
        "rows": len(rows),
        "missing": missing,
        "output": str(out_path),
    }


def main():
    args = parse_args()
    list_dir = Path(args.list_dir).expanduser().resolve()
    data_root = Path(args.data_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser()

    results = [
        convert_split(split, list_dir, data_root, out_dir)
        for split in ("train", "val", "test")
    ]

    total_missing = 0
    for result in results:
        missing = result["missing"]
        total_missing += len(missing)
        print(
            f"{result['split']}: wrote {result['rows']} rows to {result['output']} "
            f"(list root was {result['original_root']})"
        )
        if missing:
            print(f"  missing files: {len(missing)}")
            for line_number, label, path in missing[:10]:
                print(f"  {result['source']}:{line_number}: missing {label}: {path}")
            if len(missing) > 10:
                print(f"  ... {len(missing) - 10} more")

    if total_missing and not args.allow_missing:
        raise SystemExit(f"Found {total_missing} missing file references.")


if __name__ == "__main__":
    main()
