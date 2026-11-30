#!/usr/bin/env python3
"""Create paper-style TMSV manifests without touching the active split."""

import argparse
import csv
from pathlib import Path


TRAIN_SPEAKERS = ("SP01", "SP02", "SP03", "SP04", "SP07", "SP10", "SP11", "SP12")
TEST_SPEAKERS = ("SP05", "SP13")
TRAIN_SNRS = ("n12", "n6", "0", "6", "12")
TEST_NOISES = ("babycry", "engine", "music", "pink", "street")
TEST_SNRS = ("n10", "n7", "n4", "n1")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default="/path/to/TMSV_SE/TMHINT",
        help="Local TMHINT dataset root.",
    )
    parser.add_argument(
        "--out-dir",
        default="data_paper",
        help="Output directory for paper-style CSV manifests.",
    )
    parser.add_argument(
        "--train-noise-policy",
        choices=("all", "one_per_clean"),
        default="all",
        help=(
            "Use all available training noisy files, or a deterministic one-noisy-condition "
            "subset per clean utterance."
        ),
    )
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Write manifests even when expected files are missing.",
    )
    return parser.parse_args()


def snr_dir(noise_label, snr):
    if noise_label.startswith("n"):
        return f"{noise_label}_{snr}db"
    return f"{noise_label}_{snr}db"


def audio_split_for_utterance(utterance_id):
    if utterance_id <= 190:
        return "train"
    if utterance_id <= 200:
        return "val"
    return "test"


def clean_path(root, speaker, utterance_id):
    split = audio_split_for_utterance(utterance_id)
    return root / speaker / "audio" / "clean" / split / f"{speaker}_{utterance_id:03d}.wav"


def video_path(root, speaker, utterance_id):
    return root / speaker / "mouth" / f"{speaker}_{utterance_id:03d}.mp4"


def noisy_path(root, speaker, split, condition, utterance_id):
    return root / speaker / "audio" / "noisy_enh" / split / condition / f"{speaker}_{utterance_id:03d}.wav"


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["clean_path", "noisy_path", "video_path"])
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def add_row(rows, missing, clean, noisy, video):
    for label, path in (("clean_path", clean), ("noisy_path", noisy), ("video_path", video)):
        if not path.exists():
            missing.append((label, str(path)))
    rows.append(
        {
            "clean_path": str(clean),
            "noisy_path": str(noisy),
            "video_path": str(video),
        }
    )


def build_train_like_rows(root, speakers, utterance_ids, policy):
    rows = []
    missing = []
    conditions = [snr_dir(f"n{noise_id}", snr) for noise_id in range(1, 101) for snr in TRAIN_SNRS]
    for speaker in speakers:
        for utterance_id in utterance_ids:
            split = audio_split_for_utterance(utterance_id)
            clean = clean_path(root, speaker, utterance_id)
            video = video_path(root, speaker, utterance_id)
            if policy == "one_per_clean":
                noise_id = ((utterance_id - 1) % 100) + 1
                snr = TRAIN_SNRS[(utterance_id - 1) % len(TRAIN_SNRS)]
                condition = snr_dir(f"n{noise_id}", snr)
                add_row(rows, missing, clean, noisy_path(root, speaker, split, condition, utterance_id), video)
            else:
                for condition in conditions:
                    path = noisy_path(root, speaker, split, condition, utterance_id)
                    if path.exists():
                        add_row(rows, missing, clean, path, video)
    return rows, missing


def build_test_rows(root):
    rows = []
    missing = []
    for speaker in TEST_SPEAKERS:
        for utterance_id in range(201, 321):
            clean = clean_path(root, speaker, utterance_id)
            video = video_path(root, speaker, utterance_id)
            for noise in TEST_NOISES:
                for snr in TEST_SNRS:
                    condition = snr_dir(noise, snr)
                    add_row(rows, missing, clean, noisy_path(root, speaker, "test", condition, utterance_id), video)
    return rows, missing


def main():
    args = parse_args()
    root = Path(args.data_root).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser()

    train_rows, train_missing = build_train_like_rows(
        root,
        TRAIN_SPEAKERS,
        range(1, 191),
        args.train_noise_policy,
    )
    dev_rows, dev_missing = build_train_like_rows(
        root,
        TRAIN_SPEAKERS,
        range(191, 201),
        args.train_noise_policy,
    )
    test_rows, test_missing = build_test_rows(root)

    split_data = {
        "train": (train_rows, train_missing),
        "dev": (dev_rows, dev_missing),
        "test": (test_rows, test_missing),
    }

    total_missing = 0
    for split, (rows, missing) in split_data.items():
        output = out_dir / split / "wav.scp.csv"
        write_csv(output, rows)
        total_missing += len(missing)
        unique_clean = {(row["clean_path"], row["video_path"]) for row in rows}
        print(f"{split}: wrote {len(rows)} rows ({len(unique_clean)} clean videos) to {output}")
        if missing:
            print(f"  missing files: {len(missing)}")
            for label, path in missing[:10]:
                print(f"  missing {label}: {path}")
            if len(missing) > 10:
                print(f"  ... {len(missing) - 10} more")

    print(f"train_noise_policy: {args.train_noise_policy}")
    print(f"test noises: {','.join(TEST_NOISES)}")
    print("test SNRs: -10,-7,-4,-1 dB")
    if total_missing and not args.allow_missing:
        raise SystemExit(f"Found {total_missing} missing file references.")


if __name__ == "__main__":
    main()
