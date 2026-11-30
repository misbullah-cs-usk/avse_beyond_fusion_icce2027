#!/usr/bin/env python3
import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from pesq import pesq
from pystoi import stoi
from scipy.io import wavfile
from tqdm import tqdm


DEFAULT_DEV_CSV = "metadata/avse3/dev_list_mono_avse3.csv"
DEFAULT_TEST_CSV = "metadata/avse3/test_list_mono_avse3.csv"
SAMPLE_RATE = 16000


def read_audio(path):
    sample_rate, audio = wavfile.read(path)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz for {path}")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
    else:
        audio = audio.astype(np.float32)
    return audio


def align_numpy(ref, est):
    length = min(ref.shape[-1], est.shape[-1])
    return ref[:length].astype(np.float32), est[:length].astype(np.float32)


def si_sdr_numpy(est, ref):
    ref = ref / (np.linalg.norm(ref) + 1e-8)
    est = est / (np.linalg.norm(est) + 1e-8)
    s_target = np.dot(est, ref) * ref
    e_noise = est - s_target
    return 10 * np.log10(np.sum(s_target ** 2) / (np.sum(e_noise ** 2) + 1e-8))


def scene_id(path):
    name = Path(path).name
    return name.replace("_mixed.wav", "").replace("_target.wav", "").replace(".wav", "")


def resolve_csv(args):
    selected = [
        value
        for value in (args.csv, args.dev_csv, args.test_csv)
        if value is not None
    ]
    if len(selected) > 1:
        raise ValueError("Use only one of --csv, --dev-csv, or --test-csv.")
    if args.dev_csv is not None:
        return args.dev_csv, "dev"
    if args.test_csv is not None:
        return args.test_csv, "test"
    if args.csv is not None:
        return args.csv, "custom"
    return DEFAULT_TEST_CSV, "test"


def build_output_dir(args, split):
    if args.output_dir:
        return args.output_dir
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join("egs", "avse3", "exp", f"noisy_baseline_{split}", f"eval_{timestamp}")


def evaluate(args):
    csv_path, split = resolve_csv(args)
    output_dir = build_output_dir(args, split)
    os.makedirs(output_dir, exist_ok=True)

    with open(csv_path, newline="") as file:
        rows = list(csv.DictReader(file))
    if args.max_samples:
        rows = rows[:args.max_samples]

    pesq_scores = []
    stoi_scores = []
    sisdr_scores = []
    sample_rows = []

    for idx, row in enumerate(tqdm(rows, desc=f"Evaluating noisy {split}", unit="sample")):
        clean_path = row["clean_path"]
        noisy_path = row["noisy_path"]
        sample = scene_id(noisy_path) or str(idx)
        result = {
            "sample": sample,
            "clean_path": clean_path,
            "noisy_path": noisy_path,
            "pesq": "",
            "stoi": "",
            "si_sdr": "",
            "error": "",
        }
        try:
            clean_audio = read_audio(clean_path)
            noisy_audio = read_audio(noisy_path)
            clean_audio, noisy_audio = align_numpy(clean_audio, noisy_audio)
            pesq_value = pesq(SAMPLE_RATE, clean_audio, noisy_audio, "wb")
            stoi_value = stoi(clean_audio, noisy_audio, SAMPLE_RATE, extended=False)
            sisdr_value = si_sdr_numpy(noisy_audio, clean_audio)
            pesq_scores.append(pesq_value)
            stoi_scores.append(stoi_value)
            sisdr_scores.append(sisdr_value)
            result.update({
                "pesq": f"{pesq_value:.6f}",
                "stoi": f"{stoi_value:.6f}",
                "si_sdr": f"{sisdr_value:.6f}",
            })
        except Exception as exc:
            if not args.skip_errors:
                raise
            result["error"] = str(exc)
        sample_rows.append(result)

    with open(os.path.join(output_dir, "eval_log.csv"), "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["sample", "clean_path", "noisy_path", "pesq", "stoi", "si_sdr", "error"],
        )
        writer.writeheader()
        writer.writerows(sample_rows)

    metrics = {
        "split": split,
        "csv": csv_path,
        "samples": len(rows),
        "samples_with_metrics": len(pesq_scores),
        "pesq": float(np.mean(pesq_scores)) if pesq_scores else None,
        "stoi": float(np.mean(stoi_scores)) if stoi_scores else None,
        "si_sdr": float(np.mean(sisdr_scores)) if sisdr_scores else None,
    }
    with open(os.path.join(output_dir, "eval_metrics.json"), "w") as file:
        json.dump(metrics, file, indent=2, sort_keys=True)

    print(f"Evaluation directory: {output_dir}")
    print(f"CSV: {csv_path}")
    if pesq_scores:
        print(f"PESQ: {metrics['pesq']:.3f}, STOI: {metrics['stoi']:.3f}, SI-SDR: {metrics['si_sdr']:.2f} dB")
    else:
        print("No metrics were computed.")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the noisy mixture as the no-enhancement baseline.")
    parser.add_argument("--csv", help="Custom metadata CSV with clean_path and noisy_path columns.")
    parser.add_argument("--dev-csv", nargs="?", const=DEFAULT_DEV_CSV, help="Use AVSE3 dev CSV, or pass a custom dev CSV path.")
    parser.add_argument("--test-csv", nargs="?", const=DEFAULT_TEST_CSV, help="Use AVSE3 test CSV, or pass a custom test CSV path.")
    parser.add_argument("--output-dir", help="Directory for eval_metrics.json and eval_log.csv.")
    parser.add_argument("--max-samples", type=int, help="Optional debug limit.")
    parser.add_argument("--skip-errors", action="store_true", help="Log per-sample errors instead of stopping.")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
