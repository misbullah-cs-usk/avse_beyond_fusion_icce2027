#!/usr/bin/env python3
"""Evaluate WAV files with the official non-personalized DNSMOS P.835 model."""

import argparse
import csv
import hashlib
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from math import gcd
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.io import wavfile
from scipy.signal import resample_poly
from tqdm import tqdm


SAMPLE_RATE = 16000
INPUT_LENGTH_SECONDS = 9.01
INPUT_LENGTH_SAMPLES = int(INPUT_LENGTH_SECONDS * SAMPLE_RATE)
MODEL_SOURCE = (
    "https://github.com/microsoft/DNS-Challenge/raw/master/"
    "DNSMOS/DNSMOS/sig_bak_ovr.onnx"
)

_SCORER = None


class DNSMOSScorer:
    def __init__(self, model_path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    @staticmethod
    def _calibrate(sig, bak, ovrl):
        # Official non-personalized DNSMOS P.835 polynomial calibration.
        calibrated_sig = np.polyval([-0.08397278, 1.22083953, 0.00524390], sig)
        calibrated_bak = np.polyval([-0.13166888, 1.60915514, -0.39604546], bak)
        calibrated_ovrl = np.polyval([-0.06766283, 1.11546468, 0.04602535], ovrl)
        return float(calibrated_sig), float(calibrated_bak), float(calibrated_ovrl)

    def score(self, audio_path):
        audio, original_rate = _read_audio(audio_path)
        original_length = len(audio)
        if original_rate != SAMPLE_RATE:
            divisor = gcd(original_rate, SAMPLE_RATE)
            audio = resample_poly(
                audio,
                SAMPLE_RATE // divisor,
                original_rate // divisor,
            ).astype(np.float32)

        if len(audio) < INPUT_LENGTH_SAMPLES:
            repeats = math.ceil(INPUT_LENGTH_SAMPLES / len(audio))
            audio = np.tile(audio, repeats)

        num_hops = max(
            1,
            int(np.floor(len(audio) / SAMPLE_RATE) - INPUT_LENGTH_SECONDS) + 1,
        )
        raw_scores = []
        calibrated_scores = []
        for index in range(num_hops):
            start = index * SAMPLE_RATE
            segment = audio[start:start + INPUT_LENGTH_SAMPLES]
            if len(segment) != INPUT_LENGTH_SAMPLES:
                continue
            model_input = segment.astype(np.float32, copy=False)[None, :]
            output = self.session.run(None, {self.input_name: model_input})[0][0]
            sig_raw, bak_raw, ovrl_raw = (float(value) for value in output)
            raw_scores.append((sig_raw, bak_raw, ovrl_raw))
            calibrated_scores.append(self._calibrate(sig_raw, bak_raw, ovrl_raw))

        if not raw_scores:
            raise RuntimeError(f"DNSMOS produced no valid windows for {audio_path}")

        raw = np.mean(np.asarray(raw_scores, dtype=np.float64), axis=0)
        calibrated = np.mean(np.asarray(calibrated_scores, dtype=np.float64), axis=0)
        return {
            "duration_seconds": original_length / original_rate,
            "original_sample_rate": original_rate,
            "num_hops": len(raw_scores),
            "sig_raw": float(raw[0]),
            "bak_raw": float(raw[1]),
            "ovrl_raw": float(raw[2]),
            "sig": float(calibrated[0]),
            "bak": float(calibrated[1]),
            "ovrl": float(calibrated[2]),
        }


def _read_audio(path):
    sample_rate, audio = wavfile.read(path)
    if audio.size == 0:
        raise ValueError(f"Empty audio file: {path}")
    if np.issubdtype(audio.dtype, np.integer):
        info = np.iinfo(audio.dtype)
        scale = float(max(abs(info.min), info.max))
        audio = audio.astype(np.float32) / scale
    else:
        audio = audio.astype(np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if not np.all(np.isfinite(audio)):
        raise ValueError(f"Non-finite audio samples: {path}")
    return audio, int(sample_rate)


def _worker_init(model_path):
    global _SCORER
    _SCORER = DNSMOSScorer(model_path)


def _score_task(task):
    sample, audio_path = task
    try:
        result = _SCORER.score(audio_path)
        return {"sample": sample, "audio_path": audio_path, **result, "error": ""}
    except Exception as exc:
        return {"sample": sample, "audio_path": audio_path, "error": repr(exc)}


def _resolve_path(value, manifest_path):
    path = Path(value).expanduser()
    if path.is_absolute() and path.is_file():
        return path.resolve()
    candidates = [Path.cwd() / path]
    candidates.extend(parent / path for parent in manifest_path.resolve().parents)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Cannot resolve audio path from manifest: {value}")


def _load_tasks(args):
    if args.manifest:
        manifest_path = Path(args.manifest).expanduser().resolve()
        with manifest_path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        if not rows or args.path_column not in rows[0]:
            raise ValueError(
                f"Manifest must contain a '{args.path_column}' column: {manifest_path}"
            )
        tasks = []
        for index, row in enumerate(rows):
            sample = row.get("sample") or str(index)
            tasks.append((sample, str(_resolve_path(row[args.path_column], manifest_path))))
        return tasks, str(manifest_path)

    audio_dir = Path(args.audio_dir).expanduser().resolve()
    pattern = "**/*.wav" if args.recursive else "*.wav"
    paths = sorted(path for path in audio_dir.glob(pattern) if path.is_file())
    return [(path.stem, str(path)) for path in paths], str(audio_dir)


def _mean(results, key):
    values = [row[key] for row in results if key in row and np.isfinite(row[key])]
    return float(np.mean(values)) if values else None


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate(args):
    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"DNSMOS model not found: {model_path}. Run tools/download_dnsmos_model.sh."
        )

    tasks, input_source = _load_tasks(args)
    if args.max_samples is not None:
        tasks = tasks[:args.max_samples]
    if not tasks:
        raise ValueError("No WAV files were found for DNSMOS evaluation.")

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "dnsmos_log.csv"
    metrics_path = output_dir / "dnsmos_metrics.json"
    config_path = output_dir / "dnsmos_config.json"

    if metrics_path.exists() and not args.force:
        print(f"Skip DNSMOS: {metrics_path} already exists (pass --force to recompute).")
        return

    if args.workers == 1:
        _worker_init(str(model_path))
        results = [
            _score_task(task)
            for task in tqdm(tasks, desc="DNSMOS P.835", unit="sample")
        ]
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_worker_init,
            initargs=(str(model_path),),
        ) as executor:
            iterator = executor.map(_score_task, tasks, chunksize=args.chunksize)
            results = list(
                tqdm(iterator, total=len(tasks), desc="DNSMOS P.835", unit="sample")
            )

    errors = [row for row in results if row["error"]]
    if errors and not args.skip_errors:
        first = errors[0]
        raise RuntimeError(
            f"DNSMOS failed for {len(errors)} samples; first failure: "
            f"{first['audio_path']}: {first['error']}"
        )

    fieldnames = [
        "sample", "audio_path", "duration_seconds", "original_sample_rate",
        "num_hops", "sig_raw", "bak_raw", "ovrl_raw", "sig", "bak",
        "ovrl", "error",
    ]
    with log_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    valid_results = [row for row in results if not row["error"]]
    metrics = {
        "metric": "DNSMOS P.835",
        "mode": "non-personalized",
        "sig": _mean(valid_results, "sig"),
        "bak": _mean(valid_results, "bak"),
        "ovrl": _mean(valid_results, "ovrl"),
        "sig_raw": _mean(valid_results, "sig_raw"),
        "bak_raw": _mean(valid_results, "bak_raw"),
        "ovrl_raw": _mean(valid_results, "ovrl_raw"),
        "samples": len(results),
        "samples_with_dnsmos": len(valid_results),
        "samples_with_errors": len(errors),
    }
    with metrics_path.open("w") as file:
        json.dump(metrics, file, indent=2, sort_keys=True)

    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_source": input_source,
        "model_path": str(model_path),
        "model_sha256": _sha256(model_path),
        "model_source": MODEL_SOURCE,
        "sample_rate": SAMPLE_RATE,
        "input_length_seconds": INPUT_LENGTH_SECONDS,
        "hop_seconds": 1.0,
        "workers": args.workers,
        "max_samples": args.max_samples,
        "skip_errors": args.skip_errors,
    }
    with config_path.open("w") as file:
        json.dump(config, file, indent=2, sort_keys=True)

    print(f"DNSMOS output: {output_dir}")
    print(
        f"SIG: {metrics['sig']:.4f}, BAK: {metrics['bak']:.4f}, "
        f"OVRL: {metrics['ovrl']:.4f} ({len(valid_results)}/{len(results)} samples)"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate enhanced WAV files with non-personalized DNSMOS P.835."
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", help="CSV containing enhanced audio paths.")
    inputs.add_argument("--audio-dir", help="Directory containing WAV files.")
    parser.add_argument("--path-column", default="enhanced_path")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--model", required=True, help="Path to sig_bak_ovr.onnx.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunksize", type=int, default=8)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--skip-errors", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.chunksize < 1:
        parser.error("--chunksize must be at least 1")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be at least 1")
    return args


if __name__ == "__main__":
    evaluate(parse_args())
