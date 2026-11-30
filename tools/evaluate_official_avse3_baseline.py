#!/usr/bin/env python3
import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "GPU-8071de9e-a954-9331-5885-7a5094045111")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import cv2
import numpy as np
from pesq import pesq
from pystoi import stoi
from scipy.io import wavfile
from tqdm import tqdm


SAMPLE_RATE = 16000
MAX_AUDIO_LENGTH = 40800
MAX_VIDEO_LENGTH = 64
VIDEO_FRAME_SIZE = (88, 88)


def _load_official_model(baseline_code_dir, weights_path):
    baseline_code_dir = str(Path(baseline_code_dir).resolve())
    sys.path.insert(0, baseline_code_dir)
    from model import AVSE

    model = AVSE(64, MAX_AUDIO_LENGTH, batch_size=1)
    model.load_weights(str(weights_path))
    return model


def _read_audio(path):
    sample_rate, audio = wavfile.read(path)
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz for {path}")
    if audio.ndim > 1:
        audio = audio[:, 0]
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / np.iinfo(audio.dtype).max
    else:
        audio = audio.astype(np.float32)
    return audio.astype(np.float32)


def _load_video(path):
    capture = cv2.VideoCapture(str(path))
    resized = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized.append(cv2.resize(gray, VIDEO_FRAME_SIZE))
    capture.release()
    if not resized:
        raise ValueError(f"No video frames read from {path}")
    video = np.asarray(resized, dtype=np.float32) / 255.0
    return video[..., np.newaxis]


def _pad_audio(audio):
    if len(audio) < MAX_AUDIO_LENGTH:
        return np.pad(audio, (0, MAX_AUDIO_LENGTH - len(audio)))
    return audio


def _pad_video(video):
    if len(video) < MAX_VIDEO_LENGTH:
        pad_width = ((0, MAX_VIDEO_LENGTH - len(video)), (0, 0), (0, 0), (0, 0))
        return np.pad(video, pad_width)
    return video


def _enhance_full_utterance(model, noisy_audio, video):
    enhanced_audio = np.zeros(len(noisy_audio), dtype=np.float32)
    for audio_start in range(0, len(noisy_audio), MAX_AUDIO_LENGTH):
        video_start = (audio_start // MAX_AUDIO_LENGTH) * MAX_VIDEO_LENGTH
        noisy_chunk = noisy_audio[audio_start:audio_start + MAX_AUDIO_LENGTH]
        video_chunk = video[video_start:video_start + MAX_VIDEO_LENGTH]
        inputs = {
            "noisy_audio": _pad_audio(noisy_chunk)[np.newaxis, ...],
            "video_frames": _pad_video(video_chunk)[np.newaxis, ...],
        }
        estimated = model.predict(inputs, verbose=0)[0].astype(np.float32)
        chunk_len = len(noisy_chunk)
        enhanced_audio[audio_start:audio_start + chunk_len] = estimated[:chunk_len]
    peak = np.max(np.abs(enhanced_audio))
    if peak > 0:
        enhanced_audio = enhanced_audio / peak
    return enhanced_audio


def _si_sdr(est, ref):
    length = min(len(est), len(ref))
    est = est[:length].astype(np.float64)
    ref = ref[:length].astype(np.float64)
    ref = ref / (np.linalg.norm(ref) + 1e-8)
    est = est / (np.linalg.norm(est) + 1e-8)
    target = np.dot(est, ref) * ref
    noise = est - target
    return 10.0 * np.log10(np.sum(target ** 2) / (np.sum(noise ** 2) + 1e-8))


def _scene_id(noisy_path):
    name = Path(noisy_path).name
    return name.replace("_mixed.wav", "").replace(".wav", "")


def evaluate(args):
    model = _load_official_model(args.baseline_code_dir, args.weights)
    output_dir = Path(args.output_dir)
    enhanced_dir = output_dir / "enhanced_wavs"
    enhanced_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(args.csv, newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    sample_rows = []
    pesq_scores = []
    stoi_scores = []
    sisdr_scores = []

    for row in tqdm(rows, desc="Evaluating official AVSE3 baseline", unit="sample"):
        clean_path = row.get("clean_path")
        noisy_path = row["noisy_path"]
        video_path = row["video_path"]
        scene = _scene_id(noisy_path)

        noisy_audio = _read_audio(noisy_path)
        video = _load_video(video_path)
        enhanced = _enhance_full_utterance(model, noisy_audio, video)

        enhanced_path = enhanced_dir / f"{scene}.wav"
        wavfile.write(enhanced_path, SAMPLE_RATE, enhanced.astype(np.float32))

        result = {
            "sample": scene,
            "enhanced_path": str(enhanced_path),
            "pesq": "",
            "stoi": "",
            "si_sdr": "",
        }
        if clean_path and Path(clean_path).is_file():
            clean = _read_audio(clean_path)
            length = min(len(clean), len(enhanced))
            clean = clean[:length]
            enhanced_for_metrics = enhanced[:length]
            pesq_value = pesq(SAMPLE_RATE, clean, enhanced_for_metrics, "wb")
            stoi_value = stoi(clean, enhanced_for_metrics, SAMPLE_RATE, extended=False)
            sisdr_value = _si_sdr(enhanced_for_metrics, clean)
            pesq_scores.append(pesq_value)
            stoi_scores.append(stoi_value)
            sisdr_scores.append(sisdr_value)
            result.update({
                "pesq": f"{pesq_value:.6f}",
                "stoi": f"{stoi_value:.6f}",
                "si_sdr": f"{sisdr_value:.6f}",
            })
        sample_rows.append(result)

    with open(output_dir / "eval_log.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["sample", "enhanced_path", "pesq", "stoi", "si_sdr"])
        writer.writeheader()
        writer.writerows(sample_rows)

    metrics = {
        "samples": len(rows),
        "samples_with_metrics": len(pesq_scores),
        "pesq": float(np.mean(pesq_scores)) if pesq_scores else None,
        "stoi": float(np.mean(stoi_scores)) if stoi_scores else None,
        "si_sdr": float(np.mean(sisdr_scores)) if sisdr_scores else None,
    }
    with open(output_dir / "eval_metrics.json", "w") as file:
        json.dump(metrics, file, indent=2, sort_keys=True)

    print(f"Evaluation directory: {output_dir}")
    print(f"Enhanced wavs: {enhanced_dir}")
    if pesq_scores:
        print(f"PESQ: {metrics['pesq']:.3f}, STOI: {metrics['stoi']:.3f}, SI-SDR: {metrics['si_sdr']:.2f} dB")
    else:
        print("No clean references found, so only enhanced wavs were generated.")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="metadata/avse3/test_list_mono_avse3.csv")
    parser.add_argument("--weights", default="pretrained/avse3_baseline/best_dev.weights.h5")
    parser.add_argument("--baseline-code-dir", default="/path/to/avse_challenge/baseline/avse3")
    parser.add_argument("--output-dir", default="egs/avse3/exp/official_avse3_baseline_pretrained/eval_test_full")
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
