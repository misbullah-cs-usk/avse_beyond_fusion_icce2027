import argparse
import random
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cv2
import pandas as pd

from config import Config


def scene_id(path, suffix):
    return Path(path).name.replace(suffix, '')


def audio_duration(path):
    with wave.open(path) as wav:
        return wav.getframerate(), wav.getnframes() / wav.getframerate()


def video_info(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    duration = frames / fps if fps else 0.0
    return fps, frames, duration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='metadata/avse3/train_list_mono_avse3.csv')
    parser.add_argument('--samples', type=int, default=20)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    cfg = Config()
    data = pd.read_csv(args.csv)
    rng = random.Random(args.seed)
    indices = list(range(len(data)))
    if args.samples and args.samples < len(indices):
        indices = rng.sample(indices, args.samples)

    target_audio_samples = int(cfg.sample_rate * cfg.audio_duration)
    target_video_frames = int(cfg.video_fps * cfg.audio_duration)
    print(f'CSV: {args.csv}')
    print(f'Rows: {len(data)}')
    print(f'Configured segment: {cfg.audio_duration:.3f}s = {target_audio_samples} audio samples = {target_video_frames} video frames')

    failures = []
    for idx in sorted(indices):
        row = data.iloc[idx]
        clean_path = row['clean_path']
        noisy_path = row['noisy_path']
        video_path = row['video_path']
        clean_id = scene_id(clean_path, '_target.wav')
        noisy_id = scene_id(noisy_path, '_mixed.wav')
        video_id = scene_id(video_path, '_silent.mp4')
        sr, audio_sec = audio_duration(clean_path)
        fps, frames, video_sec = video_info(video_path)

        ok = (
            clean_id == noisy_id == video_id
            and sr == cfg.sample_rate
            and abs(fps - cfg.video_fps) < 0.01
            and audio_sec >= cfg.audio_duration
            and frames >= target_video_frames
        )
        status = 'OK' if ok else 'FAIL'
        print(
            f'{status} idx={idx} id={clean_id} '
            f'audio={audio_sec:.3f}s/{sr}Hz video={frames}f@{fps:.3f}fps/{video_sec:.3f}s'
        )
        if not ok:
            failures.append(idx)

    print(f'Sampled failures: {len(failures)} / {len(indices)}')
    if failures:
        print('Failed indices:', ', '.join(str(idx) for idx in failures[:50]))


if __name__ == '__main__':
    main()
