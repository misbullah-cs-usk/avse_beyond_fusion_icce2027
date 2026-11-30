import argparse
import csv
import os
import sys
from multiprocessing import Pool, set_start_method
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from utils.dataset import AVSEC3Dataset

_DATASET = None
_OUTPUT_DIR = None
_OVERWRITE = False


def cache_path(output_dir, video_path):
    stem = Path(video_path).stem
    return os.path.join(output_dir, f'{stem}_lips.npy')


def init_worker(csv_path, output_dir, overwrite):
    global _DATASET, _OUTPUT_DIR, _OVERWRITE
    _DATASET = AVSEC3Dataset(csv_path, random_crop=False, lip_cache_dir=None)
    _OUTPUT_DIR = output_dir
    _OVERWRITE = overwrite


def close_worker_dataset():
    if _DATASET is not None and _DATASET.face_mesh is not None:
        _DATASET.face_mesh.close()


def process_video(dataset, video_path):
    cap = cv2.VideoCapture(video_path)
    crops = []
    detected = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        crop = dataset._extract_lip_region(frame)
        crops.append(crop)
        detected += int(np.any(crop))
    cap.release()
    if not crops:
        crops = [np.zeros((88, 88, 3), dtype=np.uint8)]
    return np.asarray(crops, dtype=np.uint8), detected


def process_video_path(video_path):
    out_path = cache_path(_OUTPUT_DIR, video_path)
    if os.path.exists(out_path) and not _OVERWRITE:
        crops = np.load(out_path, mmap_mode='r')
        frames = len(crops)
        detected = int(np.any(crops, axis=(1, 2, 3)).sum())
    else:
        crops, detected = process_video(_DATASET, video_path)
        np.save(out_path, crops)
        frames = len(crops)
    detection_rate = detected / frames if frames else 0.0
    return video_path, out_path, frames, detected, f'{detection_rate:.6f}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True)
    parser.add_argument('--output-dir', default='lip_cache')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    try:
        set_start_method('spawn')
    except RuntimeError:
        pass

    os.makedirs(args.output_dir, exist_ok=True)
    data = pd.read_csv(args.csv)
    if args.limit:
        data = data.head(args.limit)

    video_paths = data['video_path'].tolist()
    stats_path = os.path.join(args.output_dir, 'lip_cache_stats.csv')
    with open(stats_path, 'w', newline='') as stats_file:
        writer = csv.writer(stats_file)
        writer.writerow(['video_path', 'cache_path', 'frames', 'detected_frames', 'detection_rate'])
        if args.workers <= 1:
            init_worker(args.csv, args.output_dir, args.overwrite)
            iterator = (process_video_path(video_path) for video_path in video_paths)
            for result in tqdm(iterator, total=len(video_paths), desc='Precomputing lip crops'):
                writer.writerow(result)
            close_worker_dataset()
        else:
            with Pool(
                processes=args.workers,
                initializer=init_worker,
                initargs=(args.csv, args.output_dir, args.overwrite),
            ) as pool:
                iterator = pool.imap_unordered(process_video_path, video_paths, chunksize=1)
                for result in tqdm(iterator, total=len(video_paths), desc='Precomputing lip crops'):
                    writer.writerow(result)

    print(f'Wrote lip crops to: {args.output_dir}')
    print(f'Wrote stats to: {stats_path}')


if __name__ == '__main__':
    main()
