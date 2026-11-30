"""Convert a toolkit split CSV into a local cached-input release manifest."""
import argparse
import csv
import math
import os
from pathlib import Path

import cv2
import numpy as np


def prepare(source, cache_dir, output, data_root):
    folder = output.resolve().parent
    entries = []
    video_by_cache = {}
    checked = {}
    with source.open(newline='') as f:
        reader = csv.DictReader(f)
        if not {'clean_path', 'noisy_path', 'video_path'} <= set(reader.fieldnames or []):
            raise ValueError('Input needs clean_path,noisy_path,video_path columns')
        for i, row in enumerate(reader):
            clean, noisy, video = ((data_root / row[k]).resolve(strict=True) for k in ('clean_path', 'noisy_path', 'video_path'))
            cache = (cache_dir / f'{video.stem}_lips.npy').resolve(strict=True)
            if video_by_cache.setdefault(cache, video) != video:
                raise ValueError(f'Cache basename collision: {video}')
            if video not in checked:
                cap = cv2.VideoCapture(str(video))
                try:
                    fps, frames = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or not math.isfinite(frames) or frames < 1:
                        raise ValueError(f'Could not verify video metadata: {video}')
                finally:
                    cap.release()
                array = np.load(cache, allow_pickle=False, mmap_mode='r')
                if array.shape != (int(frames), 88, 88, 3) or array.dtype != np.uint8:
                    raise ValueError(f'Cache and video frame count/shape/dtype disagree: {video}')
                checked[video] = fps
            entries.append(dict(id=row.get('id') or f'utt-{i:06d}', noisy_path=os.path.relpath(noisy, folder),
                                clean_path=os.path.relpath(clean, folder), lip_path=os.path.relpath(cache, folder), fps=checked[video]))
    if not entries or len({r['id'] for r in entries}) != len(entries):
        raise ValueError('Release manifest must contain unique IDs and at least one row')
    with output.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(entries[0]))
        w.writeheader()
        w.writerows(entries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--cache-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--data-root', type=Path, help='Base for relative paths in the input CSV (default: input CSV directory)')
    args = parser.parse_args()
    prepare(args.source, args.cache_dir, args.output, args.data_root or args.source.resolve().parent)
