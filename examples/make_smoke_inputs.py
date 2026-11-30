"""Create synthetic aligned WAV and lip-cache fixtures; not a quality benchmark."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import wavfile


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output_dir', type=Path)
    args = p.parse_args()
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=False)
    rate, frames = 16000, 80  # 3.2 s: exercises an incomplete final chunk.
    t = np.arange(int(rate * frames / 25), dtype=np.float64) / rate
    rng = np.random.default_rng(42)
    clean = .2 * np.sin(2 * np.pi * 223 * t) * (.6 + .4 * np.sin(2 * np.pi * 3 * t))
    noisy = clean + .04 * rng.standard_normal(len(t))
    wavfile.write(directory / 'clean.wav', rate, clean.astype(np.float32))
    wavfile.write(directory / 'noisy.wav', rate, noisy.astype(np.float32))
    roi = rng.integers(10, 230, size=(frames, 88, 88, 3), dtype=np.uint8)
    np.save(directory / 'lips.npy', roi, allow_pickle=False)
    (directory / 'manifest.csv').write_text('id,noisy_path,clean_path,lip_path,fps\nsynthetic,noisy.wav,clean.wav,lips.npy,25\n')
    print(f'Wrote synthetic software-test inputs to {directory}')
