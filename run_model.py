#!/usr/bin/env python3
"""Strict, offline inference/evaluation with the release CRN and Mamba weights."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def index():
    x = json.loads((ROOT / 'pretrained/models.json').read_text())
    if x.get('schema') != 1:
        raise ValueError('Unsupported model index schema')
    return x['models']


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def load_model(spec, requested_device, weights_dir):
    import torch
    from safetensors.torch import load_file
    from config import Config
    from utils.model_factory import build_model

    if requested_device == 'auto':
        requested_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested_device == 'cpu' and spec['backbone'] == 'mamba':
        raise ValueError('This Mamba implementation requires CUDA. Select a CRN model for CPU inference.')
    if requested_device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable. Check the PyTorch build, driver and device visibility.')
    path = weights_dir / spec['filename']
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. See pretrained/README.md.')
    if path.stat().st_size != spec['bytes'] or digest(path) != spec['sha256']:
        raise ValueError(f'Weight size or SHA-256 mismatch: {path}')
    cfg = Config()
    for name, value in spec['inference'].items():
        if not hasattr(cfg, name):
            raise ValueError(f'Unknown config key: {name}')
        setattr(cfg, name, value)
    cfg.device = requested_device
    cfg.pretrained_visual_path = None  # The release state includes the trained visual encoder.
    model = build_model(cfg)
    model.load_state_dict(load_file(str(path), device='cpu'), strict=True)
    return model.eval().to(cfg.device), cfg


def read_mono(path, sample_rate, *, reference=False):
    import numpy as np
    from scipy.io import wavfile

    rate, wave = wavfile.read(path)
    if wave.ndim != 1 or rate != sample_rate or not len(wave):
        raise ValueError(f'{path}: expected nonempty mono PCM/float WAV at {sample_rate} Hz')
    signal = wave.astype(np.float32)
    if np.issubdtype(wave.dtype, np.signedinteger):
        limits = np.iinfo(wave.dtype)
        # Historical metrics and dataset loaders used different PCM scale conventions.
        signal /= limits.max if reference else max(abs(limits.min), limits.max)
    elif not np.issubdtype(wave.dtype, np.floating):
        raise ValueError(f'{path}: only signed PCM or float WAV is supported')
    if not np.isfinite(signal).all():
        raise ValueError(f'{path}: non-finite samples')
    return signal


def enhance(model, cfg, noisy, lip, fps, chunk_batch_size):
    import math
    import numpy as np
    import torch
    from evaluate import _enhance_full_utterance

    signal = read_mono(noisy, cfg.sample_rate)
    cache = np.load(lip, allow_pickle=False, mmap_mode='r')
    if cache.ndim != 4 or not len(cache) or cache.shape[1:] != (*cfg.lip_crop_size, 3) or cache.dtype != np.uint8:
        raise ValueError(f'{lip}: expected nonempty uint8 [frames,{cfg.lip_crop_size[0]},{cfg.lip_crop_size[1]},3] array')
    if not math.isfinite(fps) or not math.isclose(fps, cfg.video_fps, abs_tol=.01, rel_tol=0):
        raise ValueError(f'Expected verified {cfg.video_fps} fps for this checkpoint; got {fps}')
    audio_seconds, video_seconds = len(signal) / cfg.sample_rate, len(cache) / fps
    if abs(audio_seconds - video_seconds) > max(0.12, 0.05 * audio_seconds):
        raise ValueError(f'{lip}: audio/video durations {audio_seconds:.3f}/{video_seconds:.3f} s disagree. Verify AV timing; no implicit FPS correction.')
    a = torch.from_numpy(signal)[None, None].to(cfg.device)
    v = torch.from_numpy(cache.astype(np.float32) / 255.).permute(0, 3, 1, 2)[None].to(cfg.device)
    with torch.inference_mode():
        output = _enhance_full_utterance(model, a, v, fps, cfg, chunk_batch_size).flatten().cpu().numpy()
    if output.shape != signal.shape or not np.isfinite(output).all():
        raise ValueError('Enhancement returned wrong length or non-finite samples')
    return output


def resolve_relative(path, folder):
    return (folder / path).resolve(strict=True)


def evaluate_manifest(model, cfg, args, spec):
    import numpy as np
    from evaluate import si_sdr_numpy, pesq, stoi

    with args.manifest.open(newline='') as handle:
        reader = csv.DictReader(handle)
        required = {'id', 'noisy_path', 'clean_path', 'lip_path', 'fps'}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f'Manifest requires columns: {sorted(required)}')
        rows = list(reader)
    ids = [row['id'] for row in rows]
    if not ids or any(not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('Manifest needs nonempty unique utterance IDs')
    folder = args.manifest.resolve().parent
    results = []
    for row in rows:
        pred = enhance(model, cfg, resolve_relative(row['noisy_path'], folder),
                       resolve_relative(row['lip_path'], folder), float(row['fps']), args.chunk_batch_size)
        target = read_mono(resolve_relative(row['clean_path'], folder), cfg.sample_rate, reference=True)
        if target.shape != pred.shape:
            raise ValueError(f'{row["id"]}: reference and enhanced audio lengths do not match')
        record = {'id': row['id'], 'si_sdr': float(si_sdr_numpy(pred, target)),
                  'pesq': float(pesq(cfg.sample_rate, target, pred, 'wb')),
                  'stoi': float(stoi(target, pred, cfg.sample_rate, extended=False))}
        if not all(np.isfinite(record[k]) for k in ('si_sdr', 'pesq', 'stoi')):
            raise ValueError(f'{row["id"]}: non-finite score')
        results.append(record)
    with args.output.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    out = {'manifest_sha256': digest(args.manifest), 'model': args.model, 'model_sha256': spec['sha256'],
           'device': cfg.device, 'chunk_batch_size': args.chunk_batch_size, 'utterances': len(rows),
           'metrics': {k: float(np.mean([r[k] for r in results])) for k in ('pesq', 'stoi', 'si_sdr')}}
    print(json.dumps(out, indent=2))


def main():
    available = index()
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action', required=True)
    sub.add_parser('list', help='List published model identifiers and expected assets')
    for command in ('infer', 'evaluate'):
        parser = sub.add_parser(command)
        parser.add_argument('--model', required=True, choices=sorted(available))
        parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
        parser.add_argument('--weights-dir', type=Path, default=ROOT / 'pretrained')
        parser.add_argument('--chunk-batch-size', type=int, default=1 if command == 'infer' else 8)
        parser.add_argument('--output', type=Path, required=True)
        if command == 'infer':
            parser.add_argument('--noisy', required=True, type=Path)
            parser.add_argument('--lip-cache', required=True, type=Path)
            parser.add_argument('--fps', required=True, type=float)
        else:
            parser.add_argument('--manifest', required=True, type=Path)
    args = p.parse_args()
    if args.action == 'list':
        for model, spec in sorted(available.items()):
            print(f'{model:20} {spec["filename"]}')
        return
    if args.chunk_batch_size < 1 or args.output.exists():
        p.error('Require a positive --chunk-batch-size and a new output file')
    try:
        spec = available[args.model]
        model, cfg = load_model(spec, args.device, args.weights_dir)
        if args.action == 'infer':
            from scipy.io import wavfile
            audio = enhance(model, cfg, args.noisy, args.lip_cache, args.fps, args.chunk_batch_size)
            with args.output.open('xb') as f:
                wavfile.write(f, cfg.sample_rate, audio)
            print(f'Wrote {args.output} ({len(audio)} samples, {cfg.sample_rate} Hz)')
        else:
            evaluate_manifest(model, cfg, args, spec)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        p.exit(1, f'error: {exc}\n')


if __name__ == '__main__':
    main()
