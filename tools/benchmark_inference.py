#!/usr/bin/env python3
import argparse
import json
import os
import statistics
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from config import Config
from evaluate import _enhance_full_utterance
from utils.model_factory import build_model


def benchmark(run_dir, warmup, repeats):
    with open(os.path.join(run_dir, 'config.json')) as file:
        payload = json.load(file)
    cfg = Config()
    for key, value in payload.items():
        if key != 'command_args':
            setattr(cfg, key, value)
    cfg.device = 'cuda'

    model = build_model(cfg).cuda().eval()
    checkpoint = torch.load(
        os.path.join(run_dir, 'checkpoints', 'best.pt'),
        map_location='cuda',
    )
    model.load_state_dict(checkpoint.get('model_state_dict', checkpoint), strict=False)

    generator = torch.Generator(device='cuda').manual_seed(42)
    audio = torch.randn(1, 1, int(cfg.audio_duration * cfg.sample_rate), device='cuda', generator=generator)
    video = None
    if cfg.fusion_type != 'audio_only':
        height, width = cfg.lip_crop_size
        video = torch.randn(1, cfg.num_frames, 3, height, width, device='cuda', generator=generator)

    def infer():
        return _enhance_full_utterance(model, audio, video, cfg.video_fps, cfg, 1)

    with torch.inference_mode():
        for _ in range(warmup):
            infer()
        torch.cuda.synchronize()
        samples = []
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            infer()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))

    result = {
        'run': os.path.basename(run_dir.rstrip('/')),
        'latency_ms_median': statistics.median(samples),
        'latency_ms_mean': statistics.mean(samples),
        'latency_ms_stdev': statistics.stdev(samples) if len(samples) > 1 else 0.0,
        'repeats': repeats,
        'warmup': warmup,
        'audio_seconds': cfg.audio_duration,
        'batch_size': 1,
        'device': torch.cuda.get_device_name(0),
    }
    del model, checkpoint, audio, video
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dirs', nargs='+')
    parser.add_argument('--warmup', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--output')
    args = parser.parse_args()
    results = [benchmark(path, args.warmup, args.repeats) for path in args.run_dirs]
    text = json.dumps(results, indent=2)
    if args.output:
        with open(args.output, 'w') as file:
            file.write(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
