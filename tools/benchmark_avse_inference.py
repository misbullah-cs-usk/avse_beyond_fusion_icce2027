#!/usr/bin/env python3
"""Benchmark full-utterance AVSE inference with synchronized timing."""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import Config
from evaluate import _enhance_full_utterance
from utils.dataset import AVSEC3Dataset
from utils.model_factory import build_model


def _parse_args():
    parser = argparse.ArgumentParser(description="Benchmark full-utterance AVSE inference.")
    parser.add_argument("--csv", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-type", choices=["stft_crn", "stft_mamba"], required=True)
    parser.add_argument("--fusion-type", default="adaptive_gated")
    parser.add_argument("--visual-encoder-type", default="pretrained_resnet")
    parser.add_argument("--pretrained-visual-path", required=True)
    parser.add_argument("--lip-cache-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--inference-chunk-batch-size", type=int, default=1)
    parser.add_argument("--mamba-layers", type=int, default=4)
    parser.add_argument("--mamba-state-dim", type=int, default=16)
    parser.add_argument("--mamba-conv-kernel", type=int, default=4)
    parser.add_argument("--mamba-expand", type=int, default=2)
    parser.add_argument("--mamba-dropout", type=float, default=0.0)
    parser.add_argument("--use-qformer", action="store_true")
    parser.add_argument("--qformer-type", choices=["none", "fixed", "dynamic"], default="none")
    parser.add_argument("--qformer-hidden-dim", type=int, default=64)
    parser.add_argument("--qformer-fixed-token-count", type=int, default=4)
    parser.add_argument("--qformer-max-tokens", type=int, default=12)
    parser.add_argument("--qformer-budgets", default="1,2,4,8,12")
    parser.add_argument("--qformer-controller-type", choices=["trainable", "dummy"], default="trainable")
    parser.add_argument("--qformer-differentiable", action="store_true")
    parser.add_argument("--qformer-gumbel-temperature", type=float, default=1.0)
    args = parser.parse_args()
    if args.samples < 1 or args.warmup < 0 or args.inference_chunk_batch_size < 1:
        parser.error("samples and chunk batch size must be positive; warmup must be non-negative")
    return args


def _build_config(args):
    cfg = Config()
    cfg.model_type = args.model_type
    cfg.fusion_type = args.fusion_type
    cfg.visual_encoder_type = args.visual_encoder_type
    cfg.pretrained_visual_path = args.pretrained_visual_path
    cfg.test_lip_cache_dir = args.lip_cache_dir
    cfg.device = args.device
    cfg.mamba_layers = args.mamba_layers
    cfg.mamba_state_dim = args.mamba_state_dim
    cfg.mamba_conv_kernel = args.mamba_conv_kernel
    cfg.mamba_expand = args.mamba_expand
    cfg.mamba_dropout = args.mamba_dropout
    cfg.use_qformer = args.use_qformer
    cfg.qformer_type = args.qformer_type
    cfg.qformer_hidden_dim = args.qformer_hidden_dim
    cfg.qformer_fixed_token_count = args.qformer_fixed_token_count
    cfg.qformer_max_tokens = args.qformer_max_tokens
    cfg.qformer_budgets = [int(value) for value in args.qformer_budgets.split(",") if value]
    cfg.qformer_controller_type = args.qformer_controller_type
    cfg.qformer_differentiable = args.qformer_differentiable
    cfg.qformer_gumbel_temperature = args.qformer_gumbel_temperature
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA benchmark requested, but torch.cuda.is_available() is false.")
    return cfg


def _synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def _percentile(values, percentile):
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def benchmark(args):
    cfg = _build_config(args)
    dataset = AVSEC3Dataset(
        args.csv,
        random_crop=False,
        lip_cache_dir=args.lip_cache_dir,
        load_video=True,
        full_utterance=True,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    model = build_model(cfg).to(cfg.device)
    checkpoint = torch.load(args.checkpoint, map_location=cfg.device)
    state = checkpoint.get("model_state_dict", checkpoint)
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(
            "Checkpoint/model mismatch: "
            f"missing={incompatible.missing_keys[:8]}, "
            f"unexpected={incompatible.unexpected_keys[:8]}"
        )
    model.eval()

    first_batch = next(iter(loader))
    noisy = first_batch["noisy_audio"].to(cfg.device)
    video = first_batch["video"].to(cfg.device)
    video_fps = float(first_batch["video_fps"].item())
    with torch.inference_mode():
        for _ in range(args.warmup):
            _enhance_full_utterance(
                model, noisy, video, video_fps, cfg, args.inference_chunk_batch_size
            )
    _synchronize(cfg.device)

    if cfg.device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    records = []
    with torch.inference_mode():
        iterator = tqdm(loader, total=min(args.samples, len(dataset)), desc="Benchmark", unit="sample")
        for index, batch in enumerate(iterator):
            if index >= args.samples:
                break
            noisy = batch["noisy_audio"].to(cfg.device)
            video = batch["video"].to(cfg.device)
            video_fps = float(batch["video_fps"].item())
            duration = noisy.size(-1) / cfg.sample_rate
            _synchronize(cfg.device)
            start = time.perf_counter()
            result = _enhance_full_utterance(
                model,
                noisy,
                video,
                video_fps,
                cfg,
                args.inference_chunk_batch_size,
                collect_qformer=cfg.use_qformer,
            )
            _synchronize(cfg.device)
            latency = time.perf_counter() - start
            if cfg.use_qformer:
                _, token_records = result
                selected_tokens = float(np.mean([row["selected_tokens"] for row in token_records]))
            else:
                selected_tokens = float(cfg.num_frames)
            records.append({
                "sample": index,
                "duration_seconds": duration,
                "latency_seconds": latency,
                "real_time_factor": latency / duration,
                "mean_visual_tokens": selected_tokens,
            })

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "benchmark_log.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    latencies = [row["latency_seconds"] for row in records]
    rtfs = [row["real_time_factor"] for row in records]
    token_counts = [row["mean_visual_tokens"] for row in records]
    qformer_parameters = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if "qformer" in name
    )
    metrics = {
        "scope": "model inference including STFT, enhancement, and ISTFT; excluding data loading and host-to-device transfer",
        "samples": len(records),
        "warmup_iterations": args.warmup,
        "inference_chunk_batch_size": args.inference_chunk_batch_size,
        "latency_seconds": {
            "mean": float(np.mean(latencies)),
            "median": float(np.median(latencies)),
            "p95": _percentile(latencies, 95),
        },
        "real_time_factor": {
            "mean": float(np.mean(rtfs)),
            "median": float(np.median(rtfs)),
            "p95": _percentile(rtfs, 95),
        },
        "visual_tokens": {
            "mean_per_utterance_chunk": float(np.mean(token_counts)),
            "median_per_utterance_chunk": float(np.median(token_counts)),
        },
        "parameters": {
            "total": sum(parameter.numel() for parameter in model.parameters()),
            "trainable": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
            "qformer": qformer_parameters,
        },
        "peak_cuda_memory_mib": (
            float(torch.cuda.max_memory_allocated() / (1024 ** 2))
            if cfg.device == "cuda" else None
        ),
        "peak_cuda_reserved_mib": (
            float(torch.cuda.max_memory_reserved() / (1024 ** 2))
            if cfg.device == "cuda" else None
        ),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "command_args": vars(args),
    }
    with (output_dir / "benchmark_metrics.json").open("w") as file:
        json.dump(metrics, file, indent=2, sort_keys=True)
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    benchmark(_parse_args())
