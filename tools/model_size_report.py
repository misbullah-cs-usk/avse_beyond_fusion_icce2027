#!/usr/bin/env python3
"""Report parameter count and FP32 parameter memory for experiment models."""

import argparse
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import Config
from utils.model_factory import build_model


def apply_config(config_path):
    with open(config_path) as file:
        payload = json.load(file)
    cfg = Config()
    for key, value in payload.items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    cfg.device = "cpu"
    base_dir = _infer_launch_dir(config_path, payload)
    for key in (
        "pretrained_visual_path",
        "wavlm_checkpoint_path",
        "avhubert_checkpoint_path",
        "avhubert_repo_dir",
    ):
        value = getattr(cfg, key, None)
        if isinstance(value, str) and value:
            path = Path(value)
            if not path.is_absolute():
                candidate = (base_dir / path).resolve()
                if candidate.exists():
                    setattr(cfg, key, str(candidate))
    return cfg, payload


def _infer_launch_dir(config_path, payload):
    run_dir = payload.get("run_dir")
    if run_dir:
        run_path = Path(run_dir)
        if not run_path.is_absolute():
            run_path = (config_path.parent / run_path).resolve()
        parts = run_path.parts
        if "exp_conference_stages" in parts:
            index = parts.index("exp_conference_stages")
            return Path(*parts[:index])
    marker = "exp_conference_stages"
    parts = config_path.resolve().parts
    if marker in parts:
        return Path(*parts[:parts.index(marker)])
    return config_path.parent


def count_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def fmt_params(value):
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{value / 1_000:.2f}K"
    return str(value)


def fmt_memory_mib(param_count):
    return f"{param_count * 4 / (1024 ** 2):.2f}MB"


def report_one(config_path):
    cfg, payload = apply_config(config_path)
    model = build_model(cfg)
    total, trainable = count_parameters(model)
    return {
        "run": payload.get("run_dir", str(config_path.parent)),
        "model_type": cfg.model_type,
        "fusion_type": cfg.fusion_type,
        "visual_encoder_type": cfg.visual_encoder_type,
        "total_params": total,
        "trainable_params": trainable,
        "param#": fmt_params(total),
        "trainable_param#": fmt_params(trainable),
        "memory": fmt_memory_mib(total),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="+", help="Run config.json files to inspect.")
    parser.add_argument("--csv-out", help="Optional CSV output path.")
    args = parser.parse_args()

    rows = [report_one(Path(path)) for path in args.configs]
    fields = [
        "run",
        "model_type",
        "fusion_type",
        "visual_encoder_type",
        "param#",
        "memory",
        "trainable_param#",
        "total_params",
        "trainable_params",
    ]

    if args.csv_out:
        csv_path = Path(args.csv_out)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    print("| Run | Model | Fusion | Param# | Memory | Trainable Param# |")
    print("|---|---|---|---:|---:|---:|")
    for row in rows:
        run_name = Path(row["run"]).name
        print(
            f"| `{run_name}` | `{row['model_type']}` | `{row['fusion_type']}` | "
            f"{row['param#']} | {row['memory']} | {row['trainable_param#']} |"
        )


if __name__ == "__main__":
    main()
