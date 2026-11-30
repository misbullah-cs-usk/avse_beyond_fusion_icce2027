#!/usr/bin/env python3
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from models.critics import CRITIC_SCORE_FIELDS, DistilledAudioVisualCritic, MultimodalDistilledCritic
from train_distilled_critic import CriticLabelDataset, _collate


def _correlation(function, prediction, reference):
    if prediction.size < 2 or np.ptp(prediction) == 0 or np.ptp(reference) == 0:
        return None
    value = float(function(prediction, reference).statistic)
    return value if math.isfinite(value) else None


def _field_metrics(prediction, reference):
    valid = np.isfinite(reference) & np.isfinite(prediction)
    prediction = prediction[valid]
    reference = reference[valid]
    error = prediction - reference
    return {
        'samples': int(valid.sum()),
        'mae': float(np.mean(np.abs(error))),
        'rmse': float(np.sqrt(np.mean(error**2))),
        'pearson': _correlation(pearsonr, prediction, reference),
        'spearman': _correlation(spearmanr, prediction, reference),
    }


def main():
    parser = argparse.ArgumentParser(description='Validate a distilled critic on held-out teacher labels.')
    parser.add_argument('--labels-jsonl', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--critic-type', choices=['auto', 'legacy', 'multimodal'], default='auto')
    parser.add_argument('--lip-cache-dir')
    parser.add_argument('--sample-rate', type=int, default=16000)
    parser.add_argument('--num-video-frames', type=int, default=75)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--minimum-samples', type=int, default=1000)
    parser.add_argument('--minimum-macro-pearson', type=float, default=0.2)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    checkpoint_type = checkpoint.get('critic_type', 'legacy')
    critic_type = checkpoint_type if args.critic_type == 'auto' else args.critic_type
    if critic_type != checkpoint_type:
        raise ValueError(f'Checkpoint type {checkpoint_type!r} does not match requested type {critic_type!r}.')
    if critic_type == 'multimodal':
        critic = MultimodalDistilledCritic()
    else:
        critic = DistilledAudioVisualCritic()
    state = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
    critic.load_state_dict(state, strict=True)

    device = torch.device(args.device if args.device == 'cpu' or torch.cuda.is_available() else 'cpu')
    critic = critic.to(device).eval()
    dataset = CriticLabelDataset(
        args.labels_jsonl,
        args.sample_rate,
        critic_type=critic_type,
        lip_cache_dir=args.lip_cache_dir,
        num_video_frames=args.num_video_frames,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=_collate,
        num_workers=args.num_workers,
    )

    predictions = []
    references = []
    with torch.inference_mode():
        for batch in tqdm(loader, desc='Critic validation', unit='batch'):
            video = batch.get('video')
            if video is not None:
                video = video.to(device)
            prediction = critic.predict_scores(
                batch['enhanced'].to(device),
                batch['mixture'].to(device),
                video=video,
            )
            predictions.append(prediction.cpu().numpy())
            references.append(batch['teacher_scores'].numpy())
    prediction = np.concatenate(predictions)
    reference = np.concatenate(references)

    fields = {
        field: _field_metrics(prediction[:, index], reference[:, index])
        for index, field in enumerate(CRITIC_SCORE_FIELDS)
    }
    finite_pearsons = [metrics['pearson'] for metrics in fields.values() if metrics['pearson'] is not None]
    macro_pearson = float(np.mean(finite_pearsons)) if finite_pearsons else None
    reward_fields = ('overall_quality', 'improvement_over_mixture')
    checks = {
        'minimum_samples': len(dataset) >= args.minimum_samples,
        'all_fields_have_finite_error': all(
            math.isfinite(metrics['mae']) and math.isfinite(metrics['rmse']) for metrics in fields.values()
        ),
        'macro_pearson_available': macro_pearson is not None,
        'reward_fields_have_finite_pearson': all(fields[field]['pearson'] is not None for field in reward_fields),
        'minimum_macro_pearson': macro_pearson is not None and macro_pearson >= args.minimum_macro_pearson,
    }
    report = {
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'labels_jsonl': str(Path(args.labels_jsonl).resolve()),
        'critic_type': critic_type,
        'samples': len(dataset),
        'macro_pearson': macro_pearson,
        'minimum_macro_pearson': args.minimum_macro_pearson,
        'fields': fields,
        'checks': checks,
        'passed': all(checks.values()),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / 'critic_validation_metrics.json').open('w', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write('\n')
    with (output_dir / 'critic_validation_metrics.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['field', 'samples', 'mae', 'rmse', 'pearson', 'spearman'])
        writer.writeheader()
        for field, metrics in fields.items():
            writer.writerow({'field': field, **metrics})

    print(json.dumps(report, indent=2, sort_keys=True))
    if not report['passed']:
        raise SystemExit('Critic validation failed; C2/C3 must not be trained with this checkpoint.')


if __name__ == '__main__':
    main()
