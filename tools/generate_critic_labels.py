#!/usr/bin/env python3
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from critic_pipeline import CriticRequest, build_teacher_critic


def _scene_id(row, index):
    path = Path(str(row.get('enhanced_path') or row.get('noisy_path') or row.get('clean_path')))
    return path.stem.replace('_target', '').replace('_mixed', '').replace('_enhanced', '') or f'sample_{index}'


def _load_completed_scene_ids(path):
    completed = set()
    if not path.exists():
        return completed
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get('ok', True) and record.get('scene_id'):
                completed.add(str(record['scene_id']))
    return completed


def _write_jsonl(handle, record):
    handle.write(json.dumps(record, sort_keys=True) + '\n')
    handle.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', required=True, help='CSV with clean_path,noisy_path,enhanced_path and optional video_path.')
    parser.add_argument('--output-jsonl', required=True)
    parser.add_argument('--error-jsonl', help='Where failed critic responses/errors are written.')
    parser.add_argument('--overwrite', action='store_true', help='Overwrite existing output and error JSONL files.')
    parser.add_argument('--no-resume', action='store_true', help='Do not skip scene IDs already present in output JSONL.')
    parser.add_argument('--max-errors', type=int, default=1000, help='Abort after this many failures. Use a negative value to never abort.')
    parser.add_argument('--critic-name', default='dummy_omni_teacher', choices=['dummy_omni_teacher', 'qwen2_5_omni_3b'])
    parser.add_argument('--model-path', default='llm-models/Qwen2.5-Omni-3B')
    parser.add_argument('--max-new-tokens', type=int, default=512)
    parser.add_argument('--video-sample-fps', type=float, default=2.0)
    parser.add_argument('--max-video-frames', type=int, default=16)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    if args.limit:
        data = data.head(args.limit)
    critic = build_teacher_critic(
        args.critic_name,
        model_path=args.model_path,
        max_new_tokens=args.max_new_tokens,
        video_sample_fps=args.video_sample_fps,
        max_video_frames=args.max_video_frames,
    )
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    error_path = Path(args.error_jsonl) if args.error_jsonl else output_path.with_name(f'{output_path.stem}_errors.jsonl')
    error_path.parent.mkdir(parents=True, exist_ok=True)

    if args.overwrite:
        output_path.unlink(missing_ok=True)
        error_path.unlink(missing_ok=True)

    resume = not args.no_resume and not args.overwrite
    completed_scene_ids = _load_completed_scene_ids(output_path) if resume else set()
    output_mode = 'a' if resume else 'w'
    skipped = 0
    written = 0
    errors = 0

    with output_path.open(output_mode, encoding='utf-8') as handle, error_path.open('a', encoding='utf-8') as error_handle:
        progress = tqdm(data.iterrows(), total=len(data), desc='Critic labels', unit='sample')
        for index, row in progress:
            if 'enhanced_path' not in row or pd.isna(row['enhanced_path']):
                raise ValueError('Input CSV must contain enhanced_path for critic label generation.')
            scene_id = _scene_id(row, index)
            if scene_id in completed_scene_ids:
                skipped += 1
                progress.set_postfix(written=written, skipped=skipped, errors=errors)
                continue
            request = CriticRequest(
                scene_id=scene_id,
                clean_reference_path=Path(str(row['clean_path'])),
                noisy_mixture_path=Path(str(row['noisy_path'])),
                enhanced_path=Path(str(row['enhanced_path'])),
                video_path=Path(str(row['video_path'])) if 'video_path' in row and not pd.isna(row['video_path']) else None,
            )
            try:
                score, raw = critic.score(request)
                record = {
                    'ok': True,
                    'scene_id': request.scene_id,
                    'clean_path': str(request.clean_reference_path),
                    'mixture_path': str(request.noisy_mixture_path),
                    'enhanced_path': str(request.enhanced_path),
                    'video_path': str(request.video_path) if request.video_path else None,
                    'critic_name': critic.name,
                    'critic_version': critic.version,
                    'score': asdict(score),
                    'raw_response': raw,
                }
                _write_jsonl(handle, record)
                completed_scene_ids.add(scene_id)
                written += 1
            except Exception as exc:
                errors += 1
                error_record = {
                    'ok': False,
                    'scene_id': request.scene_id,
                    'clean_path': str(request.clean_reference_path),
                    'mixture_path': str(request.noisy_mixture_path),
                    'enhanced_path': str(request.enhanced_path),
                    'video_path': str(request.video_path) if request.video_path else None,
                    'critic_name': critic.name,
                    'critic_version': critic.version,
                    'error_type': exc.__class__.__name__,
                    'error': str(exc),
                    'raw_response': getattr(exc, 'raw_response', None),
                }
                _write_jsonl(error_handle, error_record)
                if args.max_errors >= 0 and errors > args.max_errors:
                    raise RuntimeError(f'Exceeded --max-errors={args.max_errors}; latest error: {exc}') from exc
            progress.set_postfix(written=written, skipped=skipped, errors=errors)

    print(f'Wrote critic labels: {output_path}')
    print(f'Wrote critic errors: {error_path}')
    print(f'Summary: written={written}, skipped={skipped}, errors={errors}')


if __name__ == '__main__':
    main()
