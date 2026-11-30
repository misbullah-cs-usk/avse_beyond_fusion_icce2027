#!/usr/bin/env python3
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from critic_pipeline import parse_critic_score_json


def _completed_ids(path):
    completed = set()
    if path.exists():
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    if record.get('scene_id'):
                        completed.add(str(record['scene_id']))
    return completed


def main():
    parser = argparse.ArgumentParser(description='Recover critic labels with complete scores but truncated text.')
    parser.add_argument('--error-jsonl', required=True)
    parser.add_argument('--output-jsonl', required=True)
    args = parser.parse_args()

    error_path = Path(args.error_jsonl)
    output_path = Path(args.output_jsonl)
    completed = _completed_ids(output_path)
    recovered = skipped = unrecoverable = 0
    with error_path.open(encoding='utf-8') as source, output_path.open('a', encoding='utf-8') as destination:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            scene_id = str(record.get('scene_id', ''))
            if not scene_id or scene_id in completed:
                skipped += 1
                continue
            try:
                score = parse_critic_score_json(record.get('raw_response') or '')
            except (ValueError, json.JSONDecodeError):
                unrecoverable += 1
                continue
            recovered_record = {
                key: record.get(key)
                for key in (
                    'scene_id', 'clean_path', 'mixture_path', 'enhanced_path', 'video_path',
                    'critic_name', 'critic_version', 'raw_response',
                )
            }
            recovered_record.update({
                'ok': True,
                'score': asdict(score),
                'recovered_from_truncated_response': True,
            })
            destination.write(json.dumps(recovered_record, sort_keys=True) + '\n')
            destination.flush()
            completed.add(scene_id)
            recovered += 1
    print(f'Recovered={recovered}, skipped={skipped}, unrecoverable={unrecoverable}')


if __name__ == '__main__':
    main()
