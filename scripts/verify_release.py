"""Validate the release metadata, optional local weight bytes, and tracked source tree."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import wave

ROOT = Path(__file__).resolve().parents[1]
DEMO_TRACKS = ('clean', 'noisy', 'crn-audio', 'crn-l2', 'crn-l4',
               'mamba-audio', 'mamba-l2', 'mamba-l4')
DEMO_WAVS = {f'demo/audio/{i:02d}/{track}.wav' for i in range(1, 11) for track in DEMO_TRACKS}


def verify(weights, tracked):
    data = json.loads((ROOT / 'pretrained/models.json').read_text())
    expected = {f'{corpus}-{b}-{o}' for corpus in ('avse3', 'tmsv') for b, o in [('mamba', 'l4'), ('crn', 'l4'), ('crn', 'l2')]}
    if data['schema'] != 1 or set(data['models']) != expected:
        raise ValueError('Model index does not contain the six expected releases')
    for key, row in data['models'].items():
        if row['filename'] != f'{key}.safetensors' or row['bytes'] < 1:
            raise ValueError(f'Bad filename or size for {key}')
        for name in ('sha256', 'archival_checkpoint_sha256', 'archival_config_sha256'):
            if not re.fullmatch('[a-f0-9]{64}', row[name]):
                raise ValueError(f'Invalid {name} for {key}')
        if weights:
            path = ROOT / 'pretrained' / row['filename']
            sha = hashlib.sha256()
            with path.open('rb') as f:
                for b in iter(lambda: f.read(8 << 20), b''):
                    sha.update(b)
            if path.stat().st_size != row['bytes'] or sha.hexdigest() != row['sha256']:
                raise ValueError(f'Corrupt or incorrect asset {path.name}')
    if tracked:
        names = subprocess.check_output(['git', '-C', str(ROOT), 'ls-files', '-z']).decode().split('\0')
        files = [ROOT / n for n in names if n]
        if not files:
            raise ValueError('No indexed files to verify')
        forbidden = {'.pt', '.pth', '.onnx', '.h5', '.safetensors', '.mp4', '.wav', '.flac', '.npy', '.csv', '.pem'}
        demo_files = {name for name in names if name.startswith('demo/audio/')}
        if demo_files and demo_files != DEMO_WAVS:
            raise ValueError('Expected only the complete set of 80 approved demo WAV paths')
        demo_lengths = {}
        for path in files:
            rel = path.relative_to(ROOT)
            demo_wav = rel.as_posix() in DEMO_WAVS
            if path.is_symlink() or (path.suffix.lower() in forbidden and not demo_wav) or path.name.startswith('.env') or path.stat().st_size >= 50 * 2**20:
                raise ValueError(f'Unexpected tracked binary/media/credential candidate: {rel}')
            if demo_wav:
                with wave.open(str(path), 'rb') as audio:
                    frames = audio.getnframes()
                    if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2) or not 0 < frames <= 16000 * 30:
                        raise ValueError(f'Invalid demo WAV format or duration: {rel}')
                    if demo_lengths.setdefault(path.parent, frames) != frames:
                        raise ValueError(f'Mismatched demo WAV duration: {rel}')
            if path.suffix in ('.py', '.sh', '.json', '.md', '.yml', '.yaml', '.html', '.js'):
                text = path.read_text()
                if re.search(r'/home/[a-z][a-z0-9._-]+/|-----BEGIN (?:OPENSSH|RSA|EC) PRIVATE KEY|\bgh[pousr]_[A-Za-z0-9]{30,}|\bhf_[A-Za-z0-9]{28,}', text):
                    raise ValueError(f'Private path or possible credential in {rel}')
            if path.suffix == '.py':
                ast.parse(text, filename=str(rel))
            if path.suffix == '.sh':
                subprocess.run(['bash', '-n', str(path)], check=True)
    print(f'PASS: {len(expected)} model records' + (' and weight hashes' if weights else '') + ('; tracked files and syntax' if tracked else ''))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', action='store_true')
    p.add_argument('--tracked', action='store_true')
    args = p.parse_args()
    verify(args.weights, args.tracked)
