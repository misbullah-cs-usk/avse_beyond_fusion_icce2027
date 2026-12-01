"""Build the local listening demo from authorized seed-42 TMSV archive files."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from pesq import pesq
from pystoi import stoi
from scipy.io import wavfile

DEMO = Path(__file__).resolve().parent
RATE = 16000
METRICS = ('pesq', 'stoi', 'si_sdr')
MODELS = ('crn', 'mamba')
NOISES = {'babycry': 'Baby cry', 'engine': 'Engine', 'music': 'Music',
          'pink': 'Pink noise', 'street': 'Street noise'}
# Floors avoid calling numerically negligible improvements a demo win.
MIN_GAIN = np.array([0.02, 0.002, 0.1])


def rows(path):
    with path.open(newline='') as file:
        return list(csv.DictReader(file))


def model_archive(root, model, variant, count):
    if variant == 'audio':
        name = f'stage0_baselines_seed42/stft_{model}_audio_only_tmsv_s0'
    else:
        objective = {'l2': 'l2_wavlm', 'l4': 'l4_wavlm_uw_so'}[variant]
        name = f'stage2_loss_seed42/stft_{model}_adaptive_gated_{objective}_tmsv_s2'
    folder = root / name / 'eval_full_test'
    manifest = rows(folder / 'enhanced_manifest.csv')
    log = rows(folder / 'eval_log.csv')
    if len(manifest) != count or len(log) != count:
        raise ValueError(f'Unexpected archive row count in {folder}')
    for index, (entry, metric) in enumerate(zip(manifest, log)):
        if (entry['sample'] != str(index) or metric['sample'] != str(index)
                or entry['enhanced_path'] != metric['enhanced_path']
                or int(entry['sample_rate']) != RATE):
            raise ValueError(f'Archive manifest and metric log disagree in {folder}')
    return manifest, log


def archived_metrics(row):
    try:
        return np.array([float(row[name]) for name in METRICS])
    except (ValueError, TypeError):
        return np.full(len(METRICS), np.nan)


def gains(scores):
    return np.stack([scores[f'{model}-{variant}'] - scores[f'{model}-audio']
                     for model in MODELS for variant in ('l2', 'l4')])


def read_wave(path):
    rate, samples = wavfile.read(path)
    if rate != RATE or samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError(f'Expected finite 16 kHz mono audio: {path}')
    if samples.dtype == np.int16:
        return samples.astype(np.float32) / 32767
    if np.issubdtype(samples.dtype, np.floating):
        return samples.astype(np.float32)
    raise ValueError(f'Unsupported sample format: {path}')


def score(ref, audio):
    ref_unit = ref / (np.linalg.norm(ref) + 1e-8)
    audio_unit = audio / (np.linalg.norm(audio) + 1e-8)
    target = np.dot(audio_unit, ref_unit) * ref_unit
    error = audio_unit - target
    si_sdr = 10 * np.log10(np.sum(target**2) / (np.sum(error**2) + 1e-8))
    return np.array([pesq(RATE, ref, audio, 'wb'), stoi(ref, audio, RATE), si_sdr])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tmsv_dir', type=Path, help='Path to egs/tmsv in the archival toolkit')
    args = parser.parse_args()
    tmsv = args.tmsv_dir.resolve()
    root = tmsv / 'exp_conference_stages'
    baseline = rows(root / 'stage0_baselines_seed42/noisy_mixture_test/eval_full_test/eval_log.csv')
    if len(baseline) != 3600:
        raise ValueError('Expected the 3,600-row seed-42 TMSV noisy log, not the paper-style split')
    archives = {f'{model}-{variant}': model_archive(root, model, variant, len(baseline))
                for model in MODELS for variant in ('audio', 'l2', 'l4')}
    candidates = []
    for index, noisy in enumerate(baseline):
        scores = {'noisy': archived_metrics(noisy)}
        for key, (manifest, log) in archives.items():
            if manifest[index]['clean_path'] != noisy['clean_path']:
                raise ValueError(f'Clean-reference order disagrees at row {index} for {key}')
            scores[key] = archived_metrics(log[index])
        delta = gains(scores)
        if all(np.isfinite(value).all() for value in scores.values()) and (delta >= MIN_GAIN).all():
            candidates.append((float(delta[:, 0].min()), index, scores))

    counts, used, selected = Counter(), set(), []
    for _, index, logged in sorted(candidates, key=lambda item: (-item[0], item[1])):
        row = baseline[index]
        clean, noisy = Path(row['clean_path']), Path(row['noisy_path'])
        noise, nominal_snr = noisy.parent.name.rsplit('_', maxsplit=1)
        if noise not in NOISES or counts[noise] >= 2 or clean in used:
            continue
        paths = {'clean': clean, 'noisy': noisy}
        paths.update({key: tmsv / manifest[index]['enhanced_path']
                      for key, (manifest, _) in archives.items()})
        raw = {key: read_wave(path) for key, path in paths.items()}
        # Use the same start, duration, and gain within each set; never level-match variants independently.
        length = min(map(len, raw.values()))
        raw = {key: samples[:length] for key, samples in raw.items()}
        gain = min(1.0, 0.999 / max(float(np.max(np.abs(samples))) for samples in raw.values()))
        pcm = {key: np.rint(samples * (32767 * gain)).astype(np.int16) for key, samples in raw.items()}
        ref = pcm['clean'].astype(np.float32) / 32767
        scores = {key: score(ref, pcm[key].astype(np.float32) / 32767) for key in logged}
        # Cross-check the actual demo audio against the archived logs before using it.
        tolerance = np.array([0.02, 0.005, 0.2])
        if not all((np.abs(scores[key] - logged[key]) <= tolerance).all() for key in scores):
            continue
        if not (gains(scores) >= MIN_GAIN).all():
            continue
        counts[noise] += 1
        used.add(clean)
        selected.append((NOISES[noise], int(nominal_snr.removesuffix('db').replace('n', '-')),
                         length / RATE, pcm, scores))
        if len(selected) == 10:
            break
    if len(selected) != 10:
        raise RuntimeError(f'Only {len(selected)} sets passed the export checks; no new files written')

    examples = []
    for i, (noise, snr, duration, pcm, scores) in enumerate(selected, start=1):
        folder = DEMO / 'audio' / f'{i:02d}'
        folder.mkdir(parents=True, exist_ok=True)
        for key, audio in pcm.items():
            wavfile.write(folder / f'{key}.wav', RATE, audio)
        examples.append({'id': folder.name, 'noise': noise, 'snr': snr,
                         'duration': round(duration, 2),
                         'scores': {key: values.round(4).tolist() for key, values in scores.items()}})
    (DEMO / 'examples.js').write_text('window.demoExamples = ' + json.dumps(examples, indent=2) + ';\n')
    print(f'Wrote {len(examples)} examples, eight tracks per example.')


if __name__ == '__main__':
    main()
