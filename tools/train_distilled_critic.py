#!/usr/bin/env python3
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models.critics import CRITIC_SCORE_FIELDS, DistilledAudioVisualCritic, MultimodalDistilledCritic


def _read_audio(path, sample_rate):
    sr, audio = wavfile.read(path)
    if np.issubdtype(audio.dtype, np.integer):
        audio = audio.astype(np.float32) / max(float(np.iinfo(audio.dtype).max), 1.0)
    else:
        audio = audio.astype(np.float32)
        if np.max(np.abs(audio)) > 1.5:
            audio = audio / 32768.0
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != sample_rate:
        audio = resample_poly(audio, sample_rate, sr).astype(np.float32)
    return torch.from_numpy(audio.copy())


def _score_vector(score):
    return torch.tensor(
        [float('nan') if score.get(field) is None else float(score[field]) for field in CRITIC_SCORE_FIELDS],
        dtype=torch.float32,
    )


def _read_cached_video(video_path, lip_cache_dir, num_frames):
    if not lip_cache_dir:
        raise ValueError('--lip-cache-dir is required for the multimodal critic.')
    stem = Path(video_path).stem
    cache_path = Path(lip_cache_dir) / f'{stem}_lips.npy'
    if not cache_path.exists():
        raise FileNotFoundError(f'Missing lip cache: {cache_path}')
    frames = np.load(cache_path, mmap_mode='r')
    if len(frames) == 0:
        frames = np.zeros((1, 88, 88, 3), dtype=np.uint8)
    if len(frames) >= num_frames:
        indices = np.linspace(0, len(frames) - 1, num_frames).round().astype(np.int64)
        frames = np.asarray(frames[indices])
    else:
        frames = np.asarray(frames)
        frames = np.concatenate([frames, np.repeat(frames[-1:], num_frames - len(frames), axis=0)], axis=0)
    frames = frames.astype(np.float32) / 255.0
    return torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()


class CriticLabelDataset(Dataset):
    def __init__(self, jsonl_path, sample_rate, critic_type='legacy', lip_cache_dir=None, num_video_frames=75):
        self.records = []
        self.sample_rate = sample_rate
        self.critic_type = critic_type
        self.lip_cache_dir = lip_cache_dir
        self.num_video_frames = num_video_frames
        with Path(jsonl_path).open('r', encoding='utf-8') as handle:
            for line in handle:
                if line.strip():
                    self.records.append(json.loads(line))
        if not self.records:
            raise ValueError(f'No records found in {jsonl_path}')

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        enhanced = _read_audio(record['enhanced_path'], self.sample_rate)
        mixture = _read_audio(record['mixture_path'], self.sample_rate)
        length_difference = abs(enhanced.numel() - mixture.numel())
        if length_difference > int(round(0.05 * self.sample_rate)):
            raise ValueError(
                f"Critic record {record.get('scene_id', index)} is temporally misaligned: "
                f"enhanced={enhanced.numel() / self.sample_rate:.3f}s, "
                f"mixture={mixture.numel() / self.sample_rate:.3f}s. "
                'Regenerate labels from aligned full-utterance inputs.'
            )
        item = {
            'enhanced': enhanced,
            'mixture': mixture,
            'teacher_scores': _score_vector(record['score']),
        }
        if self.critic_type == 'multimodal':
            if not record.get('video_path'):
                raise ValueError(f"Missing video_path for critic record {record.get('scene_id', index)}")
            item['video'] = _read_cached_video(
                record['video_path'],
                self.lip_cache_dir,
                self.num_video_frames,
            )
        return item


def _pad_waveforms(waveforms):
    max_len = max(waveform.numel() for waveform in waveforms)
    output = waveforms[0].new_zeros(len(waveforms), max_len)
    for index, waveform in enumerate(waveforms):
        output[index, :waveform.numel()] = waveform
    return output


def _collate(items):
    batch = {
        'enhanced': _pad_waveforms([item['enhanced'] for item in items]),
        'mixture': _pad_waveforms([item['mixture'] for item in items]),
        'teacher_scores': torch.stack([item['teacher_scores'] for item in items]),
    }
    if 'video' in items[0]:
        batch['video'] = torch.stack([item['video'] for item in items])
    return batch


def _run_epoch(critic, loader, device, optimizer=None):
    training = optimizer is not None
    critic.train(training)
    total = 0.0
    batches = 0
    predictions = []
    references = []
    progress = tqdm(loader, desc='Critic train' if training else 'Critic dev', unit='batch')
    for batch in progress:
        enhanced = batch['enhanced'].to(device)
        mixture = batch['mixture'].to(device)
        teacher = batch['teacher_scores'].to(device)
        video = batch.get('video')
        if video is not None:
            video = video.to(device)
        with torch.set_grad_enabled(training):
            prediction = critic.predict_scores(enhanced, mixture, video=video)
            valid = torch.isfinite(teacher)
            loss = torch.nn.functional.smooth_l1_loss(
                prediction[valid],
                teacher[valid],
            )
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total += loss.item()
        batches += 1
        predictions.append(prediction.detach().cpu())
        references.append(teacher.detach().cpu())
        progress.set_postfix(loss=f'{total / batches:.4f}')
    prediction = torch.cat(predictions)
    reference = torch.cat(references)
    valid = torch.isfinite(reference)
    mae = torch.abs(prediction[valid] - reference[valid]).mean().item()
    return total / max(batches, 1), mae


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--labels-jsonl', required=True)
    parser.add_argument('--output-checkpoint', required=True)
    parser.add_argument('--sample-rate', type=int, default=16000)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--learning-rate', type=float, default=1e-3)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--critic-type', choices=['legacy', 'multimodal'], default='legacy')
    parser.add_argument('--dev-labels-jsonl')
    parser.add_argument('--lip-cache-dir')
    parser.add_argument('--dev-lip-cache-dir')
    parser.add_argument('--num-video-frames', type=int, default=75)
    parser.add_argument('--pretrained-visual-path')
    parser.add_argument('--global-seed', type=int, default=42)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--epoch-log')
    args = parser.parse_args()

    random.seed(args.global_seed)
    np.random.seed(args.global_seed)
    torch.manual_seed(args.global_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.global_seed)

    device = torch.device(args.device if args.device == 'cpu' or torch.cuda.is_available() else 'cpu')
    dataset = CriticLabelDataset(
        args.labels_jsonl,
        args.sample_rate,
        critic_type=args.critic_type,
        lip_cache_dir=args.lip_cache_dir,
        num_video_frames=args.num_video_frames,
    )
    generator = torch.Generator().manual_seed(args.global_seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=_collate,
        num_workers=args.num_workers,
        generator=generator,
    )
    dev_loader = None
    if args.dev_labels_jsonl:
        dev_dataset = CriticLabelDataset(
            args.dev_labels_jsonl,
            args.sample_rate,
            critic_type=args.critic_type,
            lip_cache_dir=args.dev_lip_cache_dir or args.lip_cache_dir,
            num_video_frames=args.num_video_frames,
        )
        dev_loader = DataLoader(
            dev_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=_collate,
            num_workers=args.num_workers,
        )
    if args.critic_type == 'multimodal':
        if not args.pretrained_visual_path:
            raise ValueError('--pretrained-visual-path is required for the multimodal critic.')
        critic = MultimodalDistilledCritic(args.pretrained_visual_path).to(device)
    else:
        critic = DistilledAudioVisualCritic().to(device)
    optimizer = torch.optim.Adam(
        [parameter for parameter in critic.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
    )

    best_loss = float('inf')
    output_path = Path(args.output_checkpoint)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epoch_log_path = Path(args.epoch_log) if args.epoch_log else output_path.with_name('epoch_log.csv')
    epoch_log_path.parent.mkdir(parents=True, exist_ok=True)
    with epoch_log_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=['epoch', 'train_loss', 'train_mae', 'dev_loss', 'dev_mae', 'best_dev_loss'],
        )
        writer.writeheader()
    for epoch in range(args.epochs):
        train_loss, train_mae = _run_epoch(critic, loader, device, optimizer=optimizer)
        if dev_loader is not None:
            dev_loss, dev_mae = _run_epoch(critic, dev_loader, device)
            selection_loss = dev_loss
        else:
            dev_loss, dev_mae = None, None
            selection_loss = train_loss
        print(
            f'Epoch {epoch + 1}/{args.epochs}: train_loss={train_loss:.4f}, train_mae={train_mae:.4f}, '
            f'dev_loss={dev_loss if dev_loss is not None else "n/a"}, '
            f'dev_mae={dev_mae if dev_mae is not None else "n/a"}'
        )
        if selection_loss < best_loss:
            best_loss = selection_loss
            torch.save(
                {
                    'model_state_dict': critic.state_dict(),
                    'critic_type': args.critic_type,
                    'epoch': epoch + 1,
                    'loss': selection_loss,
                    'train_loss': train_loss,
                    'dev_loss': dev_loss,
                    'score_fields': CRITIC_SCORE_FIELDS,
                    'global_seed': args.global_seed,
                },
                output_path,
            )
            print(f'Saved best critic checkpoint: {output_path} loss={selection_loss:.4f}')
        with epoch_log_path.open('a', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=['epoch', 'train_loss', 'train_mae', 'dev_loss', 'dev_mae', 'best_dev_loss'],
            )
            writer.writerow({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_mae': train_mae,
                'dev_loss': dev_loss,
                'dev_mae': dev_mae,
                'best_dev_loss': best_loss,
            })


if __name__ == '__main__':
    main()
