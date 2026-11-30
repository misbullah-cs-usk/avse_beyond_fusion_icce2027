from pathlib import Path

import torch.nn as nn


def _resolve_path(path_value, default=None):
    if not path_value:
        return default
    path = Path(path_value)
    if path.exists():
        return str(path)

    src_dir = Path(__file__).resolve().parents[1]
    root_dir = Path(__file__).resolve().parents[2]
    for base in (root_dir, src_dir):
        candidate = base / path
        if candidate.exists():
            return str(candidate)
    return str(path)


class AVHuBERTPerceptualLoss(nn.Module):
    """Lazy wrapper around the local AV-HuBERT perceptual losses."""

    def __init__(
        self,
        checkpoint_path,
        repo_dir=None,
        mode='audio',
        distance='cosine',
        device='cuda',
    ):
        super().__init__()
        if mode not in ('audio', 'video_gated'):
            raise ValueError(f'Unknown AVHuBERT perceptual loss mode: {mode}')
        if distance not in ('l1', 'l2', 'cosine'):
            raise ValueError(f'Unknown AVHuBERT perceptual distance: {distance}')

        self.mode = mode
        src_dir = Path(__file__).resolve().parents[1]
        checkpoint_path = _resolve_path(checkpoint_path)
        repo_dir = _resolve_path(repo_dir, default=str(src_dir / 'third_party'))

        try:
            from third_party.avhubert.perceptual_loss_avhubert import (
                AVHuBERTPerceptualAudioLoss,
                AVHuBERTPerceptualVideoGatedLoss,
            )
        except ImportError as exc:
            raise RuntimeError(
                'AVHuBERT perceptual loss requires fairseq and the copied AVHuBERT '
                'package under src/third_party/avhubert.'
            ) from exc

        if mode == 'audio':
            self.loss = AVHuBERTPerceptualAudioLoss(
                ckpt_path=checkpoint_path,
                avhubert_repo_dir=repo_dir,
                device=device,
                distance=distance,
            )
        else:
            self.loss = AVHuBERTPerceptualVideoGatedLoss(
                ckpt_path=checkpoint_path,
                avhubert_repo_dir=repo_dir,
                device=device,
                distance=distance,
            )

    def forward(self, enhanced_audio, clean_audio, video=None):
        enhanced_audio = enhanced_audio.squeeze(1)
        clean_audio = clean_audio.squeeze(1)
        if self.mode == 'video_gated':
            if video is None:
                raise ValueError('video is required for AVHuBERT video_gated loss.')
            return self.loss(enhanced_audio, clean_audio, video)
        return self.loss(enhanced_audio, clean_audio)
