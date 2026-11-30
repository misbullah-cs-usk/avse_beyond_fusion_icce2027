import torch
import torch.nn as nn

from models.pretrained_visual import PretrainedResNetVisualEncoder

from .distilled_critic import CRITIC_SCORE_FIELDS, IMPROVEMENT_INDEX, OVERALL_QUALITY_INDEX


class MultimodalDistilledCritic(nn.Module):
    """Differentiable AV critic with waveform and pretrained lip embeddings."""

    def __init__(self, visual_checkpoint_path=None):
        super().__init__()
        self.audio_encoder = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=15, stride=5, padding=7),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv1d(32, 64, kernel_size=9, stride=4, padding=4),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv1d(64, 96, kernel_size=7, stride=4, padding=3),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.visual_encoder = PretrainedResNetVisualEncoder(
            out_channels=64,
            checkpoint_path=visual_checkpoint_path,
            freeze=True,
        )
        self.network = nn.Sequential(
            nn.Linear(96 + 64, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, len(CRITIC_SCORE_FIELDS)),
        )

    @staticmethod
    def _waveform(audio):
        return audio.squeeze(1) if audio.dim() == 3 else audio

    def _features(self, enhanced, mixture, video=None):
        enhanced = self._waveform(enhanced)
        mixture = self._waveform(mixture)
        common_length = min(enhanced.shape[-1], mixture.shape[-1])
        pair = torch.stack(
            [enhanced[..., :common_length], mixture[..., :common_length]],
            dim=1,
        )
        audio_features = self.audio_encoder(pair).squeeze(-1)

        if video is None:
            visual_features = audio_features.new_zeros(audio_features.size(0), 64)
        else:
            # The visual trunk remains a fixed feature extractor while the critic head learns.
            self.visual_encoder.eval()
            visual_features = self.visual_encoder.sequence_features(video).mean(dim=1)
        return torch.cat([audio_features, visual_features], dim=-1)

    def predict_scores(self, enhanced, mixture, video=None):
        # Teacher dimensions are defined on [0, 5]. Bounding the student
        # prevents reward optimization from exploiting out-of-range logits.
        return 5.0 * torch.sigmoid(self.network(self._features(enhanced, mixture, video)))

    @staticmethod
    def score_to_scalar(scores):
        return scores[..., OVERALL_QUALITY_INDEX] + 0.25 * scores[..., IMPROVEMENT_INDEX]

    def forward(self, enhanced, mixture, video=None):
        return self.score_to_scalar(self.predict_scores(enhanced, mixture, video))
