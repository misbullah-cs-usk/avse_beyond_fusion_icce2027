import torch
import torch.nn as nn


CRITIC_SCORE_FIELDS = (
    'intelligibility',
    'noise_suppression',
    'speaker_preservation',
    'distortion',
    'content_fidelity',
    'av_synchronization',
    'overall_quality',
    'improvement_over_mixture',
)
OVERALL_QUALITY_INDEX = CRITIC_SCORE_FIELDS.index('overall_quality')
IMPROVEMENT_INDEX = CRITIC_SCORE_FIELDS.index('improvement_over_mixture')


class DistilledAudioVisualCritic(nn.Module):
    """Small differentiable critic trained from offline LLM/Omni critic scores."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(12, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, len(CRITIC_SCORE_FIELDS)),
        )

    def _features(self, enhanced, mixture, video=None):
        if enhanced.dim() == 3:
            enhanced = enhanced.squeeze(1)
        if mixture.dim() == 3:
            mixture = mixture.squeeze(1)
        common_length = min(enhanced.shape[-1], mixture.shape[-1])
        enhanced = enhanced[..., :common_length]
        mixture = mixture[..., :common_length]
        residual = enhanced - mixture
        enhanced_centered = enhanced - enhanced.mean(dim=-1, keepdim=True)
        mixture_centered = mixture - mixture.mean(dim=-1, keepdim=True)
        correlation = torch.sum(enhanced_centered * mixture_centered, dim=-1) / (
            torch.linalg.vector_norm(enhanced_centered, dim=-1)
            * torch.linalg.vector_norm(mixture_centered, dim=-1)
        ).clamp_min(1e-8)
        audio_features = [
            enhanced.mean(dim=-1),
            enhanced.std(dim=-1),
            enhanced.abs().mean(dim=-1),
            torch.sqrt(torch.mean(enhanced**2, dim=-1).clamp_min(1e-8)),
            mixture.mean(dim=-1),
            mixture.std(dim=-1),
            residual.mean(dim=-1),
            residual.abs().mean(dim=-1),
            torch.sqrt(torch.mean(residual**2, dim=-1).clamp_min(1e-8)),
            correlation,
        ]
        if video is None:
            video_mean = torch.zeros_like(audio_features[0])
            video_motion = torch.zeros_like(audio_features[0])
        else:
            video_mean = video.mean(dim=tuple(range(1, video.dim())))
            if video.size(1) > 1:
                video_motion = (video[:, 1:] - video[:, :-1]).abs().mean(dim=tuple(range(1, video.dim())))
            else:
                video_motion = torch.zeros_like(video_mean)
        return torch.stack([*audio_features, video_mean, video_motion], dim=-1)

    def predict_scores(self, enhanced, mixture, video=None):
        return self.network(self._features(enhanced, mixture, video))

    def score_to_scalar(self, scores):
        return scores[..., OVERALL_QUALITY_INDEX] + 0.25 * scores[..., IMPROVEMENT_INDEX]

    def forward(self, enhanced, mixture, video=None):
        return self.score_to_scalar(self.predict_scores(enhanced, mixture, video))
