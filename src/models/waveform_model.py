import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from models.pretrained_visual import PretrainedResNetVisualEncoder
from models.qformer_utils import QFormerVisualMixin
from models.visual_encoder import Separable3DCNN


class TCNBlock(nn.Module):
    def __init__(self, channels, hidden_channels, dilation):
        super().__init__()
        padding = dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, hidden_channels, 1),
            nn.PReLU(),
            nn.GroupNorm(1, hidden_channels),
            nn.Conv1d(
                hidden_channels,
                hidden_channels,
                3,
                padding=padding,
                dilation=dilation,
                groups=hidden_channels,
            ),
            nn.PReLU(),
            nn.GroupNorm(1, hidden_channels),
            nn.Conv1d(hidden_channels, channels, 1),
        )

    def forward(self, x):
        return x + self.net(x)


class AVWaveformTCN(QFormerVisualMixin, nn.Module):
    """Lightweight AV-ConvTasNet-style waveform separator for AVSEC3 experiments."""

    def __init__(self, cfg=None, channels=128, hidden_channels=256, blocks=8, repeats=2):
        super().__init__()
        self.cfg = cfg or Config()
        self.modality_dropout = self.cfg.modality_dropout
        self.encoder = nn.Conv1d(1, channels, kernel_size=40, stride=20, padding=10, bias=False)
        self.decoder = nn.ConvTranspose1d(channels, 1, kernel_size=40, stride=20, padding=10, bias=False)
        if self.cfg.visual_encoder_type == 'pretrained_resnet':
            self.visual_encoder = PretrainedResNetVisualEncoder(
                out_channels=64,
                checkpoint_path=self.cfg.pretrained_visual_path,
                freeze=self.cfg.freeze_pretrained_visual,
            )
        else:
            self.visual_encoder = Separable3DCNN(in_channels=3, out_channels=64)
        self._init_qformer(input_dim=64, output_dim=64)
        self.visual_proj = nn.Linear(64, channels * 2)
        self.separator = nn.Sequential(
            *[
                TCNBlock(channels, hidden_channels, dilation=2 ** (idx % blocks))
                for idx in range(blocks * repeats)
            ]
        )
        self.mask = nn.Sequential(nn.Conv1d(channels, channels, 1), nn.Sigmoid())
        if self.cfg.visual_encoder_type != 'pretrained_resnet':
            self._load_pretrained_visual()

    def _load_pretrained_visual(self):
        path = self.cfg.pretrained_visual_path
        if not path:
            return
        state = torch.load(path, map_location='cpu')
        if isinstance(state, dict):
            state = state.get('model_state_dict', state.get('state_dict', state))
        current = self.visual_encoder.state_dict()
        compatible = {
            key: value
            for key, value in state.items()
            if key in current and current[key].shape == value.shape
        }
        self.visual_encoder.load_state_dict(compatible, strict=False)
        print(f'Loaded visual checkpoint {path}: {len(compatible)} compatible tensors.')
        if self.cfg.freeze_pretrained_visual:
            for param in self.visual_encoder.parameters():
                param.requires_grad = False

    def _maybe_drop_visual(self, visual):
        if self.training and self.modality_dropout > 0:
            keep = torch.rand(visual.size(0), 1, 1, device=visual.device) >= self.modality_dropout
            visual = visual * keep.to(dtype=visual.dtype)
        return visual

    def forward(self, noisy_audio, video_frames):
        if noisy_audio.dim() == 2:
            noisy_audio = noisy_audio.unsqueeze(1)
        length = noisy_audio.size(-1)
        encoded = self.encoder(noisy_audio)
        if self.cfg.fusion_type == 'audio_only':
            separated = self.separator(encoded)
            enhanced = self.decoder(encoded * self.mask(separated))
            return enhanced[..., :length]

        visual = self.visual_encoder.sequence_features(video_frames)
        visual = self._maybe_drop_visual(visual)
        visual = self._apply_qformer(visual, target_frames=encoded.size(-1))
        visual = F.interpolate(
            visual.transpose(1, 2),
            size=encoded.size(-1),
            mode='linear',
            align_corners=False,
        ).transpose(1, 2)
        gamma, beta = self.visual_proj(visual).chunk(2, dim=-1)
        conditioned = encoded * (1.0 + gamma.transpose(1, 2)) + beta.transpose(1, 2)
        separated = self.separator(conditioned)
        enhanced = self.decoder(encoded * self.mask(separated))
        return enhanced[..., :length]
