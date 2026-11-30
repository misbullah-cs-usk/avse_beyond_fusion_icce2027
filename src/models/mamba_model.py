import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from models.crn_model import CRNDecoder, CRNFusion, ResBlock
from models.pretrained_visual import PretrainedResNetVisualEncoder
from models.qformer_utils import QFormerVisualMixin
from models.visual_encoder import Separable3DCNN


def _get_mamba_cls():
    os.environ.setdefault("TILELANG_CACHE_DIR", os.path.join(os.getcwd(), ".cache", "tilelang"))
    os.makedirs(os.environ["TILELANG_CACHE_DIR"], exist_ok=True)
    try:
        from mamba_ssm import Mamba
    except Exception as exc:
        raise ImportError(
            "stft_mamba requires the mamba_ssm package. Install mamba-ssm in the "
            "training environment, or choose another --model-type."
        ) from exc
    return Mamba


class MambaTemporalBlock(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, dropout=0.0):
        super().__init__()
        mamba_cls = _get_mamba_cls()
        self.norm = nn.LayerNorm(dim)
        self.mamba = mamba_cls(
            d_model=dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x):
        x = x + self.dropout(self.mamba(self.norm(x)))
        x = x + self.dropout(self.ffn(x))
        return x


class MambaCRNEncoder(nn.Module):
    def __init__(
        self,
        base_channels=64,
        groups=8,
        mamba_layers=4,
        mamba_state_dim=16,
        mamba_conv_kernel=4,
        mamba_expand=2,
        mamba_dropout=0.0,
    ):
        super().__init__()
        bottleneck_channels = base_channels * 8
        self.down1 = ResBlock(1, base_channels, groups=groups)
        self.pool1 = nn.MaxPool2d(2, ceil_mode=True)
        self.down2 = ResBlock(base_channels, base_channels * 2, groups=groups)
        self.pool2 = nn.MaxPool2d(2, ceil_mode=True)
        self.down3 = ResBlock(base_channels * 2, base_channels * 4, groups=groups)
        self.pool3 = nn.MaxPool2d(2, ceil_mode=True)
        self.bottom_conv = ResBlock(base_channels * 4, bottleneck_channels, groups=groups)
        self.temporal = nn.Sequential(*[
            MambaTemporalBlock(
                bottleneck_channels,
                d_state=mamba_state_dim,
                d_conv=mamba_conv_kernel,
                expand=mamba_expand,
                dropout=mamba_dropout,
            )
            for _ in range(mamba_layers)
        ])
        self.temporal_proj = nn.Linear(bottleneck_channels, bottleneck_channels)

    def forward(self, x):
        x1 = self.down1(x)
        x2 = self.down2(self.pool1(x1))
        x3 = self.down3(self.pool2(x2))
        xb = self.bottom_conv(self.pool3(x3))

        batch, channels, freq, time = xb.shape
        seq = xb.mean(dim=2).permute(0, 2, 1).contiguous()
        seq = self.temporal(seq)
        seq = self.temporal_proj(seq).permute(0, 2, 1).unsqueeze(2)
        xb = xb + seq.expand(batch, channels, freq, time)
        return x1, x2, x3, xb


class AVSEMambaModel(QFormerVisualMixin, nn.Module):
    """STFT magnitude-mask model with a Mamba temporal bottleneck."""

    def __init__(self, cfg=None, base_channels=64):
        super().__init__()
        self.cfg = cfg or Config()
        self.fusion_type = self.cfg.fusion_type
        self.modality_dropout = self.cfg.visual_dropout if self.cfg.visual_dropout is not None else self.cfg.modality_dropout
        self.use_modality_aux_losses = self.cfg.use_modality_aux_losses
        self.audio_enc = MambaCRNEncoder(
            base_channels=base_channels,
            mamba_layers=self.cfg.mamba_layers,
            mamba_state_dim=self.cfg.mamba_state_dim,
            mamba_conv_kernel=self.cfg.mamba_conv_kernel,
            mamba_expand=self.cfg.mamba_expand,
            mamba_dropout=self.cfg.mamba_dropout,
        )
        self.audio_dec = CRNDecoder(base_channels=base_channels)
        self.audio_aux_dec = CRNDecoder(base_channels=base_channels) if self.use_modality_aux_losses else None
        self.visual_aux_dec = CRNDecoder(base_channels=base_channels) if self.use_modality_aux_losses else None
        self.visual_aux_proj = nn.Linear(64, base_channels * 8) if self.use_modality_aux_losses else None
        self.video_enc = self._build_visual_encoder()
        self._init_qformer(input_dim=64, output_dim=64)
        self.fusion = CRNFusion(
            fusion_type=self.fusion_type,
            video_dim=64,
            audio_dim=base_channels * 8,
            use_adaptive_gate=self.cfg.use_adaptive_modality_gate,
        )
        self.aux_outputs = {}

    def _build_visual_encoder(self):
        if self.cfg.visual_encoder_type == 'pretrained_resnet':
            return PretrainedResNetVisualEncoder(
                out_channels=64,
                checkpoint_path=self.cfg.pretrained_visual_path,
                freeze=self.cfg.freeze_pretrained_visual,
            )
        encoder = Separable3DCNN(in_channels=3, out_channels=64)
        path = self.cfg.pretrained_visual_path
        if path:
            state = torch.load(path, map_location='cpu')
            if isinstance(state, dict):
                state = state.get('model_state_dict', state.get('state_dict', state))
            current = encoder.state_dict()
            compatible = {
                key: value
                for key, value in state.items()
                if key in current and current[key].shape == value.shape
            }
            encoder.load_state_dict(compatible, strict=False)
            print(f'Loaded visual checkpoint {path}: {len(compatible)} compatible tensors.')
        if self.cfg.freeze_pretrained_visual:
            for param in encoder.parameters():
                param.requires_grad = False
        return encoder

    def _maybe_drop_visual(self, video_seq):
        if self.training and self.modality_dropout > 0:
            keep = torch.rand(video_seq.size(0), 1, 1, device=video_seq.device) >= self.modality_dropout
            video_seq = video_seq * keep.to(dtype=video_seq.dtype)
        return video_seq

    def forward(self, noisy_spec, video_frames=None):
        self.aux_outputs = {}
        real = noisy_spec[:, 0]
        imag = noisy_spec[:, 1]
        noisy_mag = torch.sqrt(real.pow(2) + imag.pow(2) + 1e-8).unsqueeze(1)

        x1, x2, x3, xb = self.audio_enc(noisy_mag)
        audio_bottleneck = xb
        if self.use_modality_aux_losses and self.audio_aux_dec is not None:
            audio_mask = self.audio_aux_dec(x1, x2, x3, audio_bottleneck)
            audio_mask = audio_mask[:, :, :noisy_spec.shape[-2], :noisy_spec.shape[-1]]
            self.aux_outputs['audio'] = noisy_spec * audio_mask
        if self.fusion_type != 'audio_only':
            video_seq = self.video_enc.sequence_features(video_frames)
            video_seq = self._maybe_drop_visual(video_seq)
            video_seq = self._apply_qformer(video_seq, target_frames=xb.size(-1))
            if self.use_modality_aux_losses and self.visual_aux_dec is not None:
                batch, channels, freq, time = xb.shape
                visual_bottleneck = self.visual_aux_proj(video_seq).transpose(1, 2).unsqueeze(2)
                visual_bottleneck = F.interpolate(visual_bottleneck, size=(freq, time), mode='bilinear', align_corners=False)
                z1 = torch.zeros_like(x1)
                z2 = torch.zeros_like(x2)
                z3 = torch.zeros_like(x3)
                visual_mask = self.visual_aux_dec(z1, z2, z3, visual_bottleneck)
                visual_mask = visual_mask[:, :, :noisy_spec.shape[-2], :noisy_spec.shape[-1]]
                self.aux_outputs['visual'] = noisy_spec * visual_mask
            xb = self.fusion(xb, video_seq)

        mask = self.audio_dec(x1, x2, x3, xb)
        mask = mask[:, :, :noisy_spec.shape[-2], :noisy_spec.shape[-1]]
        return noisy_spec * mask
