import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from models.pretrained_visual import PretrainedResNetVisualEncoder
from models.qformer_utils import QFormerVisualMixin
from models.visual_encoder import Separable3DCNN


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.net(x)


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, groups=8, use_se=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.act = nn.SiLU(inplace=True)
        self.skip = nn.Conv2d(in_channels, out_channels, 1, bias=False) if in_channels != out_channels else nn.Identity()
        self.se = SEBlock(out_channels) if use_se else nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        x = self.act(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        x = self.se(x)
        return self.act(x + residual)


class CRNEncoder(nn.Module):
    def __init__(self, base_channels=64, groups=8):
        super().__init__()
        self.down1 = ResBlock(1, base_channels, groups=groups)
        self.pool1 = nn.MaxPool2d(2, ceil_mode=True)
        self.down2 = ResBlock(base_channels, base_channels * 2, groups=groups)
        self.pool2 = nn.MaxPool2d(2, ceil_mode=True)
        self.down3 = ResBlock(base_channels * 2, base_channels * 4, groups=groups)
        self.pool3 = nn.MaxPool2d(2, ceil_mode=True)
        self.bottom_conv = ResBlock(base_channels * 4, base_channels * 8, groups=groups)
        self.lstm = nn.LSTM(
            input_size=base_channels * 8,
            hidden_size=base_channels * 4,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
        )
        self.lstm_proj = nn.Linear(base_channels * 8, base_channels * 8)

    def forward(self, x):
        x1 = self.down1(x)
        x2 = self.down2(self.pool1(x1))
        x3 = self.down3(self.pool2(x2))
        xb = self.bottom_conv(self.pool3(x3))

        batch, channels, freq, time = xb.shape
        seq = xb.mean(dim=2).permute(0, 2, 1).contiguous()
        seq, _ = self.lstm(seq)
        seq = self.lstm_proj(seq).permute(0, 2, 1).unsqueeze(2)
        xb = xb + seq.expand(batch, channels, freq, time)
        return x1, x2, x3, xb


class CRNDecoder(nn.Module):
    def __init__(self, base_channels=64, groups=8, se_in_decoder=False):
        super().__init__()
        self.up1 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 2, stride=2)
        self.dec1 = ResBlock(base_channels * 8, base_channels * 4, groups=groups, use_se=se_in_decoder)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.dec2 = ResBlock(base_channels * 4, base_channels * 2, groups=groups, use_se=se_in_decoder)
        self.up3 = nn.ConvTranspose2d(base_channels * 2, base_channels, 2, stride=2)
        self.dec3 = ResBlock(base_channels * 2, base_channels, groups=groups, use_se=se_in_decoder)
        self.out_conv = nn.Conv2d(base_channels, 1, 1)

    def forward(self, x1, x2, x3, xb):
        x = self.dec1(torch.cat([self._crop_to(self.up1(xb), x3), x3], dim=1))
        x = self.dec2(torch.cat([self._crop_to(self.up2(x), x2), x2], dim=1))
        x = self.dec3(torch.cat([self._crop_to(self.up3(x), x1), x1], dim=1))
        return 1.0 + torch.tanh(self.out_conv(x))

    @staticmethod
    def _crop_to(src, target):
        return src[:, :, :target.shape[2], :target.shape[3]]


class CRNFusion(nn.Module):
    def __init__(self, fusion_type='film', video_dim=64, audio_dim=512, use_adaptive_gate=False):
        super().__init__()
        self.fusion_type = fusion_type
        self.use_adaptive_gate = use_adaptive_gate or fusion_type in ('gated', 'adaptive_gated')
        self.additive = nn.Linear(video_dim, audio_dim)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.concat_proj = nn.Conv2d(audio_dim * 2, audio_dim, kernel_size=1)
        self.film = nn.Sequential(
            nn.Linear(video_dim, audio_dim),
            nn.SiLU(),
            nn.Linear(audio_dim, audio_dim * 2),
        )
        self.attention = nn.MultiheadAttention(audio_dim, num_heads=8, batch_first=True)
        self.video_to_audio = nn.Linear(video_dim, audio_dim)
        self.gate_net = nn.Sequential(
            nn.Linear(audio_dim * 2, audio_dim),
            nn.SiLU(),
            nn.Linear(audio_dim, 1),
            nn.Sigmoid(),
        )
        self.last_gate = None

    def _apply_gate(self, audio_bottleneck, visual_context):
        batch, channels, _, _ = audio_bottleneck.shape
        audio_pool = audio_bottleneck.mean(dim=(2, 3))
        visual_pool = visual_context.mean(dim=(2, 3))
        gate = self.gate_net(torch.cat([audio_pool, visual_pool], dim=-1)).view(batch, 1, 1, 1)
        self.last_gate = gate.detach()
        return audio_bottleneck + gate * visual_context

    def forward(self, audio_bottleneck, video_seq):
        self.last_gate = None
        if self.fusion_type == 'audio_only':
            return audio_bottleneck

        batch, channels, freq, time = audio_bottleneck.shape

        if self.fusion_type == 'cross_attention':
            audio_tokens = audio_bottleneck.mean(dim=2).transpose(1, 2).contiguous()
            video_tokens = self.video_to_audio(video_seq)
            context, _ = self.attention(audio_tokens, video_tokens, video_tokens)
            context = context.transpose(1, 2).unsqueeze(2)
            context = F.interpolate(context, size=(freq, time), mode='bilinear', align_corners=False)
            if self.use_adaptive_gate:
                return self._apply_gate(audio_bottleneck, context)
            return audio_bottleneck + context

        if self.fusion_type in ('concat', 'gated', 'true_concat', 'static_gated', 'adaptive_gated'):
            video = self.additive(video_seq).transpose(1, 2).unsqueeze(2)
            video = F.interpolate(video, size=(freq, time), mode='bilinear', align_corners=False)
            if self.fusion_type == 'true_concat':
                return self.concat_proj(torch.cat([audio_bottleneck, video], dim=1))
            if self.fusion_type == 'static_gated':
                return audio_bottleneck + torch.sigmoid(self.alpha) * video
            if self.use_adaptive_gate:
                return self._apply_gate(audio_bottleneck, video)
            return audio_bottleneck + torch.sigmoid(self.alpha) * video

        pooled = video_seq.mean(dim=1)
        gamma, beta = self.film(pooled).chunk(2, dim=1)
        gamma = gamma.view(batch, channels, 1, 1)
        beta = beta.view(batch, channels, 1, 1)
        if self.use_adaptive_gate:
            film_context = audio_bottleneck * gamma + beta
            return self._apply_gate(audio_bottleneck, film_context)
        return audio_bottleneck * (1.0 + gamma) + beta


class AVSECRNModel(QFormerVisualMixin, nn.Module):
    """CRN magnitude-mask baseline with optional audio-visual fusion."""

    def __init__(self, cfg=None, base_channels=64):
        super().__init__()
        self.cfg = cfg or Config()
        self.fusion_type = self.cfg.fusion_type
        self.modality_dropout = self.cfg.visual_dropout if self.cfg.visual_dropout is not None else self.cfg.modality_dropout
        self.use_modality_aux_losses = self.cfg.use_modality_aux_losses
        self.audio_enc = CRNEncoder(base_channels=base_channels)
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
        video_seq = None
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
        enhanced = noisy_spec * mask
        return enhanced
