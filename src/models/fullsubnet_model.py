import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from models.pretrained_visual import PretrainedResNetVisualEncoder
from models.qformer_utils import QFormerVisualMixin
from models.visual_encoder import Separable3DCNN


class FullSubNetModel(QFormerVisualMixin, nn.Module):
    """Full-band plus sub-band STFT mask model.

    This follows the FullSubNet idea: a full-band recurrent model first
    summarizes the whole magnitude spectrum, then a sub-band recurrent model
    predicts a mask for each frequency using local spectral context.
    """

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or Config()
        self.num_freqs = self.cfg.n_fft // 2 + 1
        self.num_neighbors = self.cfg.fullsubnet_num_neighbors
        self.full_hidden = self.cfg.fullsubnet_full_hidden
        self.sub_hidden = self.cfg.fullsubnet_sub_hidden
        self.full_layers = self.cfg.fullsubnet_full_layers
        self.sub_layers = self.cfg.fullsubnet_sub_layers
        self.modality_dropout = self.cfg.modality_dropout

        self.fullband = nn.LSTM(
            input_size=self.num_freqs,
            hidden_size=self.full_hidden,
            num_layers=self.full_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.fullband_proj = nn.Linear(self.full_hidden, self.num_freqs)

        subband_input_dim = (2 * self.num_neighbors + 1) + 1
        self.subband = nn.LSTM(
            input_size=subband_input_dim,
            hidden_size=self.sub_hidden,
            num_layers=self.sub_layers,
            batch_first=True,
            bidirectional=False,
        )
        self.subband_proj = nn.Linear(self.sub_hidden, 1)

        self.video_enc = self._build_visual_encoder()
        self._init_qformer(input_dim=64, output_dim=64)
        self.visual_film = nn.Linear(64, self.num_freqs * 2)
        self.video_to_audio = nn.Linear(64, self.num_freqs)
        self.visual_concat = nn.Linear(self.num_freqs * 2, self.num_freqs)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.num_freqs,
            num_heads=1,
            batch_first=True,
        )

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

    def _norm_mag(self, mag):
        return mag / (mag.mean(dim=(1, 2), keepdim=True) + 1e-8)

    def _freq_unfold(self, mag):
        # mag: [B, F, T] -> [B, F, 2N+1, T]
        if self.num_neighbors <= 0:
            return mag.unsqueeze(2)
        padded = F.pad(mag.unsqueeze(1), (0, 0, self.num_neighbors, self.num_neighbors), mode='reflect')
        patches = padded.unfold(dimension=2, size=2 * self.num_neighbors + 1, step=1)
        return patches.squeeze(1).permute(0, 1, 3, 2).contiguous()

    def _condition_fullband(self, fullband_out, video_frames):
        if self.cfg.fusion_type == 'audio_only':
            return fullband_out
        video_seq = self.video_enc.sequence_features(video_frames)
        video_seq = self._maybe_drop_visual(video_seq)
        video_seq = self._apply_qformer(video_seq, target_frames=fullband_out.size(1))
        video_seq = F.interpolate(
            video_seq.transpose(1, 2),
            size=fullband_out.size(1),
            mode='linear',
            align_corners=False,
        ).transpose(1, 2)

        if self.cfg.fusion_type == 'cross_attention':
            visual_tokens = self.video_to_audio(video_seq)
            context, _ = self.cross_attention(fullband_out, visual_tokens, visual_tokens)
            return fullband_out + context

        if self.cfg.fusion_type == 'concat':
            visual_tokens = self.video_to_audio(video_seq)
            return self.visual_concat(torch.cat([fullband_out, visual_tokens], dim=-1))

        gamma, beta = self.visual_film(video_seq).chunk(2, dim=-1)
        return fullband_out * (1.0 + gamma) + beta

    def forward(self, noisy_spec, video_frames=None):
        real = noisy_spec[:, 0]
        imag = noisy_spec[:, 1]
        mag = torch.sqrt(real.pow(2) + imag.pow(2) + 1e-8)
        norm_mag = self._norm_mag(mag)

        full_in = norm_mag.transpose(1, 2).contiguous()
        full_out, _ = self.fullband(full_in)
        full_out = self.fullband_proj(full_out)
        full_out = self._condition_fullband(full_out, video_frames)
        full_map = full_out.transpose(1, 2).contiguous()

        subband_units = self._freq_unfold(norm_mag)
        full_scalar = full_map.unsqueeze(2)
        subband_input = torch.cat([subband_units, full_scalar], dim=2)

        batch, freqs, features, frames = subband_input.shape
        subband_input = subband_input.permute(0, 1, 3, 2).reshape(batch * freqs, frames, features)
        subband_out, _ = self.subband(subband_input)
        mask = self.subband_proj(subband_out).reshape(batch, freqs, frames)
        mask = 1.0 + torch.tanh(mask)
        return noisy_spec * mask.unsqueeze(1)
