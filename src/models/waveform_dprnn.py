import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config
from models.pretrained_visual import PretrainedResNetVisualEncoder
from models.qformer_utils import QFormerVisualMixin
from models.visual_encoder import Separable3DCNN


class DPRNNBlock(nn.Module):
    def __init__(self, channels, hidden_channels):
        super().__init__()
        self.intra_rnn = nn.LSTM(
            input_size=channels,
            hidden_size=hidden_channels,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.intra_proj = nn.Linear(hidden_channels * 2, channels)
        self.intra_norm = nn.GroupNorm(1, channels)

        self.inter_rnn = nn.LSTM(
            input_size=channels,
            hidden_size=hidden_channels,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.inter_proj = nn.Linear(hidden_channels * 2, channels)
        self.inter_norm = nn.GroupNorm(1, channels)

    def forward(self, x):
        # x: [B, C, K, S], K=chunk size, S=num chunks
        batch, channels, chunk_size, num_chunks = x.shape

        intra = x.permute(0, 3, 2, 1).reshape(batch * num_chunks, chunk_size, channels)
        intra, _ = self.intra_rnn(intra)
        intra = self.intra_proj(intra)
        intra = intra.reshape(batch, num_chunks, chunk_size, channels).permute(0, 3, 2, 1)
        x = x + intra
        x = self.intra_norm(x.reshape(batch, channels, -1)).reshape(batch, channels, chunk_size, num_chunks)

        inter = x.permute(0, 2, 3, 1).reshape(batch * chunk_size, num_chunks, channels)
        inter, _ = self.inter_rnn(inter)
        inter = self.inter_proj(inter)
        inter = inter.reshape(batch, chunk_size, num_chunks, channels).permute(0, 3, 1, 2)
        x = x + inter
        return self.inter_norm(x.reshape(batch, channels, -1)).reshape(batch, channels, chunk_size, num_chunks)


class DPRNNSeparator(nn.Module):
    def __init__(self, channels=128, bottleneck_channels=128, hidden_channels=128, num_blocks=6, chunk_size=100):
        super().__init__()
        self.chunk_size = chunk_size
        self.hop_size = chunk_size // 2
        self.norm = nn.GroupNorm(1, channels)
        self.bottleneck = nn.Conv1d(channels, bottleneck_channels, 1)
        self.blocks = nn.ModuleList(
            DPRNNBlock(bottleneck_channels, hidden_channels)
            for _ in range(num_blocks)
        )
        self.mask = nn.Sequential(
            nn.PReLU(),
            nn.Conv1d(bottleneck_channels, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, encoded):
        length = encoded.size(-1)
        x = self.bottleneck(self.norm(encoded))
        chunks, pad = self._segment(x)
        for block in self.blocks:
            chunks = block(chunks)
        x = self._overlap_add(chunks, length, pad)
        return self.mask(x)

    def _segment(self, x):
        batch, channels, length = x.shape
        chunk_size = self.chunk_size
        hop_size = self.hop_size
        rest = (hop_size - (length - chunk_size) % hop_size) % hop_size
        if length < chunk_size:
            rest = chunk_size - length
        if rest > 0:
            x = F.pad(x, (0, rest))
        if x.size(-1) < chunk_size:
            x = F.pad(x, (0, chunk_size - x.size(-1)))
        chunks = x.unfold(dimension=2, size=chunk_size, step=hop_size)
        chunks = chunks.permute(0, 1, 3, 2).contiguous()
        return chunks, rest

    def _overlap_add(self, chunks, length, pad):
        batch, channels, chunk_size, num_chunks = chunks.shape
        hop_size = self.hop_size
        output_len = (num_chunks - 1) * hop_size + chunk_size
        output = chunks.new_zeros(batch, channels, output_len)
        norm = chunks.new_zeros(output_len)
        for idx in range(num_chunks):
            start = idx * hop_size
            output[:, :, start:start + chunk_size] += chunks[:, :, :, idx]
            norm[start:start + chunk_size] += 1
        output = output / norm.clamp_min(1.0).view(1, 1, -1)
        if pad > 0:
            output = output[:, :, :-pad]
        return output[:, :, :length]


class AVWaveformDPRNN(QFormerVisualMixin, nn.Module):
    """ConvTasNet-style waveform enhancer with a DPRNN separator."""

    def __init__(
        self,
        cfg=None,
        encoder_channels=None,
        bottleneck_channels=None,
        hidden_channels=None,
        num_blocks=None,
        kernel_size=40,
        stride=20,
        chunk_size=100,
    ):
        super().__init__()
        self.cfg = cfg or Config()
        encoder_channels = encoder_channels or self.cfg.dprnn_encoder_channels
        bottleneck_channels = bottleneck_channels or self.cfg.dprnn_bottleneck_channels
        hidden_channels = hidden_channels or self.cfg.dprnn_hidden_channels
        num_blocks = num_blocks or self.cfg.dprnn_num_blocks
        chunk_size = chunk_size or self.cfg.dprnn_chunk_size
        self.modality_dropout = self.cfg.modality_dropout
        self.encoder = nn.Conv1d(1, encoder_channels, kernel_size, stride=stride, bias=False)
        self.decoder = nn.ConvTranspose1d(encoder_channels, 1, kernel_size, stride=stride, bias=False)
        self.separator = DPRNNSeparator(
            channels=encoder_channels,
            bottleneck_channels=bottleneck_channels,
            hidden_channels=hidden_channels,
            num_blocks=num_blocks,
            chunk_size=chunk_size,
        )
        self.visual_encoder = self._build_visual_encoder()
        self._init_qformer(input_dim=64, output_dim=64)
        self.visual_proj = nn.Linear(64, encoder_channels * 2)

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

    def _maybe_drop_visual(self, visual):
        if self.training and self.modality_dropout > 0:
            keep = torch.rand(visual.size(0), 1, 1, device=visual.device) >= self.modality_dropout
            visual = visual * keep.to(dtype=visual.dtype)
        return visual

    def _condition_with_visual(self, encoded, video_frames):
        if self.cfg.fusion_type == 'audio_only':
            return encoded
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
        return encoded * (1.0 + gamma.transpose(1, 2)) + beta.transpose(1, 2)

    def forward(self, noisy_audio, video_frames=None):
        if noisy_audio.dim() == 2:
            noisy_audio = noisy_audio.unsqueeze(1)
        length = noisy_audio.size(-1)
        encoded = F.relu(self.encoder(noisy_audio))
        conditioned = self._condition_with_visual(encoded, video_frames)
        mask = self.separator(conditioned)
        enhanced = self.decoder(encoded * mask)
        return enhanced[..., :length]
