import torch
import torch.nn as nn
import torch.nn.functional as F
from models.visual_encoder import Separable3DCNN
from models.pretrained_visual import PretrainedResNetVisualEncoder
from models.qformer_utils import QFormerVisualMixin
from models.audio_encoder import ComplexUNet
from config import Config

class AVSEModel(QFormerVisualMixin, nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg or Config()
        self.fusion_type = self.cfg.fusion_type
        self.modality_dropout = self.cfg.modality_dropout
        if self.cfg.visual_encoder_type == 'pretrained_resnet':
            self.visual_encoder = PretrainedResNetVisualEncoder(
                out_channels=64,
                checkpoint_path=self.cfg.pretrained_visual_path,
                freeze=self.cfg.freeze_pretrained_visual,
            )
        else:
            self.visual_encoder = Separable3DCNN(in_channels=3, out_channels=64)
        self._init_qformer(input_dim=64, output_dim=64)
        self.audio_unet = ComplexUNet(in_ch=1, out_ch=1, feat_ch=32)

        self.fusion = nn.Sequential(
            nn.Conv2d(64 + 64, 64, kernel_size=1),  # 64 from audio, 64 from visual
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.film = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
        )
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=64,
            num_heads=4,
            batch_first=True,
        )
        self.cross_fusion = nn.Sequential(
            nn.Conv2d(64 + 64, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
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

    def _maybe_drop_visual(self, tensor):
        if self.training and self.modality_dropout > 0:
            keep = torch.rand(tensor.size(0), 1, device=tensor.device) >= self.modality_dropout
            while keep.dim() < tensor.dim():
                keep = keep.unsqueeze(-1)
            tensor = tensor * keep.to(dtype=tensor.dtype)
        return tensor

    def _fuse(self, audio_feat, video_frames):
        if self.fusion_type == 'audio_only':
            return audio_feat

        if self.fusion_type == 'cross_attention':
            vis_seq = self.visual_encoder.sequence_features(video_frames)
            vis_seq = self._maybe_drop_visual(vis_seq)
            vis_seq = self._apply_qformer(vis_seq, target_frames=audio_feat.size(-1))
            audio_tokens = audio_feat.mean(dim=2).transpose(1, 2).contiguous()
            context, _ = self.cross_attention(audio_tokens, vis_seq, vis_seq)
            context = context.transpose(1, 2).unsqueeze(2)
            context = F.interpolate(context, size=audio_feat.shape[-2:], mode='bilinear', align_corners=False)
            return self.cross_fusion(torch.cat([audio_feat, context], dim=1))

        vis_seq = self.visual_encoder.sequence_features(video_frames)
        vis_seq = self._maybe_drop_visual(vis_seq)
        vis_seq = self._apply_qformer(vis_seq, target_frames=audio_feat.size(-1))
        vis_feat = vis_seq.transpose(1, 2).unsqueeze(2)
        vis_feat = F.interpolate(vis_feat, size=audio_feat.shape[-2:], mode='bilinear', align_corners=False)

        if self.fusion_type == 'concat':
            return self.fusion(torch.cat([audio_feat, vis_feat], dim=1))

        pooled = vis_feat.mean(dim=(-1, -2))
        gamma, beta = self.film(pooled).chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return audio_feat * (1.0 + gamma) + beta

    def forward(self, noisy_spec, video_frames):
        audio_feat = self.audio_unet.enc1(noisy_spec)
        fused = self._fuse(audio_feat, video_frames)

        e2 = self.audio_unet.enc2(fused)
        e3 = self.audio_unet.enc3(e2)
        b = self.audio_unet.bottleneck(e3)
        d3 = self.audio_unet.dec3(torch.cat([b, e3], dim=1))
        d3 = F.interpolate(d3, size=e2.shape[-2:], mode='bilinear', align_corners=False)
        d2 = self.audio_unet.dec2(torch.cat([d3, e2], dim=1))
        d2 = F.interpolate(d2, size=fused.shape[-2:], mode='bilinear', align_corners=False)
        enhanced_spec = self.audio_unet.dec1(torch.cat([d2, fused], dim=1))  # Use fused instead of e1

        return enhanced_spec
