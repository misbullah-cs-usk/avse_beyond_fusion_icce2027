import importlib.util
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch

from config import Config
from models.avse_baseline_model import AVSEBaselineModel
from models.avse_model import AVSEModel
from models.crn_model import AVSECRNModel
from models.critics import DistilledAudioVisualCritic
from models.fullsubnet_model import FullSubNetModel
from models.waveform_dprnn import AVWaveformDPRNN
from models.waveform_model import AVWaveformTCN
from train import AVSELoss
from utils.audio_processing import istft, stft
from losses.critic_reward import critic_reward_loss
from losses.ranking import pairwise_ranking_loss
from losses.token_cost import token_cost_penalty


def mark(name, ready, detail):
    status = 'READY' if ready else 'NOT READY'
    print(f'{name}: {status} - {detail}')


def main():
    cfg = Config()
    cfg.device = 'cpu'
    audio = torch.randn(2, 1, int(cfg.sample_rate * cfg.audio_duration))
    video = torch.randn(2, cfg.num_frames, 3, *cfg.lip_crop_size)

    try:
        spec = stft(audio, cfg.n_fft, cfg.hop_length, cfg.win_length)
        recon = istft(spec, cfg.n_fft, cfg.hop_length, cfg.win_length, audio.size(-1))
        cfg.fusion_type = 'concat'
        cfg.visual_encoder_type = 'separable'
        cfg.pretrained_visual_path = None
        model = AVSECRNModel(cfg, base_channels=8)
        out_spec = model(spec, video)
        out_audio = istft(out_spec, cfg.n_fft, cfg.hop_length, cfg.win_length, audio.size(-1))
        assert out_spec.shape == spec.shape
        assert out_audio.shape == audio.shape
        mark('Phase 1 CRN baseline/evaluation plumbing', True, 'CRN forward and iSTFT reconstruction pass')
    except Exception as exc:
        mark('Phase 1 baseline/evaluation plumbing', False, repr(exc))

    try:
        cfg.fusion_type = 'film'
        cfg.modality_dropout = 0.2
        cfg.visual_encoder_type = 'separable'
        cfg.pretrained_visual_path = None
        model = AVSECRNModel(cfg, base_channels=8)
        model.train()
        out_spec = model(spec, video)
        loss = AVSELoss(cfg)(istft(out_spec, cfg.n_fft, cfg.hop_length, cfg.win_length, audio.size(-1)), audio)
        assert torch.isfinite(loss)
        mark('Phase 2 CRN dropout/phase-aware STFT', True, 'modality dropout plus matched window STFT/iSTFT pass')
    except Exception as exc:
        mark('Phase 2 dropout/phase-aware STFT', False, repr(exc))

    try:
        cfg.fusion_type = 'film'
        model = AVSECRNModel(cfg, base_channels=8)
        out_spec = model(spec, video)
        assert out_spec.shape == spec.shape
        mark('Phase 3 CRN FiLM/gated fusion', True, 'FiLM fusion forward pass works')
    except Exception as exc:
        mark('Phase 3 FiLM/gated fusion', False, repr(exc))

    try:
        cfg.model_type = 'fullsubnet'
        cfg.fusion_type = 'film'
        cfg.visual_encoder_type = 'separable'
        cfg.pretrained_visual_path = None
        cfg.fullsubnet_num_neighbors = 2
        cfg.fullsubnet_full_hidden = 16
        cfg.fullsubnet_sub_hidden = 16
        cfg.fullsubnet_full_layers = 1
        cfg.fullsubnet_sub_layers = 1
        model = FullSubNetModel(cfg)
        out_spec = model(spec, video)
        assert out_spec.shape == spec.shape
        mark('FullSubNet STFT model type', True, 'FullSubNet-style AV mask forward pass works')
    except Exception as exc:
        mark('FullSubNet STFT model type', False, repr(exc))

    try:
        cfg.fusion_type = 'audio_only'
        cfg.visual_encoder_type = 'separable'
        cfg.pretrained_visual_path = None
        model = AVSECRNModel(cfg, base_channels=8)
        out_spec = model(spec, video)
        assert out_spec.shape == spec.shape
        waveform_model = AVWaveformTCN(cfg, channels=32, hidden_channels=64, blocks=2, repeats=1)
        enhanced = waveform_model(audio, video)
        assert enhanced.shape == audio.shape
        dprnn_model = AVWaveformDPRNN(cfg, encoder_channels=32, bottleneck_channels=16, hidden_channels=16, num_blocks=1, chunk_size=20)
        enhanced = dprnn_model(audio, video)
        assert enhanced.shape == audio.shape
        mark('Audio-only ablations', True, 'STFT CRN, waveform TCN, and waveform DPRNN audio-only forwards work')
    except Exception as exc:
        mark('Audio-only ablations', False, repr(exc))

    try:
        cfg.fusion_type = 'audio_only'
        model = AVSEBaselineModel(cfg)
        enhanced = model(audio)
        assert enhanced.shape == audio.shape
        cfg.fusion_type = 'concat'
        model = AVSEBaselineModel(cfg)
        enhanced = model(audio, video)
        assert enhanced.shape == audio.shape
        mark('Official AVSE3 baseline port', True, 'audio-only and AV baseline forwards work')
    except Exception as exc:
        mark('Official AVSE3 baseline port', False, repr(exc))

    try:
        cfg.fusion_type = 'film'
        cfg.visual_encoder_type = 'separable'
        cfg.pretrained_visual_path = None
        waveform_model = AVWaveformTCN(cfg, channels=32, hidden_channels=64, blocks=2, repeats=1)
        enhanced = waveform_model(audio, video)
        assert enhanced.shape == audio.shape
        mark('Phase 4 waveform AV-ConvTasNet path', True, 'lightweight waveform TCN forward pass works')
    except Exception as exc:
        mark('Phase 4 waveform AV-ConvTasNet path', False, repr(exc))

    try:
        cfg.fusion_type = 'film'
        cfg.visual_encoder_type = 'separable'
        cfg.pretrained_visual_path = None
        dprnn_model = AVWaveformDPRNN(cfg, encoder_channels=32, bottleneck_channels=16, hidden_channels=16, num_blocks=1, chunk_size=20)
        enhanced = dprnn_model(audio, video)
        assert enhanced.shape == audio.shape
        mark('Phase 4 waveform DPRNN path', True, 'ConvTasNet-style DPRNN forward pass works')
    except Exception as exc:
        mark('Phase 4 waveform DPRNN path', False, repr(exc))

    has_wavlm_bundle = False
    try:
        import torchaudio
        has_wavlm_bundle = hasattr(torchaudio.pipelines, 'WAVLM_BASE')
    except Exception:
        pass
    has_transformers = bool(importlib.util.find_spec('transformers'))
    default_visual_path = 'pretrained/video/frcnn_128_512.backbone.pth.tar'
    has_pretrained_visual = os.path.exists(default_visual_path)
    if has_pretrained_visual:
        cfg.visual_encoder_type = 'pretrained_resnet'
        cfg.pretrained_visual_path = default_visual_path
        cfg.fusion_type = 'film'
        model = AVSECRNModel(cfg, base_channels=8)
        out_spec = model(spec, video)
        has_pretrained_visual = out_spec.shape == spec.shape
    phase5_ready = has_wavlm_bundle and has_pretrained_visual
    detail = (
        f'code hooks present; WavLM bundle={has_wavlm_bundle}, '
        f'transformers={has_transformers}, pretrained_visual={has_pretrained_visual}'
    )
    mark('Phase 5 pretrained visual/WavLM perceptual', phase5_ready, detail)

    try:
        cfg.fusion_type = 'cross_attention'
        cfg.visual_encoder_type = 'separable'
        cfg.pretrained_visual_path = None
        cfg.use_qformer = False
        model = AVSECRNModel(cfg, base_channels=8)
        out_spec = model(spec, video)
        assert out_spec.shape == spec.shape
        mark('Phase 6 cross-attention ablation', True, 'cross-attention fusion forward pass works')
    except Exception as exc:
        mark('Phase 6 cross-attention ablation', False, repr(exc))

    try:
        cfg.fusion_type = 'film'
        cfg.use_qformer = True
        cfg.qformer_type = 'fixed'
        cfg.qformer_fixed_token_count = 4
        cfg.qformer_hidden_dim = 64
        model = AVSECRNModel(cfg, base_channels=8)
        out_spec = model(spec, video)
        assert out_spec.shape == spec.shape
        assert model.qformer_out is not None
        token_loss = token_cost_penalty(model.qformer_out.token_counts, cfg.qformer_max_tokens)
        assert torch.isfinite(token_loss)
        mark('Q-Former visual bottleneck', True, 'fixed Q-Former tokens and token-cost loss pass')
    except Exception as exc:
        mark('Q-Former visual bottleneck', False, repr(exc))

    try:
        critic = DistilledAudioVisualCritic()
        quality = critic(audio, audio * 0.8, video)
        reward = critic_reward_loss(quality)
        ranking = pairwise_ranking_loss(quality, quality.detach() - 0.2, margin=0.1)
        assert quality.shape == (audio.size(0),)
        assert torch.isfinite(reward)
        assert torch.isfinite(ranking)
        mark('Distilled critic losses', True, 'critic reward and ranking losses are differentiable')
    except Exception as exc:
        mark('Distilled critic losses', False, repr(exc))


if __name__ == '__main__':
    main()
