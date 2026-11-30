import argparse
import csv
import json
import os
import random
import re
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "GPU-8071de9e-a954-9331-5885-7a5094045111")

import torch
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
from tqdm import tqdm
from utils.audio_processing import istft
from auraloss.freq import MultiResolutionSTFTLoss
from losses.critic_reward import critic_reward_loss
from losses.ranking import pairwise_ranking_loss
from losses.token_cost import token_cost_penalty
from losses.avhubert_perceptual import AVHuBERTPerceptualLoss
from models.critics import DistilledAudioVisualCritic, MultimodalDistilledCritic


def compute_uw_so_loss_dict(losses, temperature=2.0, sisdr_key='sisdr', positive_offsets=None, sisdr_offset=25.0):
    """Soft Optimal Uncertainty Weighting for a dictionary of core losses."""
    positive_offsets = positive_offsets or {}
    names = list(losses)
    positive_losses = []
    for name in names:
        value = losses[name]
        if name == sisdr_key:
            positive_losses.append(torch.clamp(value + sisdr_offset, min=1e-3))
        elif name in positive_offsets:
            positive_losses.append(torch.clamp(value + positive_offsets[name], min=1e-3))
        else:
            positive_losses.append(torch.clamp(value, min=1e-3))
    positive_losses = torch.stack(positive_losses)
    raw_losses = torch.stack([losses[name] for name in names])

    scores = 1.0 / positive_losses.detach()
    weights = F.softmax(scores / temperature, dim=0)
    total_loss = torch.sum(weights * raw_losses)
    return total_loss, dict(zip(names, weights))


def compute_uw_so_loss(sisdr_loss, stft_loss, temperature=2.0):
    """Soft Optimal Uncertainty Weighting for SI-SDR and MR-STFT losses."""
    loss, weights = compute_uw_so_loss_dict(
        {
            'sisdr': sisdr_loss,
            'stft': stft_loss,
        },
        temperature=temperature,
    )
    return loss, torch.stack([weights['sisdr'], weights['stft']])


def _zero_loss_weights(reference):
    return {
        'sisdr': reference.new_tensor(0.0),
        'stft': reference.new_tensor(0.0),
        'wavlm': reference.new_tensor(0.0),
        'avhubert': reference.new_tensor(0.0),
    }


def _fixed_loss_weights(reference, cfg):
    weights = _zero_loss_weights(reference)
    if cfg.loss_mode == 'mse':
        return weights
    weights['sisdr'] = reference.new_tensor(cfg.sisdr_loss_weight)
    weights['stft'] = reference.new_tensor(cfg.stft_loss_weight)
    if cfg.use_wavlm_loss:
        weights['wavlm'] = reference.new_tensor(cfg.wavlm_loss_weight)
    if cfg.use_avhubert_loss:
        weights['avhubert'] = reference.new_tensor(cfg.avhubert_loss_weight)
    return weights


def _combine_core_losses(core_losses, cfg, reference):
    if cfg.use_uw_so_loss:
        return compute_uw_so_loss_dict(
            core_losses,
            temperature=cfg.uw_so_temperature,
            sisdr_offset=cfg.uw_so_sisdr_offset,
        )

    weights = _fixed_loss_weights(reference, cfg)
    loss = sum(weights[name] * value for name, value in core_losses.items())
    return loss, weights


def _zero_modality_weights(reference):
    return {
        'av': reference.new_tensor(0.0),
        'audio': reference.new_tensor(0.0),
        'visual': reference.new_tensor(0.0),
    }


class AVSELoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.mrstft = MultiResolutionSTFTLoss(
            fft_sizes=[256, 512, 1024, 2048 ],
            hop_sizes=[64, 128, 256, 512],
            win_lengths=[256, 512, 1024, 2048]
        )
        self.wavlm = WavLMPerceptualLoss(
            checkpoint_path=cfg.wavlm_checkpoint_path,
            model_size=cfg.wavlm_model_size,
            num_layers=cfg.wavlm_num_layers,
        ) if cfg.use_wavlm_loss else None
        self.avhubert = AVHuBERTPerceptualLoss(
            checkpoint_path=cfg.avhubert_checkpoint_path,
            repo_dir=cfg.avhubert_repo_dir,
            mode=cfg.avhubert_loss_mode,
            distance=cfg.avhubert_distance,
            device=cfg.device,
        ) if cfg.use_avhubert_loss else None
        self.critic = self._build_critic() if cfg.use_critic_reward_loss or cfg.use_ranking_loss else None

    def _build_critic(self):
        if not self.cfg.critic_checkpoint_path:
            raise ValueError('critic_checkpoint_path is required when critic reward or ranking loss is enabled.')
        checkpoint = torch.load(self.cfg.critic_checkpoint_path, map_location='cpu')
        checkpoint_type = checkpoint.get('critic_type', 'legacy')
        critic_type = checkpoint_type if self.cfg.critic_type == 'auto' else self.cfg.critic_type
        if critic_type != checkpoint_type:
            raise ValueError(
                f'Critic checkpoint type {checkpoint_type!r} does not match configured type {critic_type!r}.'
            )
        if critic_type == 'multimodal':
            critic = MultimodalDistilledCritic()
        elif critic_type == 'legacy':
            critic = DistilledAudioVisualCritic()
        else:
            raise ValueError(f'Unknown critic_type: {critic_type}')
        state = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
        critic.load_state_dict(state, strict=True)
        critic.eval()
        for param in critic.parameters():
            param.requires_grad = False
        return critic

    def forward(self, enhanced_audio, clean_audio):
        components = self.components(enhanced_audio, clean_audio)
        return components['loss']

    def components(self, enhanced_audio, clean_audio, noisy_audio=None, video=None, qformer_output=None, aux_outputs=None):
        sisdr_loss = self.si_sdr(enhanced_audio, clean_audio)
        si_sdr_metric = -sisdr_loss.detach()
        stft_loss = self.mrstft(enhanced_audio, clean_audio)
        mse_loss = F.mse_loss(enhanced_audio, clean_audio)
        wavlm_loss = enhanced_audio.new_tensor(0.0)
        if self.wavlm is not None:
            wavlm_loss = self.wavlm(enhanced_audio, clean_audio)
        avhubert_loss = enhanced_audio.new_tensor(0.0)
        if self.avhubert is not None:
            avhubert_loss = self.avhubert(enhanced_audio, clean_audio, video)

        core_losses = {
            'sisdr': sisdr_loss,
            'stft': stft_loss,
        }
        if self.wavlm is not None:
            core_losses['wavlm'] = wavlm_loss
        if self.avhubert is not None:
            core_losses['avhubert'] = avhubert_loss
        if self.cfg.loss_mode == 'mse':
            loss = mse_loss
            core_weights = _zero_loss_weights(enhanced_audio)
        else:
            loss, core_weights = _combine_core_losses(core_losses, self.cfg, enhanced_audio)
        complete_core_weights = _zero_loss_weights(enhanced_audio)
        complete_core_weights.update(core_weights)

        audio_aux_loss = enhanced_audio.new_tensor(0.0)
        visual_aux_loss = enhanced_audio.new_tensor(0.0)
        modality_weights = _zero_modality_weights(enhanced_audio)
        modality_weights['av'] = enhanced_audio.new_tensor(1.0)
        if self.cfg.use_modality_aux_losses and aux_outputs:
            modality_losses = {'av': loss}
            if 'audio' in aux_outputs:
                audio_aux_loss = self._quality_loss(aux_outputs['audio'], clean_audio)
                modality_losses['audio'] = audio_aux_loss
            if 'visual' in aux_outputs:
                visual_aux_loss = self._quality_loss(aux_outputs['visual'], clean_audio)
                modality_losses['visual'] = visual_aux_loss
            if self.cfg.use_modality_uw_so:
                loss, modality_weights = compute_uw_so_loss_dict(
                    modality_losses,
                    temperature=self.cfg.modality_uw_so_temperature,
                    sisdr_key=None,
                    positive_offsets={name: 25.0 for name in modality_losses},
                )
                complete_modality_weights = _zero_modality_weights(enhanced_audio)
                complete_modality_weights.update(modality_weights)
                modality_weights = complete_modality_weights
            else:
                loss = (
                    loss
                    + self.cfg.audio_aux_loss_weight * audio_aux_loss
                    + self.cfg.visual_aux_loss_weight * visual_aux_loss
                )
                modality_weights['audio'] = enhanced_audio.new_tensor(self.cfg.audio_aux_loss_weight)
                modality_weights['visual'] = enhanced_audio.new_tensor(self.cfg.visual_aux_loss_weight)

        critic_reward = enhanced_audio.new_tensor(0.0)
        ranking_loss = enhanced_audio.new_tensor(0.0)
        if self.critic is not None:
            if noisy_audio is None:
                raise ValueError('noisy_audio is required for critic reward/ranking loss.')
            self.critic = self.critic.to(enhanced_audio.device)
            predicted_quality = self.critic(enhanced_audio, noisy_audio, video)
            if self.cfg.use_critic_reward_loss:
                critic_reward = critic_reward_loss(predicted_quality)
                loss = loss + self.cfg.critic_reward_weight * critic_reward
            if self.cfg.use_ranking_loss:
                rejected_quality = self.critic(noisy_audio, noisy_audio, video).detach()
                ranking_loss = pairwise_ranking_loss(
                    predicted_quality,
                    rejected_quality,
                    margin=self.cfg.ranking_margin,
                )
                loss = loss + self.cfg.ranking_weight * ranking_loss
        token_cost = enhanced_audio.new_tensor(0.0)
        visual_token_count = enhanced_audio.new_tensor(0.0)
        if qformer_output is not None:
            visual_token_count = qformer_output.token_counts.float().mean()
        if self.cfg.use_token_cost_loss and qformer_output is not None:
            token_cost = token_cost_penalty(qformer_output.token_counts, self.cfg.qformer_max_tokens)
            loss = loss + self.cfg.token_cost_weight * token_cost
        return {
            'loss': loss,
            'si_sdr': si_sdr_metric,
            'sisdr_loss': sisdr_loss,
            'stft_loss': stft_loss,
            'mse_loss': mse_loss,
            'uw_so_sisdr_weight': complete_core_weights['sisdr'],
            'uw_so_stft_weight': complete_core_weights['stft'],
            'uw_so_wavlm_weight': complete_core_weights['wavlm'],
            'uw_so_avhubert_weight': complete_core_weights['avhubert'],
            'wavlm_loss': wavlm_loss,
            'avhubert_loss': avhubert_loss,
            'audio_aux_loss': audio_aux_loss,
            'visual_aux_loss': visual_aux_loss,
            'modality_av_weight': modality_weights['av'],
            'modality_audio_weight': modality_weights['audio'],
            'modality_visual_weight': modality_weights['visual'],
            'critic_reward_loss': critic_reward,
            'token_cost_loss': token_cost,
            'visual_token_count': visual_token_count,
            'ranking_loss': ranking_loss,
        }

    def _quality_loss(self, enhanced_audio, clean_audio):
        if self.cfg.loss_mode == 'mse':
            return F.mse_loss(enhanced_audio, clean_audio)
        sisdr_loss = self.si_sdr(enhanced_audio, clean_audio)
        stft_loss = self.mrstft(enhanced_audio, clean_audio)
        return self.cfg.sisdr_loss_weight * sisdr_loss + stft_loss

    def si_sdr(self, est, ref):
        #"""Compute SI-SDR in dB."""
        #ref = ref / (torch.norm(ref, dim=-1, keepdim=True) + 1e-8)
        #est = est / (torch.norm(est, dim=-1, keepdim=True) + 1e-8)
        #s_target = (est * ref).sum(dim=-1, keepdim=True) * ref
        #e_noise = est - s_target
        #si_sdr = 10 * torch.log10((s_target**2).sum(dim=-1) / ((e_noise**2).sum(dim=-1) + 1e-8))
        #return si_sdr.mean()

        """Numerically stable negative SI-SDR loss."""
        eps = 1e-8
        # Zero-mean normalization (crucial for SI-SDR definition)
        est = est - torch.mean(est, dim=-1, keepdim=True)
        ref = ref - torch.mean(ref, dim=-1, keepdim=True)

        # Unit norm
        ref_energy = torch.sum(ref ** 2, dim=-1, keepdim=True) + eps

        # Projection
        s_target = (torch.sum(est * ref, dim=-1, keepdim=True) * ref) / ref_energy
        e_noise = est - s_target

        target_energy = torch.sum(s_target ** 2, dim=-1) + eps
        noise_energy = torch.sum(e_noise ** 2, dim=-1) + eps

        si_sdr = 10 * torch.log10(target_energy / noise_energy)

        # Clamp to [-30 dB, 30 dB] to avoid gradient spikes from outliers
        si_sdr = torch.clamp(si_sdr, min=-30.0, max=30.0)

        return -si_sdr.mean()

class WavLMPerceptualLoss(nn.Module):
    def __init__(self, checkpoint_path=None, model_size='large', num_layers=3):
        super().__init__()
        import torchaudio

        bundle_name = 'WAVLM_LARGE' if model_size == 'large' else 'WAVLM_BASE'
        if not hasattr(torchaudio.pipelines, bundle_name):
            raise RuntimeError('torchaudio WavLM bundle is not available in this environment.')
        bundle = getattr(torchaudio.pipelines, bundle_name)
        if checkpoint_path:
            self.model = self._load_local_torchaudio_wavlm(bundle, checkpoint_path)
        else:
            self.model = bundle.get_model()
        self.model.eval()
        self.num_layers = num_layers
        for param in self.model.parameters():
            param.requires_grad = False

    def _load_local_torchaudio_wavlm(self, bundle, checkpoint_path):
        import torchaudio
        from torchaudio.pipelines._wav2vec2 import utils

        checkpoint_path = self._resolve_checkpoint_path(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        state = checkpoint.get('model', checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint)))
        model = utils._get_model(bundle._model_type, bundle._params)
        converted = self._convert_wavlm_state_dict(state)
        missing, unexpected = model.load_state_dict(converted, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                'WavLM checkpoint conversion is incomplete: '
                f'{len(missing)} missing keys and {len(unexpected)} unexpected keys. '
                f'Missing: {missing[:8]}; unexpected: {unexpected[:8]}'
            )
        if bundle._normalize_waveform:
            model = utils._extend_model(model, normalize_waveform=True)
        model.eval()
        print(
            f'Loaded local WavLM checkpoint {checkpoint_path}: '
            f'{len(converted)} tensors converted, {len(missing)} missing, {len(unexpected)} unexpected.'
        )
        return model

    def _resolve_checkpoint_path(self, checkpoint_path):
        path = Path(checkpoint_path)
        if path.exists():
            return str(path)
        root_relative = Path(__file__).resolve().parents[1] / path
        if root_relative.exists():
            return str(root_relative)
        parent_relative = Path(__file__).resolve().parents[2] / path
        if parent_relative.exists():
            return str(parent_relative)
        return str(path)

    def _convert_wavlm_state_dict(self, state):
        converted = {}
        qkv = {}
        for key, value in state.items():
            mapped = self._map_wavlm_key(key)
            if mapped is None:
                continue
            if isinstance(mapped, tuple):
                layer, kind, suffix = mapped
                qkv.setdefault((layer, suffix), {})[kind] = value
            else:
                converted[mapped] = value
        for (layer, suffix), parts in qkv.items():
            if all(name in parts for name in ('q', 'k', 'v')):
                converted[f'encoder.transformer.layers.{layer}.attention.attention.in_proj_{suffix}'] = torch.cat(
                    [parts['q'], parts['k'], parts['v']],
                    dim=0,
                )
        return converted

    def _map_wavlm_key(self, key):
        if key == 'mask_emb':
            return None
        match = re.match(r'feature_extractor\.conv_layers\.(\d+)\.0\.(weight|bias)', key)
        if match:
            return f'feature_extractor.conv_layers.{match.group(1)}.conv.{match.group(2)}'
        match = re.match(r'feature_extractor\.conv_layers\.(\d+)\.2\.1\.(weight|bias)', key)
        if match:
            return f'feature_extractor.conv_layers.{match.group(1)}.layer_norm.{match.group(2)}'
        match = re.match(r'post_extract_proj\.(weight|bias)', key)
        if match:
            return f'encoder.feature_projection.projection.{match.group(1)}'
        match = re.match(r'layer_norm\.(weight|bias)', key)
        if match:
            return f'encoder.feature_projection.layer_norm.{match.group(1)}'
        match = re.match(r'encoder\.pos_conv\.0\.bias', key)
        if match:
            return 'encoder.transformer.pos_conv_embed.conv.bias'
        if key == 'encoder.pos_conv.0.weight_g':
            return 'encoder.transformer.pos_conv_embed.conv.parametrizations.weight.original0'
        if key == 'encoder.pos_conv.0.weight_v':
            return 'encoder.transformer.pos_conv_embed.conv.parametrizations.weight.original1'
        match = re.match(r'encoder\.layer_norm\.(weight|bias)', key)
        if match:
            return f'encoder.transformer.layer_norm.{match.group(1)}'
        match = re.match(r'encoder\.layers\.(\d+)\.self_attn\.([qkv])_proj\.(weight|bias)', key)
        if match:
            return (match.group(1), match.group(2), match.group(3))
        match = re.match(r'encoder\.layers\.(\d+)\.self_attn\.out_proj\.(weight|bias)', key)
        if match:
            return f'encoder.transformer.layers.{match.group(1)}.attention.attention.out_proj.{match.group(2)}'
        match = re.match(r'encoder\.layers\.(\d+)\.self_attn\.relative_attention_bias\.weight', key)
        if match:
            return f'encoder.transformer.layers.{match.group(1)}.attention.rel_attn_embed.weight'
        match = re.match(r'encoder\.layers\.(\d+)\.self_attn\.grep_a', key)
        if match:
            return f'encoder.transformer.layers.{match.group(1)}.attention.gru_rel_pos_const'
        match = re.match(r'encoder\.layers\.(\d+)\.self_attn\.grep_linear\.(weight|bias)', key)
        if match:
            return (
                f'encoder.transformer.layers.{match.group(1)}.attention.'
                f'gru_rel_pos_linear.{match.group(2)}'
            )
        match = re.match(r'encoder\.layers\.(\d+)\.self_attn_layer_norm\.(weight|bias)', key)
        if match:
            return f'encoder.transformer.layers.{match.group(1)}.layer_norm.{match.group(2)}'
        match = re.match(r'encoder\.layers\.(\d+)\.fc1\.(weight|bias)', key)
        if match:
            return f'encoder.transformer.layers.{match.group(1)}.feed_forward.intermediate_dense.{match.group(2)}'
        match = re.match(r'encoder\.layers\.(\d+)\.fc2\.(weight|bias)', key)
        if match:
            return f'encoder.transformer.layers.{match.group(1)}.feed_forward.output_dense.{match.group(2)}'
        match = re.match(r'encoder\.layers\.(\d+)\.final_layer_norm\.(weight|bias)', key)
        if match:
            return f'encoder.transformer.layers.{match.group(1)}.final_layer_norm.{match.group(2)}'
        return None

    def forward(self, enhanced_audio, clean_audio):
        enhanced = enhanced_audio.squeeze(1)
        clean = clean_audio.squeeze(1)
        enhanced_features, _ = self.model.extract_features(enhanced)
        clean_features, _ = self.model.extract_features(clean)
        num_layers = min(self.num_layers, len(enhanced_features), len(clean_features))
        return sum(
            torch.nn.functional.l1_loss(est, ref)
            for est, ref in zip(enhanced_features[-num_layers:], clean_features[-num_layers:])
        ) / num_layers

def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-type', choices=['stft_crn', 'stft_mamba', 'avse_baseline', 'fullsubnet', 'stft_unet', 'waveform_tcn', 'waveform_dprnn'])
    parser.add_argument('--fusion-type', choices=[
        'audio_only', 'concat', 'film', 'cross_attention', 'gated',
        'true_concat', 'static_gated', 'adaptive_gated',
    ])
    parser.add_argument('--visual-encoder-type', choices=['separable', 'pretrained_resnet'])
    parser.add_argument('--train-csv', default='metadata/avse3/train_list_mono_avse3.csv')
    parser.add_argument('--dev-csv')
    parser.add_argument('--train-fraction', type=float)
    parser.add_argument('--dev-fraction', type=float)
    parser.add_argument('--subset-seed', type=int)
    parser.add_argument('--global-seed', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--no-lr-scheduler', action='store_true')
    parser.add_argument('--lr-scheduler-type', choices=['none', 'reduce_on_plateau'])
    parser.add_argument('--lr-scheduler-monitor', choices=['dev_loss', 'train_loss'])
    parser.add_argument('--lr-scheduler-factor', type=float)
    parser.add_argument('--lr-scheduler-patience', type=int)
    parser.add_argument('--lr-scheduler-threshold', type=float)
    parser.add_argument('--lr-scheduler-threshold-mode', choices=['rel', 'abs'])
    parser.add_argument('--lr-scheduler-cooldown', type=int)
    parser.add_argument('--min-learning-rate', type=float)
    parser.add_argument('--device')
    parser.add_argument('--fullsubnet-num-neighbors', type=int)
    parser.add_argument('--fullsubnet-full-hidden', type=int)
    parser.add_argument('--fullsubnet-sub-hidden', type=int)
    parser.add_argument('--fullsubnet-full-layers', type=int)
    parser.add_argument('--fullsubnet-sub-layers', type=int)
    parser.add_argument('--dprnn-encoder-channels', type=int)
    parser.add_argument('--dprnn-bottleneck-channels', type=int)
    parser.add_argument('--dprnn-hidden-channels', type=int)
    parser.add_argument('--dprnn-num-blocks', type=int)
    parser.add_argument('--dprnn-chunk-size', type=int)
    parser.add_argument('--mamba-layers', type=int)
    parser.add_argument('--mamba-state-dim', type=int)
    parser.add_argument('--mamba-conv-kernel', type=int)
    parser.add_argument('--mamba-expand', type=int)
    parser.add_argument('--mamba-dropout', type=float)
    parser.add_argument('--max-batches', type=int)
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--lip-cache-dir')
    parser.add_argument('--dev-lip-cache-dir')
    parser.add_argument('--runs-dir')
    parser.add_argument('--run-name')
    parser.add_argument('--checkpoint-dir')
    parser.add_argument('--patience', type=int)
    parser.add_argument('--min-delta', type=float)
    parser.add_argument('--no-early-stopping', action='store_true')
    parser.add_argument('--max-dev-batches', type=int)
    parser.add_argument('--use-wavlm-loss', action='store_true')
    parser.add_argument('--wavlm-loss-weight', type=float)
    parser.add_argument('--wavlm-model-size', choices=['base', 'large'])
    parser.add_argument('--wavlm-checkpoint-path')
    parser.add_argument('--wavlm-num-layers', type=int)
    parser.add_argument('--use-avhubert-loss', action='store_true')
    parser.add_argument('--avhubert-loss-weight', type=float)
    parser.add_argument('--avhubert-checkpoint-path')
    parser.add_argument('--avhubert-repo-dir')
    parser.add_argument('--avhubert-loss-mode', choices=['audio', 'video_gated'])
    parser.add_argument('--avhubert-distance', choices=['l1', 'l2', 'cosine'])
    parser.add_argument('--pretrained-visual-path')
    parser.add_argument('--freeze-pretrained-visual', action='store_true')
    parser.add_argument('--use-qformer', action='store_true')
    parser.add_argument('--qformer-type', choices=['none', 'fixed', 'dynamic'])
    parser.add_argument('--qformer-hidden-dim', type=int)
    parser.add_argument('--qformer-fixed-token-count', type=int)
    parser.add_argument('--qformer-max-tokens', type=int)
    parser.add_argument('--qformer-budgets')
    parser.add_argument('--qformer-controller-type', choices=['trainable', 'dummy'])
    parser.add_argument('--qformer-differentiable', action='store_true')
    parser.add_argument('--qformer-gumbel-temperature', type=float)
    parser.add_argument('--use-critic-reward-loss', action='store_true')
    parser.add_argument('--critic-reward-weight', type=float)
    parser.add_argument('--critic-checkpoint-path')
    parser.add_argument('--critic-type', choices=['auto', 'legacy', 'multimodal'])
    parser.add_argument('--use-token-cost-loss', action='store_true')
    parser.add_argument('--token-cost-weight', type=float)
    parser.add_argument('--use-ranking-loss', action='store_true')
    parser.add_argument('--ranking-weight', type=float)
    parser.add_argument('--ranking-margin', type=float)
    parser.add_argument('--loss-mode', choices=['sisdr_mrstft', 'mse'])
    parser.add_argument('--sisdr-loss-weight', type=float)
    parser.add_argument('--stft-loss-weight', type=float)
    parser.add_argument('--use-uw-so-loss', action='store_true')
    parser.add_argument('--uw-so-temperature', type=float)
    parser.add_argument('--uw-so-sisdr-offset', type=float)
    parser.add_argument('--visual-dropout', type=float)
    parser.add_argument('--use-adaptive-modality-gate', action='store_true')
    parser.add_argument('--use-modality-aux-losses', action='store_true')
    parser.add_argument('--use-modality-uw-so', action='store_true')
    parser.add_argument('--modality-uw-so-temperature', type=float)
    parser.add_argument('--audio-aux-loss-weight', type=float)
    parser.add_argument('--visual-aux-loss-weight', type=float)
    return parser.parse_args()

def _apply_args(cfg, args):
    for key in (
        'model_type',
        'fusion_type',
        'visual_encoder_type',
        'train_fraction',
        'dev_fraction',
        'subset_seed',
        'global_seed',
        'epochs',
        'batch_size',
        'num_workers',
        'learning_rate',
        'lr_scheduler_type',
        'lr_scheduler_monitor',
        'lr_scheduler_factor',
        'lr_scheduler_patience',
        'lr_scheduler_threshold',
        'lr_scheduler_threshold_mode',
        'lr_scheduler_cooldown',
        'min_learning_rate',
        'wavlm_loss_weight',
        'wavlm_model_size',
        'wavlm_checkpoint_path',
        'wavlm_num_layers',
        'avhubert_loss_weight',
        'avhubert_checkpoint_path',
        'avhubert_repo_dir',
        'avhubert_loss_mode',
        'avhubert_distance',
        'device',
        'fullsubnet_num_neighbors',
        'fullsubnet_full_hidden',
        'fullsubnet_sub_hidden',
        'fullsubnet_full_layers',
        'fullsubnet_sub_layers',
        'dprnn_encoder_channels',
        'dprnn_bottleneck_channels',
        'dprnn_hidden_channels',
        'dprnn_num_blocks',
        'dprnn_chunk_size',
        'mamba_layers',
        'mamba_state_dim',
        'mamba_conv_kernel',
        'mamba_expand',
        'mamba_dropout',
        'runs_dir',
        'checkpoint_dir',
        'patience',
        'min_delta',
        'qformer_type',
        'qformer_hidden_dim',
        'qformer_fixed_token_count',
        'qformer_max_tokens',
        'qformer_controller_type',
        'qformer_gumbel_temperature',
        'critic_type',
        'critic_reward_weight',
        'critic_checkpoint_path',
        'token_cost_weight',
        'ranking_weight',
        'ranking_margin',
        'loss_mode',
        'sisdr_loss_weight',
        'stft_loss_weight',
        'uw_so_temperature',
        'uw_so_sisdr_offset',
        'visual_dropout',
        'modality_uw_so_temperature',
        'audio_aux_loss_weight',
        'visual_aux_loss_weight',
    ):
        value = getattr(args, key, None)
        if value is not None:
            setattr(cfg, key, value)
    if args.dev_csv:
        cfg.dev_csv_path = args.dev_csv
    if args.use_wavlm_loss:
        cfg.use_wavlm_loss = True
    if args.use_avhubert_loss:
        cfg.use_avhubert_loss = True
    if args.no_lr_scheduler:
        cfg.use_lr_scheduler = False
        cfg.lr_scheduler_type = 'none'
    if args.use_qformer:
        cfg.use_qformer = True
        if cfg.qformer_type == 'none':
            cfg.qformer_type = 'fixed'
    if args.qformer_differentiable:
        cfg.qformer_differentiable = True
    if args.qformer_budgets:
        cfg.qformer_budgets = [int(value) for value in args.qformer_budgets.split(',') if value.strip()]
    if args.use_critic_reward_loss:
        cfg.use_critic_reward_loss = True
    if args.use_token_cost_loss:
        cfg.use_token_cost_loss = True
    if args.use_ranking_loss:
        cfg.use_ranking_loss = True
    if args.use_uw_so_loss:
        cfg.use_uw_so_loss = True
    if args.use_adaptive_modality_gate:
        cfg.use_adaptive_modality_gate = True
    if args.use_modality_aux_losses:
        cfg.use_modality_aux_losses = True
    if args.use_modality_uw_so:
        cfg.use_modality_aux_losses = True
        cfg.use_modality_uw_so = True
    if args.pretrained_visual_path:
        cfg.pretrained_visual_path = args.pretrained_visual_path
    if args.freeze_pretrained_visual:
        cfg.freeze_pretrained_visual = True
    if args.lip_cache_dir:
        cfg.lip_cache_dir = args.lip_cache_dir
    if args.dev_lip_cache_dir:
        cfg.dev_lip_cache_dir = args.dev_lip_cache_dir
    if cfg.device == 'cuda' and not torch.cuda.is_available():
        cfg.device = 'cpu'
    _validate_fraction(cfg.train_fraction, 'train_fraction')
    _validate_fraction(cfg.dev_fraction, 'dev_fraction')
    return cfg

def _build_lr_scheduler(optimizer, cfg):
    if not cfg.use_lr_scheduler or cfg.lr_scheduler_type == 'none':
        return None
    if cfg.lr_scheduler_type != 'reduce_on_plateau':
        raise ValueError(f'Unknown lr_scheduler_type: {cfg.lr_scheduler_type}')
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=cfg.lr_scheduler_factor,
        patience=cfg.lr_scheduler_patience,
        threshold=cfg.lr_scheduler_threshold,
        threshold_mode=cfg.lr_scheduler_threshold_mode,
        cooldown=cfg.lr_scheduler_cooldown,
        min_lr=cfg.min_learning_rate,
    )

def _current_lr(optimizer):
    return optimizer.param_groups[0]['lr']

def _validate_fraction(value, name):
    if value <= 0 or value > 1:
        raise ValueError(f'{name} must be in the range (0, 1], got {value}')

def _seed_everything(seed):
    if seed < 0 or seed >= 2**32:
        raise ValueError(f'global_seed must be in [0, 2**32), got {seed}')
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def _seed_worker(worker_id):
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)

def _fraction_subset(dataset, fraction, seed, name, run_dir):
    if fraction >= 1.0:
        return dataset
    from torch.utils.data import Subset

    subset_size = max(1, int(round(len(dataset) * fraction)))
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:subset_size].sort().values.tolist()
    index_path = os.path.join(run_dir, f'{name}_subset_indices.txt')
    with open(index_path, 'w') as file:
        file.write('\n'.join(str(index) for index in indices))
        file.write('\n')
    tqdm.write(
        f'Using {name} subset: {subset_size}/{len(dataset)} samples '
        f'({fraction:.2%}), indices saved to {index_path}'
    )
    return Subset(dataset, indices)

def _config_dict(cfg):
    keys = [
        key
        for key, value in cfg.__class__.__dict__.items()
        if not key.startswith('_') and not callable(value)
    ]
    payload = {key: getattr(cfg, key) for key in keys}
    payload.update(cfg.__dict__)
    return payload

def _safe_name(value):
    value = str(value).replace(os.sep, '-')
    return ''.join(char if char.isalnum() or char in ('-', '_', '.') else '-' for char in value)

def _build_run_dir(cfg, args):
    if cfg.checkpoint_dir:
        run_dir = cfg.checkpoint_dir
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        parts = [
            timestamp,
            cfg.model_type,
            cfg.fusion_type,
            cfg.visual_encoder_type,
        ]
        if cfg.lip_cache_dir and cfg.fusion_type != 'audio_only':
            parts.append('lipcache')
        if cfg.pretrained_visual_path:
            parts.append('pretrained')
        if cfg.use_qformer:
            parts.extend(['qformer', cfg.qformer_type])
        if cfg.use_critic_reward_loss:
            parts.append('critic')
        if cfg.use_token_cost_loss:
            parts.append('tokencost')
        if cfg.use_ranking_loss:
            parts.append('ranking')
        if cfg.use_wavlm_loss:
            parts.append('wavlm')
        if cfg.use_avhubert_loss:
            parts.extend(['avhubert', cfg.avhubert_loss_mode])
        if cfg.use_uw_so_loss:
            parts.append('uwso')
        if cfg.loss_mode != 'sisdr_mrstft':
            parts.append(cfg.loss_mode)
        if cfg.use_adaptive_modality_gate:
            parts.append('modgate')
        if cfg.use_modality_aux_losses:
            parts.append('modaux')
        if cfg.use_modality_uw_so:
            parts.append('moduwso')
        name = args.run_name or '_'.join(_safe_name(part) for part in parts)
        run_dir = os.path.join(cfg.runs_dir, name)

    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'checkpoints'), exist_ok=True)
    cfg.checkpoint_dir = os.path.join(run_dir, 'checkpoints')
    cfg.best_checkpoint = os.path.join(cfg.checkpoint_dir, 'best.pt')
    return run_dir

def _write_config(run_dir, cfg, args):
    payload = _config_dict(cfg)
    payload['command_args'] = vars(args)
    payload['run_dir'] = run_dir
    with open(os.path.join(run_dir, 'config.json'), 'w') as file:
        json.dump(payload, file, indent=2, sort_keys=True)

def _open_train_log(run_dir):
    log_path = os.path.join(run_dir, 'train_log.csv')
    file_exists = os.path.exists(log_path)
    log_file = open(log_path, 'a', newline='')
    writer = csv.DictWriter(
        log_file,
        fieldnames=[
            'epoch',
            'batch',
            'loss',
            'avg_loss',
            'si_sdr',
            'sisdr_loss',
            'stft_loss',
            'mse_loss',
            'uw_so_sisdr_weight',
            'uw_so_stft_weight',
            'uw_so_wavlm_weight',
            'uw_so_avhubert_weight',
            'wavlm_loss',
            'avhubert_loss',
            'audio_aux_loss',
            'visual_aux_loss',
            'modality_av_weight',
            'modality_audio_weight',
            'modality_visual_weight',
            'critic_reward_loss',
            'token_cost_loss',
            'visual_token_count',
            'ranking_loss',
            'learning_rate',
        ],
    )
    if not file_exists:
        writer.writeheader()
    return log_file, writer

def _open_epoch_log(run_dir):
    log_path = os.path.join(run_dir, 'epoch_log.csv')
    file_exists = os.path.exists(log_path)
    log_file = open(log_path, 'a', newline='')
    writer = csv.DictWriter(
        log_file,
        fieldnames=[
            'epoch',
            'train_loss',
            'dev_loss',
            'dev_si_sdr',
            'dev_stft_loss',
            'dev_mse_loss',
            'train_visual_tokens',
            'dev_visual_tokens',
            'best_score',
            'epochs_without_improvement',
            'learning_rate',
        ],
    )
    if not file_exists:
        writer.writeheader()
    return log_file, writer

def _forward_batch(model, batch, cfg, load_video):
    clean_audio = batch['clean_audio'].to(cfg.device)
    video = batch['video'].to(cfg.device) if load_video else None
    noisy_audio = batch['noisy_audio'].to(cfg.device)
    aux_outputs = {}

    if cfg.model_type in ('avse_baseline', 'waveform_tcn', 'waveform_dprnn'):
        enhanced_audio = model(noisy_audio, video)
        aux_outputs = getattr(model, 'aux_outputs', {}) or {}
    else:
        noisy_spec = batch['noisy_spec'].to(cfg.device)
        enhanced_spec = model(noisy_spec, video)
        enhanced_audio = istft(
            enhanced_spec,
            n_fft=cfg.n_fft,
            hop=cfg.hop_length,
            win_length=cfg.win_length,
            length=clean_audio.size(-1),
        )
        aux_specs = getattr(model, 'aux_outputs', {}) or {}
        for name, aux_spec in aux_specs.items():
            aux_outputs[name] = istft(
                aux_spec,
                n_fft=cfg.n_fft,
                hop=cfg.hop_length,
                win_length=cfg.win_length,
                length=clean_audio.size(-1),
            )
    return enhanced_audio, clean_audio, noisy_audio, video, getattr(model, 'qformer_out', None), aux_outputs

def _validate(model, loader, criterion, cfg, load_video, max_batches=None):
    model.eval()
    totals = {
        'loss': 0.0,
        'si_sdr': 0.0,
        'stft_loss': 0.0,
        'mse_loss': 0.0,
        'avhubert_loss': 0.0,
        'audio_aux_loss': 0.0,
        'visual_aux_loss': 0.0,
        'critic_reward_loss': 0.0,
        'token_cost_loss': 0.0,
        'visual_token_count': 0.0,
        'ranking_loss': 0.0,
    }
    batches = 0
    total_batches = min(len(loader), max_batches) if max_batches else len(loader)
    progress = tqdm(total=total_batches, desc='Validation', unit='batch')
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader, start=1):
            enhanced_audio, clean_audio, noisy_audio, video, qformer_output, aux_outputs = _forward_batch(model, batch, cfg, load_video)
            components = criterion.components(enhanced_audio, clean_audio, noisy_audio, video, qformer_output, aux_outputs)
            for key in totals:
                totals[key] += components[key].item()
            batches += 1
            progress.set_postfix(
                loss=f"{totals['loss'] / batches:.4f}",
                sisdr=f"{totals['si_sdr'] / batches:.2f}",
            )
            progress.update(1)
            if max_batches and batch_idx >= max_batches:
                break
    progress.close()
    if batches == 0:
        return None
    return {key: value / batches for key, value in totals.items()}

def train():
    from utils.dataset import AVSEC3Dataset
    from torch.utils.data import DataLoader
    from config import Config
    from utils.model_factory import build_model

    args = _parse_args()
    cfg = _apply_args(Config(), args)
    _seed_everything(cfg.global_seed)
    run_dir = _build_run_dir(cfg, args)
    _write_config(run_dir, cfg, args)
    tqdm.write(f'Run directory: {run_dir}')
    load_video = (
        cfg.fusion_type != 'audio_only'
        or (cfg.use_avhubert_loss and cfg.avhubert_loss_mode == 'video_gated')
        or cfg.use_critic_reward_loss
        or cfg.use_ranking_loss
    )
    dataset = AVSEC3Dataset(
        args.train_csv,
        random_crop=True,
        lip_cache_dir=cfg.lip_cache_dir,
        load_video=load_video,
    )
    dataset = _fraction_subset(dataset, cfg.train_fraction, cfg.subset_seed, 'train', run_dir)
    train_generator = torch.Generator().manual_seed(cfg.global_seed)
    loader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        worker_init_fn=_seed_worker,
        generator=train_generator,
    )
    dev_loader = None
    if cfg.dev_csv_path:
        dev_dataset = AVSEC3Dataset(
            cfg.dev_csv_path,
            random_crop=False,
            lip_cache_dir=cfg.dev_lip_cache_dir,
            load_video=load_video,
        )
        dev_dataset = _fraction_subset(dev_dataset, cfg.dev_fraction, cfg.subset_seed + 1, 'dev', run_dir)
        dev_generator = torch.Generator().manual_seed(cfg.global_seed + 1)
        dev_loader = DataLoader(
            dev_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            worker_init_fn=_seed_worker,
            generator=dev_generator,
        )

    model = build_model(cfg).to(cfg.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    scheduler = _build_lr_scheduler(optimizer, cfg)
    criterion = AVSELoss(cfg).to(cfg.device)
    best_loss = float('inf')
    epochs_without_improvement = 0
    log_file, log_writer = _open_train_log(run_dir)
    epoch_log_file, epoch_writer = _open_epoch_log(run_dir)

    try:
        for epoch in range(cfg.epochs):
            model.train()
            total_loss = 0
            total_visual_tokens = 0.0
            total_batches = min(len(loader), args.max_batches) if args.max_batches else len(loader)
            progress = tqdm(total=total_batches, desc=f'Epoch {epoch+1}/{cfg.epochs}', unit='batch')
            for batch_idx, batch in enumerate(loader, start=1):
                enhanced_audio, clean_audio, noisy_audio, video, qformer_output, aux_outputs = _forward_batch(model, batch, cfg, load_video)
                loss_components = criterion.components(enhanced_audio, clean_audio, noisy_audio, video, qformer_output, aux_outputs)
                loss = loss_components['loss']

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                total_visual_tokens += loss_components['visual_token_count'].item()
                running_loss = total_loss / batch_idx
                progress.set_postfix(loss=f'{loss.item():.6g}', avg=f'{running_loss:.6g}')
                progress.update(1)
                log_writer.writerow({
                    'epoch': epoch + 1,
                    'batch': batch_idx,
                    'loss': f'{loss.item():.6f}',
                    'avg_loss': f'{running_loss:.6f}',
                    'si_sdr': f"{loss_components['si_sdr'].item():.6f}",
                    'sisdr_loss': f"{loss_components['sisdr_loss'].item():.6f}",
                    'stft_loss': f"{loss_components['stft_loss'].item():.6f}",
                    'mse_loss': f"{loss_components['mse_loss'].item():.6f}",
                    'uw_so_sisdr_weight': f"{loss_components['uw_so_sisdr_weight'].item():.6f}",
                    'uw_so_stft_weight': f"{loss_components['uw_so_stft_weight'].item():.6f}",
                    'uw_so_wavlm_weight': f"{loss_components['uw_so_wavlm_weight'].item():.6f}",
                    'uw_so_avhubert_weight': f"{loss_components['uw_so_avhubert_weight'].item():.6f}",
                    'wavlm_loss': f"{loss_components['wavlm_loss'].item():.6f}",
                    'avhubert_loss': f"{loss_components['avhubert_loss'].item():.6f}",
                    'audio_aux_loss': f"{loss_components['audio_aux_loss'].item():.6f}",
                    'visual_aux_loss': f"{loss_components['visual_aux_loss'].item():.6f}",
                    'modality_av_weight': f"{loss_components['modality_av_weight'].item():.6f}",
                    'modality_audio_weight': f"{loss_components['modality_audio_weight'].item():.6f}",
                    'modality_visual_weight': f"{loss_components['modality_visual_weight'].item():.6f}",
                    'critic_reward_loss': f"{loss_components['critic_reward_loss'].item():.6f}",
                    'token_cost_loss': f"{loss_components['token_cost_loss'].item():.6f}",
                    'visual_token_count': f"{loss_components['visual_token_count'].item():.6f}",
                    'ranking_loss': f"{loss_components['ranking_loss'].item():.6f}",
                    'learning_rate': _current_lr(optimizer),
                })
                if batch_idx % args.log_every == 0:
                    tqdm.write(f"Epoch {epoch+1}, Batch {batch_idx}, Loss: {loss.item():.6g}, Avg Loss: {running_loss:.6g}")
                if args.max_batches and batch_idx >= args.max_batches:
                    break
            progress.close()
            log_file.flush()

            batches_seen = batch_idx
            avg_loss = total_loss / batches_seen
            avg_visual_tokens = total_visual_tokens / batches_seen
            dev_metrics = _validate(
                model,
                dev_loader,
                criterion,
                cfg,
                load_video,
                max_batches=args.max_dev_batches,
            ) if dev_loader is not None else None
            score = dev_metrics['loss'] if dev_metrics is not None else avg_loss
            score_name = 'Dev Loss' if dev_metrics is not None else 'Train Loss'
            scheduler_metric = (
                dev_metrics['loss']
                if scheduler is not None and cfg.lr_scheduler_monitor == 'dev_loss' and dev_metrics is not None
                else avg_loss
            )
            previous_lr = _current_lr(optimizer)
            if scheduler is not None:
                scheduler.step(scheduler_metric)
                new_lr = _current_lr(optimizer)
                if new_lr < previous_lr:
                    tqdm.write(
                        f"Learning rate reduced: {previous_lr:.6g} -> {new_lr:.6g} "
                        f"({cfg.lr_scheduler_monitor}: {scheduler_metric:.6g})"
                    )
            if dev_metrics is not None:
                tqdm.write(
                    f"Epoch {epoch+1}, Train Loss: {avg_loss:.6g}, "
                    f"Dev Loss: {dev_metrics['loss']:.6g}, Dev SI-SDR: {dev_metrics['si_sdr']:.2f}, "
                    f"LR: {_current_lr(optimizer):.6g}"
                )
            else:
                tqdm.write(f"Epoch {epoch+1}, Train Loss: {avg_loss:.6g}, LR: {_current_lr(optimizer):.6g}")

            improved = score < best_loss - cfg.min_delta
            if improved:
                best_loss = score
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            epoch_writer.writerow({
                'epoch': epoch + 1,
                'train_loss': f'{avg_loss:.6f}',
                'dev_loss': f"{dev_metrics['loss']:.6f}" if dev_metrics is not None else '',
                'dev_si_sdr': f"{dev_metrics['si_sdr']:.6f}" if dev_metrics is not None else '',
                'dev_stft_loss': f"{dev_metrics['stft_loss']:.6f}" if dev_metrics is not None else '',
                'dev_mse_loss': f"{dev_metrics['mse_loss']:.6f}" if dev_metrics is not None else '',
                'train_visual_tokens': f'{avg_visual_tokens:.6f}',
                'dev_visual_tokens': f"{dev_metrics['visual_token_count']:.6f}" if dev_metrics is not None else '',
                'best_score': f'{best_loss:.6f}',
                'epochs_without_improvement': epochs_without_improvement,
                'learning_rate': _current_lr(optimizer),
            })
            epoch_log_file.flush()

            checkpoint = {
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                'epoch': epoch + 1,
                'loss': avg_loss,
                'score': score,
                'score_name': score_name,
                'dev_metrics': dev_metrics,
                'config': _config_dict(cfg),
                'run_dir': run_dir,
            }
            torch.save(checkpoint, os.path.join(cfg.checkpoint_dir, 'last.pt'))
            if improved:
                best_epoch_path = os.path.join(cfg.checkpoint_dir, f'best_epoch_{epoch + 1:03d}.pt')
                for old_best_path in Path(cfg.checkpoint_dir).glob('best_epoch_*.pt'):
                    if old_best_path != Path(best_epoch_path):
                        old_best_path.unlink()
                torch.save(checkpoint, best_epoch_path)
                torch.save(checkpoint, cfg.best_checkpoint)
                tqdm.write(
                    f"Saved best checkpoint by {score_name}: {best_loss:.6g} "
                    f"({os.path.basename(best_epoch_path)} and best.pt)"
                )
            elif dev_loader is not None and not args.no_early_stopping:
                tqdm.write(
                    f"No dev improvement for {epochs_without_improvement}/{cfg.patience} epochs "
                    f"(best {score_name}: {best_loss:.6g})"
                )
                if epochs_without_improvement >= cfg.patience:
                    tqdm.write(f"Early stopping at epoch {epoch+1}.")
                    break
    finally:
        log_file.close()
        epoch_log_file.close()

if __name__ == "__main__":
    train()
