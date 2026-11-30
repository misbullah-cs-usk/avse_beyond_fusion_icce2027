import argparse
import concurrent.futures
import csv
import json
import multiprocessing
import os
import sys
from datetime import datetime

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import torch
import torch.nn.functional as F
from pesq import pesq
from pystoi import stoi
import numpy as np
from scipy.io import wavfile
from tqdm import tqdm
from utils.dataset import AVSEC3Dataset
from utils.audio_processing import istft, stft
from utils.model_factory import build_model
from config import Config
from torch.utils.data import DataLoader

def evaluate():
    args = _parse_args()
    cfg = _apply_args(Config(), args)
    load_video = cfg.fusion_type != 'audio_only'
    eval_lip_cache_dir = args.lip_cache_dir or cfg.test_lip_cache_dir
    dataset = AVSEC3Dataset(
        args.csv,
        random_crop=False,
        lip_cache_dir=eval_lip_cache_dir,
        load_video=load_video,
        full_utterance=True,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    model = build_model(cfg).to(cfg.device)
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=cfg.device)
        state = checkpoint.get('model_state_dict', checkpoint)
        model.load_state_dict(state, strict=False)
    model.eval()
    eval_dir = _build_eval_dir(args)
    os.makedirs(eval_dir, exist_ok=True)
    enhanced_dir = args.save_dir or os.path.join(eval_dir, 'enhanced_wavs')
    os.makedirs(enhanced_dir, exist_ok=True)
    _write_eval_config(eval_dir, enhanced_dir, cfg, args)

    metric_tasks = []
    token_records = []
    with torch.no_grad():
        progress = tqdm(loader, desc='Phase 1/2: enhancing', unit='sample')
        for idx, batch in enumerate(progress):
            out_path = os.path.join(enhanced_dir, f'enhanced_{idx:05d}.wav')
            if not (args.reuse_enhanced and os.path.isfile(out_path)):
                noisy_audio = batch['noisy_audio'].to(cfg.device)
                video = batch['video'].to(cfg.device) if load_video else None
                video_fps = float(batch['video_fps'].item()) if load_video else cfg.video_fps
                enhancement_result = _enhance_full_utterance(
                    model,
                    noisy_audio,
                    video,
                    video_fps,
                    cfg,
                    args.inference_chunk_batch_size,
                    collect_qformer=cfg.use_qformer,
                )
                if cfg.use_qformer:
                    enhanced_tensor, utterance_token_records = enhancement_result
                    for record in utterance_token_records:
                        token_records.append({'sample': idx, **record})
                else:
                    enhanced_tensor = enhancement_result
                enhanced_audio = enhanced_tensor.squeeze().cpu().numpy().astype(np.float32)
                wavfile.write(out_path, cfg.sample_rate, enhanced_audio)
            clean_path = dataset.data.iloc[idx]['clean_path']
            metric_tasks.append((idx, clean_path, out_path, cfg.sample_rate))

    manifest_path = os.path.join(eval_dir, 'enhanced_manifest.csv')
    with open(manifest_path, 'w', newline='') as manifest_file:
        writer = csv.writer(manifest_file)
        writer.writerow(['sample', 'clean_path', 'enhanced_path', 'sample_rate'])
        writer.writerows(metric_tasks)

    if token_records:
        token_log_path = os.path.join(eval_dir, 'token_log.csv')
        with open(token_log_path, 'w', newline='') as token_file:
            fields = [
                'sample', 'chunk', 'valid_audio_samples', 'selected_tokens',
                'controller_confidence',
            ]
            writer = csv.DictWriter(token_file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(token_records)

    del model
    if cfg.device == 'cuda':
        torch.cuda.empty_cache()

    if args.skip_metrics:
        print(f"Enhanced-audio generation complete: {len(metric_tasks)} samples")
        print(f"Manifest: {manifest_path}")
        return

    results = _calculate_metrics_parallel(metric_tasks, args.metric_workers)
    pesq_scores = [result['pesq'] for result in results]
    stoi_scores = [result['stoi'] for result in results]
    sisdr_scores = [result['si_sdr'] for result in results]

    log_path = os.path.join(eval_dir, 'eval_log.csv')
    with open(log_path, 'w', newline='') as sample_log:
        fields = ['sample', 'enhanced_path', 'pesq', 'stoi', 'si_sdr', 'metric_error']
        sample_writer = csv.DictWriter(sample_log, fieldnames=fields)
        sample_writer.writeheader()
        for result in results:
            sample_writer.writerow({
                **result,
                'pesq': _format_metric(result['pesq']),
                'stoi': _format_metric(result['stoi']),
                'si_sdr': _format_metric(result['si_sdr']),
            })

    final_metrics = {
        'pesq': _json_metric(_nanmean(pesq_scores)),
        'stoi': _json_metric(_nanmean(stoi_scores)),
        'si_sdr': _json_metric(_nanmean(sisdr_scores)),
        'samples': len(pesq_scores),
        'samples_with_pesq': _valid_count(pesq_scores),
        'samples_with_stoi': _valid_count(stoi_scores),
        'samples_with_si_sdr': _valid_count(sisdr_scores),
    }
    if token_records:
        token_counts = np.asarray(
            [record['selected_tokens'] for record in token_records],
            dtype=np.float64,
        )
        unique_counts, count_frequency = np.unique(token_counts.astype(np.int64), return_counts=True)
        final_metrics['visual_tokens'] = {
            'chunks': len(token_records),
            'mean': float(np.mean(token_counts)),
            'median': float(np.median(token_counts)),
            'std': float(np.std(token_counts)),
            'min': float(np.min(token_counts)),
            'max': float(np.max(token_counts)),
            'distribution': {
                str(int(token_count)): int(frequency)
                for token_count, frequency in zip(unique_counts, count_frequency)
            },
        }
    with open(os.path.join(eval_dir, 'eval_metrics.json'), 'w') as file:
        json.dump(final_metrics, file, indent=2, sort_keys=True)
    print(f"Evaluation directory: {eval_dir}")
    print(
        "PESQ: "
        f"{_format_final_metric(final_metrics['pesq'], 3)}, "
        f"STOI: {_format_final_metric(final_metrics['stoi'], 3)}, "
        f"SI-SDR: {_format_final_metric(final_metrics['si_sdr'], 2)} dB"
    )

def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='metadata/avse3/test_list_mono_avse3.csv')
    parser.add_argument('--checkpoint')
    parser.add_argument('--model-type', choices=['stft_crn', 'stft_mamba', 'avse_baseline', 'fullsubnet', 'stft_unet', 'waveform_tcn', 'waveform_dprnn'])
    parser.add_argument('--fusion-type', choices=[
        'audio_only', 'concat', 'film', 'cross_attention', 'gated',
        'true_concat', 'static_gated', 'adaptive_gated',
    ])
    parser.add_argument('--visual-encoder-type', choices=['separable', 'pretrained_resnet'])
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
    parser.add_argument('--save-dir')
    parser.add_argument('--metric-workers', type=int, default=8)
    parser.add_argument('--inference-chunk-batch-size', type=int, default=8)
    parser.add_argument('--reuse-enhanced', action='store_true')
    parser.add_argument(
        '--skip-metrics',
        action='store_true',
        help='Generate/reuse enhanced WAVs and the manifest without PESQ, STOI, or SI-SDR.',
    )
    parser.add_argument('--lip-cache-dir')
    parser.add_argument('--pretrained-visual-path')
    parser.add_argument('--visual-dropout', type=float)
    parser.add_argument('--use-adaptive-modality-gate', action='store_true')
    parser.add_argument('--use-modality-aux-losses', action='store_true')
    parser.add_argument('--use-qformer', action='store_true')
    parser.add_argument('--qformer-type', choices=['none', 'fixed', 'dynamic'])
    parser.add_argument('--qformer-hidden-dim', type=int)
    parser.add_argument('--qformer-fixed-token-count', type=int)
    parser.add_argument('--qformer-max-tokens', type=int)
    parser.add_argument('--qformer-budgets')
    parser.add_argument('--qformer-controller-type', choices=['trainable', 'dummy'])
    parser.add_argument('--qformer-differentiable', action='store_true')
    parser.add_argument('--qformer-gumbel-temperature', type=float)
    parser.add_argument('--eval-dir')
    return parser.parse_args()

def _apply_args(cfg, args):
    if args.metric_workers < 1:
        raise ValueError('--metric-workers must be at least 1')
    if args.inference_chunk_batch_size < 1:
        raise ValueError('--inference-chunk-batch-size must be at least 1')
    for key in (
        'model_type',
        'fusion_type',
        'visual_encoder_type',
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
        'qformer_type',
        'qformer_hidden_dim',
        'qformer_fixed_token_count',
        'qformer_max_tokens',
        'qformer_controller_type',
        'qformer_gumbel_temperature',
        'visual_dropout',
    ):
        value = getattr(args, key, None)
        if value is not None:
            setattr(cfg, key, value)
    if getattr(args, 'pretrained_visual_path', None):
        cfg.pretrained_visual_path = args.pretrained_visual_path
    if args.use_qformer:
        cfg.use_qformer = True
        if cfg.qformer_type == 'none':
            cfg.qformer_type = 'fixed'
    if args.qformer_differentiable:
        cfg.qformer_differentiable = True
    if args.use_adaptive_modality_gate:
        cfg.use_adaptive_modality_gate = True
    if args.use_modality_aux_losses:
        cfg.use_modality_aux_losses = True
    if args.qformer_budgets:
        cfg.qformer_budgets = [int(value) for value in args.qformer_budgets.split(',') if value.strip()]
    if args.lip_cache_dir:
        cfg.lip_cache_dir = args.lip_cache_dir
        cfg.test_lip_cache_dir = args.lip_cache_dir
    if cfg.device == 'cuda' and not torch.cuda.is_available():
        visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '<not set>')
        raise RuntimeError(
            'CUDA evaluation was requested, but torch.cuda.is_available() is false. '
            f'CUDA_VISIBLE_DEVICES={visible_devices!r}. Select an available GPU or pass '
            '--device cpu for models that support CPU inference.'
        )
    return cfg

def _build_eval_dir(args):
    if args.eval_dir:
        return args.eval_dir
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    if args.checkpoint:
        checkpoint_dir = os.path.dirname(args.checkpoint)
        run_dir = os.path.dirname(checkpoint_dir)
        return os.path.join(run_dir, f'eval_{timestamp}')
    return os.path.join('eval_runs', f'eval_{timestamp}')

def _write_eval_config(eval_dir, enhanced_dir, cfg, args):
    keys = [
        key
        for key, value in cfg.__class__.__dict__.items()
        if not key.startswith('_') and not callable(value)
    ]
    payload = {key: getattr(cfg, key) for key in keys}
    payload.update(cfg.__dict__)
    payload['command_args'] = vars(args)
    payload['eval_dir'] = eval_dir
    payload['enhanced_audio_dir'] = enhanced_dir
    payload['evaluation_scope'] = 'full_utterance_chunked'
    payload['evaluation_pipeline'] = 'generate_all_then_parallel_cpu_metrics'
    payload['metric_workers'] = args.metric_workers
    payload['inference_chunk_batch_size'] = args.inference_chunk_batch_size
    payload['evaluation_chunk_samples'] = int(cfg.audio_duration * cfg.sample_rate)
    payload['evaluation_chunk_video_frames'] = cfg.num_frames
    with open(os.path.join(eval_dir, 'eval_config.json'), 'w') as file:
        json.dump(payload, file, indent=2, sort_keys=True)

def _align_numpy(ref, est):
    length = min(ref.shape[-1], est.shape[-1])
    return ref[:length].astype(np.float32), est[:length].astype(np.float32)

def _enhance_full_utterance(
    model,
    noisy_audio,
    video,
    video_fps,
    cfg,
    chunk_batch_size=1,
    collect_qformer=False,
):
    chunk_samples = int(cfg.audio_duration * cfg.sample_rate)
    chunk_frames = cfg.num_frames
    waveform_models = ('avse_baseline', 'waveform_tcn', 'waveform_dprnn')
    audio_chunks = []
    video_chunks = []
    valid_lengths = []

    for audio_start in range(0, noisy_audio.size(-1), chunk_samples):
        audio_chunk = noisy_audio[..., audio_start:audio_start + chunk_samples]
        valid_samples = audio_chunk.size(-1)
        if valid_samples < chunk_samples:
            audio_chunk = F.pad(audio_chunk, (0, chunk_samples - valid_samples))

        video_chunk = None
        if video is not None:
            start_sec = audio_start / cfg.sample_rate
            video_start = int(round(start_sec * video_fps))
            video_chunk = video[:, video_start:video_start + chunk_frames]
            if video_chunk.size(1) < chunk_frames:
                missing = chunk_frames - video_chunk.size(1)
                if video_chunk.size(1) > 0:
                    pad = video_chunk[:, -1:].expand(-1, missing, -1, -1, -1)
                else:
                    pad = video.new_zeros(
                        video.size(0), missing, video.size(2), video.size(3), video.size(4)
                    )
                video_chunk = torch.cat([video_chunk, pad], dim=1)

        audio_chunks.append(audio_chunk)
        if video_chunk is not None:
            video_chunks.append(video_chunk)
        valid_lengths.append(valid_samples)

    enhanced_chunks = []
    token_records = []
    for start in range(0, len(audio_chunks), chunk_batch_size):
        stop = start + chunk_batch_size
        audio_batch = torch.cat(audio_chunks[start:stop], dim=0)
        video_batch = torch.cat(video_chunks[start:stop], dim=0) if video_chunks else None

        if cfg.model_type in waveform_models:
            enhanced_batch = model(audio_batch, video_batch)
        else:
            noisy_spec = stft(
                audio_batch,
                n_fft=cfg.n_fft,
                hop=cfg.hop_length,
                win_length=cfg.win_length,
            )
            enhanced_spec = model(noisy_spec, video_batch)
            if collect_qformer:
                qformer_output = getattr(model, 'qformer_out', None)
                if qformer_output is None:
                    raise RuntimeError('Q-Former diagnostics requested, but the model produced no Q-Former output.')
                token_counts = qformer_output.token_counts.detach().float().cpu()
                if qformer_output.allocation_logits is not None:
                    confidence = torch.softmax(
                        qformer_output.allocation_logits.detach(), dim=-1
                    ).amax(dim=-1).cpu()
                else:
                    confidence = torch.ones_like(token_counts)
                for offset, valid_samples in enumerate(valid_lengths[start:stop]):
                    token_records.append({
                        'chunk': start + offset,
                        'valid_audio_samples': int(valid_samples),
                        'selected_tokens': int(round(float(token_counts[offset].item()))),
                        'controller_confidence': float(confidence[offset].item()),
                    })
            enhanced_batch = istft(
                enhanced_spec,
                n_fft=cfg.n_fft,
                hop=cfg.hop_length,
                win_length=cfg.win_length,
                length=chunk_samples,
            )
        for offset, valid_samples in enumerate(valid_lengths[start:stop]):
            enhanced_chunks.append(enhanced_batch[offset:offset + 1, ..., :valid_samples])

    enhanced = torch.cat(enhanced_chunks, dim=-1)
    if collect_qformer:
        return enhanced, token_records
    return enhanced

def _read_wav_float(path, expected_sample_rate=None):
    sample_rate, audio = wavfile.read(path)
    if expected_sample_rate is not None and sample_rate != expected_sample_rate:
        raise ValueError(
            f'Unexpected sample rate for {path}: {sample_rate} != {expected_sample_rate}'
        )
    audio = np.asarray(audio)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if np.issubdtype(audio.dtype, np.integer):
        scale = float(np.iinfo(audio.dtype).max)
        audio = audio.astype(np.float32) / max(scale, 1.0)
    return audio.astype(np.float32)

def _calculate_metric_task(task):
    idx, clean_path, enhanced_path, sample_rate = task
    clean_audio = _read_wav_float(clean_path, sample_rate)
    enhanced_audio = _read_wav_float(enhanced_path, sample_rate)
    clean_audio, enhanced_audio = _align_numpy(clean_audio, enhanced_audio)

    metric_errors = []
    pesq_value, error = _safe_metric(
        lambda: pesq(sample_rate, clean_audio, enhanced_audio, 'wb')
    )
    if error:
        metric_errors.append(f'pesq:{error}')
    stoi_value, error = _safe_metric(
        lambda: stoi(clean_audio, enhanced_audio, sample_rate, extended=False)
    )
    if error:
        metric_errors.append(f'stoi:{error}')
    sisdr_value, error = _safe_metric(lambda: si_sdr_numpy(enhanced_audio, clean_audio))
    if error:
        metric_errors.append(f'si_sdr:{error}')

    return {
        'sample': idx,
        'enhanced_path': enhanced_path,
        'pesq': pesq_value,
        'stoi': stoi_value,
        'si_sdr': sisdr_value,
        'metric_error': ';'.join(metric_errors),
    }

def _calculate_metrics_parallel(tasks, workers):
    if workers == 1:
        iterator = map(_calculate_metric_task, tasks)
        return list(tqdm(iterator, total=len(tasks), desc='Phase 2/2: metrics', unit='sample'))

    # Phase 1 has released the model and Phase 2 never calls CUDA. On Linux,
    # fork avoids re-importing the CUDA/Mamba evaluator in every CPU worker.
    context = multiprocessing.get_context('fork')
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
    ) as executor:
        iterator = executor.map(_calculate_metric_task, tasks, chunksize=4)
        return list(tqdm(iterator, total=len(tasks), desc='Phase 2/2: metrics', unit='sample'))

def _safe_metric(fn):
    try:
        value = float(fn())
        if not np.isfinite(value):
            return np.nan, 'non_finite'
        return value, ''
    except Exception as exc:
        return np.nan, exc.__class__.__name__

def _format_metric(value):
    if value is None or not np.isfinite(value):
        return 'nan'
    return f'{value:.6f}'

def _valid_count(values):
    return int(np.isfinite(np.asarray(values, dtype=np.float64)).sum())

def _nanmean(values):
    array = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(array)
    if not valid.any():
        return np.nan
    return float(array[valid].mean())

def _json_metric(value):
    if value is None or not np.isfinite(value):
        return None
    return float(value)

def _format_final_metric(value, digits):
    if value is None:
        return 'nan'
    return f'{value:.{digits}f}'

def si_sdr_numpy(est, ref):
    ref = ref / (np.linalg.norm(ref) + 1e-8)
    est = est / (np.linalg.norm(est) + 1e-8)
    s_target = np.dot(est, ref) * ref
    e_noise = est - s_target
    return 10 * np.log10(np.sum(s_target**2) / (np.sum(e_noise**2) + 1e-8))

if __name__ == "__main__":
    evaluate()
