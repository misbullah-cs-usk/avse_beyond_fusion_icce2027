"""Export the six selected archival best.pt files as model-only safetensors.

This maintainer command needs the original toolkit archive, not just the release tree.
It refuses to overwrite assets or the model index.
"""
import argparse
import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch

ROOT = Path(__file__).resolve().parents[1]
INFERENCE_KEYS = (
    'model_type', 'fusion_type', 'visual_encoder_type', 'freeze_pretrained_visual',
    'use_qformer', 'use_modality_aux_losses', 'use_adaptive_modality_gate',
    'modality_dropout', 'visual_dropout', 'mamba_layers', 'mamba_state_dim',
    'mamba_conv_kernel', 'mamba_expand', 'mamba_dropout', 'sample_rate', 'video_fps',
    'audio_duration', 'num_frames', 'lip_crop_size', 'n_fft', 'hop_length', 'win_length',
)
TRAINING_KEYS = (
    'global_seed', 'subset_seed', 'batch_size', 'epochs', 'learning_rate', 'patience',
    'train_fraction', 'dev_fraction', 'loss_mode', 'sisdr_loss_weight', 'use_uw_so_loss',
    'uw_so_temperature', 'use_wavlm_loss', 'wavlm_loss_weight', 'wavlm_model_size', 'wavlm_num_layers',
    'lr_scheduler_type', 'lr_scheduler_factor', 'lr_scheduler_patience', 'min_learning_rate',
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def export(archive):
    directory = ROOT / 'pretrained'
    index = directory / 'models.json'
    models = {}
    if index.exists():
        raise FileExistsError(index)
    torch.set_num_threads(2)
    for corpus in ('avse3', 'tmsv'):
        recipe = 'conference' if corpus == 'avse3' else 'tmsv'
        for backbone, objective in (('crn', 'l2'), ('crn', 'l4'), ('mamba', 'l4')):
            tag = f'{corpus}-{backbone}-{objective}'
            suffix = 'l2_wavlm' if objective == 'l2' else 'l4_wavlm_uw_so'
            source = Path('egs') / corpus / 'exp_conference_stages/stage2_loss_seed42' / f'stft_{backbone}_adaptive_gated_{suffix}_{recipe}_s2'
            run = archive / source
            checkpoint, config_file = run / 'checkpoints/best.pt', run / 'config.json'
            output = directory / f'{tag}.safetensors'
            if output.exists():
                raise FileExistsError(output)
            cfg = json.loads(config_file.read_text())
            if (cfg['global_seed'], cfg['model_type'], cfg['fusion_type'], cfg['use_wavlm_loss'], cfg['use_uw_so_loss']) != (42, f'stft_{backbone}', 'adaptive_gated', True, objective == 'l4'):
                raise ValueError(f'Config does not match selected run: {source}')
            if cfg['use_qformer'] or cfg['use_modality_aux_losses'] or cfg['visual_encoder_type'] != 'pretrained_resnet':
                raise ValueError(f'Unexpected architecture for {source}')
            data = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
            embedded = data['config']
            for k in (*INFERENCE_KEYS, 'global_seed', 'use_wavlm_loss', 'use_uw_so_loss'):
                if json.dumps(cfg[k]) != json.dumps(embedded[k]):
                    raise ValueError(f'Embedded config mismatch: {tag}/{k}')
            state = data['model_state_dict']
            payload = {name: value.detach().contiguous().clone() for name, value in state.items()}
            save_file(payload, str(output), metadata={'format': 'pt', 'model_id': tag})
            restored = load_file(str(output), device='cpu')
            if set(state) != set(restored) or any(
                state[k].dtype != restored[k].dtype or not torch.equal(state[k], restored[k]) for k in state
            ):
                raise ValueError(f'Export round-trip did not preserve tensors: {tag}')
            archive_metrics = json.loads((run / 'eval_full_test/eval_metrics.json').read_text())
            models[tag] = {
                'filename': output.name, 'sha256': sha256(output), 'bytes': output.stat().st_size,
                'dataset': corpus, 'backbone': backbone, 'objective': objective.upper(),
                'role': 'paper_table_iii' if objective == 'l4' else 'crn_alternative',
                'epoch': data['epoch'], 'archival_checkpoint': str(source / 'checkpoints/best.pt'),
                'archival_checkpoint_sha256': sha256(checkpoint), 'archival_config_sha256': sha256(config_file),
                'inference': {k: cfg[k] for k in INFERENCE_KEYS},
                'training': {k: cfg[k] for k in TRAINING_KEYS if k in cfg},
                'archival_test_metrics': {k: archive_metrics[k] for k in ('pesq', 'stoi', 'si_sdr', 'samples')},
                'tensor_roundtrip': 'all model_state_dict tensors identical', 'tensor_count': len(state),
            }
            del state, restored, payload, data
            print(f'{tag}: epoch {models[tag]["epoch"]}, {models[tag]["bytes"]} bytes', flush=True)
    with index.open('x') as f:
        json.dump({'schema': 1, 'models': models}, f, indent=2, sort_keys=True)
        f.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    export(parser.parse_args().archive.resolve(strict=True))
