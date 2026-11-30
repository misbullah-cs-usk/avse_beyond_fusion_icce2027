from models.avse_model import AVSEModel
from models.avse_baseline_model import AVSEBaselineModel
from models.crn_model import AVSECRNModel
from models.fullsubnet_model import FullSubNetModel
from models.mamba_model import AVSEMambaModel
from models.waveform_dprnn import AVWaveformDPRNN
from models.waveform_model import AVWaveformTCN


def build_model(cfg):
    if cfg.model_type == 'waveform_dprnn':
        return AVWaveformDPRNN(cfg)
    if cfg.model_type == 'waveform_tcn':
        return AVWaveformTCN(cfg)
    if cfg.model_type == 'avse_baseline':
        return AVSEBaselineModel(cfg)
    if cfg.model_type == 'fullsubnet':
        return FullSubNetModel(cfg)
    if cfg.model_type == 'stft_mamba':
        return AVSEMambaModel(cfg)
    if cfg.model_type == 'stft_crn':
        return AVSECRNModel(cfg)
    if cfg.model_type == 'stft_unet':
        return AVSEModel(cfg)
    raise ValueError(f"Unknown model_type: {cfg.model_type}")
