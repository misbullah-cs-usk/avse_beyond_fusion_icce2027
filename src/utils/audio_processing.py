import torch

def stft(audio, n_fft=512, hop=160, win_length=512):
    """Convert waveform [B, T] or [B, 1, T] to real/imag STFT [B, 2, F, TT]."""
    if audio.dim() == 3:
        audio = audio.squeeze(1)
    window = torch.hann_window(win_length, device=audio.device, dtype=audio.dtype)
    spec = torch.stft(
        audio,
        n_fft=n_fft,
        hop_length=hop,
        win_length=win_length,
        window=window,
        return_complex=True,
        onesided=True,
    )
    return torch.stack([spec.real, spec.imag], dim=1)

def istft(spec, n_fft=512, hop=160, win_length=512, length=None):
    """Convert complex spectrogram [B, 2, F, T] back to audio."""
    real, imag = spec[:, 0, :, :], spec[:, 1, :, :]
    complex_spec = torch.complex(real, imag)
    window = torch.hann_window(win_length, device=spec.device, dtype=real.dtype)
    audio = torch.istft(
        complex_spec,
        n_fft=n_fft,
        hop_length=hop,
        win_length=win_length,
        window=window,
        onesided=True,
        length=length,
    )
    return audio.unsqueeze(1)
