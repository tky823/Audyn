import math
from typing import Any, Optional

import torch
import torch.nn.functional as F

__all__ = [
    "stft",
    "melscale_fbanks",
]


def stft(
    input: torch.Tensor,
    n_fft: int = 2048,
    hop_length: int = 441,
    window: torch.Tensor = torch.hann_window,
    include_nyquist: bool = False,
    win_length: Optional[int] = None,
) -> torch.Tensor:
    """Compute a madmom-style STFT from a Tensor shaped ``(*, timesteps)``."""
    if win_length is None:
        win_length = n_fft

    if window is None:
        _window = window
    elif isinstance(window, torch.Tensor):
        _window = window
    elif is_callable_torch_window(window):
        _window = window(win_length, periodic=False)
    elif callable(window):
        _window = window(win_length)
    else:
        raise ValueError(f"Unsupported window type: {type(window)}")

    num_samples = input.size(-1)
    num_frames = math.ceil(num_samples / hop_length)
    left_padding = n_fft // 2
    right_padding = (num_frames - 1) * hop_length + n_fft - (num_samples + left_padding)

    batch_shape = input.shape[:-1]
    x = F.pad(input, (left_padding, right_padding))
    x = x.reshape(-1, x.size(-1))

    output = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=_window,
        normalized=False,
        onesided=True,
        center=False,
        return_complex=True,
    )

    if not include_nyquist:
        output, _ = torch.split(output, [output.size(-2) - 1, 1], dim=-2)

    output = output.reshape(*batch_shape, *output.shape[-2:])

    return output


def melscale_fbanks(
    n_freqs: int,
    f_min: float,
    f_max: float,
    n_mels: int,
    sample_rate: int,
    norm: Optional[str] = "madmom",
) -> torch.Tensor:
    """Create madmom's Mel filterbank, shaped ``(n_freqs, actual_n_mels)``.

    The frequency bins correspond to madmom's STFT bin frequencies. Duplicate
    bin locations are removed, so the number of output bands can be smaller
    than ``n_mels``.
    ``norm="madmom"`` normalizes each discrete filter to sum to one;
    ``norm=None`` leaves the weights unchanged.
    """
    from torchaudio.functional.functional import _create_triangular_filterbank

    if norm not in [None, "madmom"]:
        raise ValueError('norm must be None or "madmom"')

    if n_freqs < 2:
        raise ValueError("n_freqs must be at least 2")

    if n_mels <= 0:
        raise ValueError("n_mels must be positive")

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    if not 0 <= f_min < f_max:
        raise ValueError("f_min and f_max must satisfy 0 <= f_min < f_max")

    bin_width = sample_rate / (2 * n_freqs)

    m_min = _hz_to_mel(f_min)
    m_max = _hz_to_mel(f_max)
    mel_freq = torch.linspace(m_min, m_max, n_mels + 2, dtype=torch.float64)
    freq = _mel_to_hz(mel_freq)
    indices = torch.floor(freq / bin_width + 0.5)
    indices = torch.clamp(indices.long(), min=0, max=n_freqs - 1)
    indices = torch.unique_consecutive(indices)

    if indices.numel() < 3:
        raise ValueError("not enough distinct FFT bins to create Mel filters")

    all_freqs = torch.arange(n_freqs, dtype=torch.float32)
    fbank = _create_triangular_filterbank(all_freqs, indices.to(torch.float32))

    if norm == "madmom":
        fbank = fbank / fbank.sum(dim=0, keepdim=True)

    return fbank


def is_callable_torch_window(window: Any) -> bool:
    if (
        window is torch.hann_window
        or window is torch.hamming_window
        or window is torch.kaiser_window
        or window is torch.bartlett_window
        or window is torch.blackman_window
    ):
        return True
    else:
        return False


def _hz_to_mel(freq: float | torch.Tensor) -> float | torch.Tensor:
    if isinstance(freq, torch.Tensor):
        return 1127.01048 * torch.log(freq / 700 + 1)
    else:
        return 1127.01048 * math.log(freq / 700 + 1)


def _mel_to_hz(mel_freq: float | torch.Tensor) -> float | torch.Tensor:
    if isinstance(mel_freq, torch.Tensor):
        return 700 * (torch.exp(mel_freq / 1127.01048) - 1)
    else:
        return 700 * (math.exp(mel_freq / 1127.01048) - 1)
