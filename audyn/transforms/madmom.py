from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..functional.madmom import is_callable_torch_window, stft


class MadmomShortTimeFourierTransform(nn.Module):
    def __init__(
        self,
        n_fft: int = 2048,
        hop_length: int = 441,
        window: torch.Tensor = torch.hann_window,
        include_nyquist: bool = False,
    ) -> None:
        super().__init__()

        self.n_fft = n_fft
        self.hop_length = hop_length
        self.include_nyquist = include_nyquist

        if window is None:
            _window = window
        elif isinstance(window, torch.Tensor):
            _window = window
        elif is_callable_torch_window(window):
            _window = window(n_fft, periodic=False)
        elif callable(window):
            _window = window(n_fft)
        else:
            raise ValueError(f"Unsupported window type: {type(window)}")

        self.register_buffer("window", _window)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        window = self.window

        if window is not None:
            window = window.to(input.device)

        return stft(
            input,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            include_nyquist=self.include_nyquist,
        )


class MadmomSpectrogram(nn.Module):
    """Spectrogram of a waveform using madmom-compatible STFT settings.

    Args:
        n_fft (int): FFT size. Default: ``2048``.
        win_length (int or None): Window length. ``None`` uses ``n_fft``.
        hop_length (int): Samples between frames. Default: ``441``.
        pad (int): Extra zero padding on each side of the waveform before STFT.
            Default: ``0``, preserving madmom's frame positions.
        power (float or None): Exponent of the STFT magnitude. ``1`` returns
            madmom's magnitude spectrogram, ``2`` returns a power spectrogram,
            and ``None`` returns the complex STFT. Default: ``1``.
        window_fn (callable): Function creating the STFT window.
            Default: ``torch.hann_window``.
        wkwargs (dict or None): Keyword arguments passed to ``window_fn``.
            For PyTorch window functions, ``periodic=False`` is used unless overridden.
        take_log (bool): Apply ``log10(1 + x)`` after the magnitude is raised to
            ``power``. Default: ``False``.
        include_nyquist (bool): Include the Nyquist bin. Default: ``False``.
    """

    def __init__(
        self,
        n_fft: int = 2048,
        win_length: Optional[int] = None,
        hop_length: int = 441,
        pad: int = 0,
        window_fn: Callable[[int], torch.Tensor] = torch.hann_window,
        power: Optional[float] = 1.0,
        wkwargs: Optional[Dict[str, Any]] = None,
        take_log: bool = False,
        include_nyquist: bool = False,
    ) -> None:
        super().__init__()

        if isinstance(pad, bool) or not isinstance(pad, int) or pad < 0:
            raise ValueError("pad must be a nonnegative integer")

        if win_length is None:
            win_length = n_fft

        if not 0 < win_length <= n_fft:
            raise ValueError("win_length must be positive and at most n_fft")

        if is_callable_torch_window(window_fn):
            if wkwargs is None:
                window = window_fn(win_length, periodic=False)
            elif "periodic" in wkwargs:
                window = window_fn(win_length, **wkwargs)
            else:
                window = window_fn(win_length, periodic=False, **wkwargs)
        else:
            if wkwargs is None:
                window = window_fn(win_length)
            else:
                window = window_fn(win_length, **wkwargs)

        if not isinstance(window, torch.Tensor) or window.size() != (win_length,):
            raise ValueError("window_fn must return a 1D Tensor of length win_length")

        if power is not None and power <= 0:
            raise ValueError("power must be positive or None")

        if take_log and power is None:
            raise ValueError("take_log requires a magnitude spectrogram (power is not None)")

        self.n_fft = n_fft
        self.power = power
        self.win_length = win_length
        self.hop_length = hop_length
        self.pad = pad
        self.take_log = take_log
        self.include_nyquist = include_nyquist
        self.register_buffer("window", window)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Return a spectrogram from a waveform shaped ``(..., time)``."""
        if self.pad:
            input = F.pad(input, (self.pad, self.pad))

        window = self.window.to(input.device)
        output = stft(
            input,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            include_nyquist=self.include_nyquist,
            win_length=self.win_length,
        )
        if self.power is None:
            return output

        output = torch.abs(output)
        output = output.pow(self.power)

        if self.take_log:
            output = torch.log10(1 + output)

        return output


class MadmomSTFT(MadmomShortTimeFourierTransform):
    """Alias of MadmomShortTimeFourierTransform."""
