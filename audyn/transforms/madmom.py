import torch
import torch.nn as nn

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

        *batch_shape, length = input.size()

        if window is not None:
            window = window.to(input.device)

        x = input.contiguous()
        x = x.view(-1, length)
        x = stft(
            x,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            include_nyquist=self.include_nyquist,
        )
        *_, n_bins, n_frames = x.size()
        x = x.contiguous()
        output = x.view(*batch_shape, n_bins, n_frames)

        return output


class MadmomSTFT(MadmomShortTimeFourierTransform):
    """Alias of MadmomShortTimeFourierTransform."""
