import copy
import math
from typing import Callable, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.common_types import _size_1_t
from torch.nn.modules.utils import _single

from ..functional.selective_scan import selective_scan

__all__ = [
    "Mamba1Layer",
    "Mamba1",
]


class Mamba1Layer(nn.Module):
    """Mamba1 block with prenormalization and a residual connection.

    This implements the unfused Mamba1 block as ``input + Mamba1(norm(input))``.
    Residual addition is completed inside each block so blocks can be stacked
    with ``nn.Sequential``. A final model normalization can be applied after the stack.

    Args:
        embed_dim (int): Input and output feature size.
        hidden_size (int, optional): Internal Mamba1 feature size. Defaults to twice
            ``embed_dim``.
        kernel_size (int or tuple of int): Kernel size of the causal depthwise convolution.
            Default: ``4``.
        num_states (int): Number of states per internal feature. Default: ``16``.
        delta_rank (int, optional): Rank of the step size projection. Defaults to
            ``ceil(embed_dim / 16)``.
        layer_norm_eps (float): Epsilon for the built-in RMS normalization.
            Ignored when ``norm`` is a custom callable. Default: ``1e-5``.
        batch_first (bool): Whether inputs use ``(batch_size, length, embed_dim)``.
            Default: ``False``.
        norm (bool, str, nn.Module or callable): ``True`` or ``"rms"`` selects RMS
            normalization. A custom module or callable is deep-copied and must preserve
            the input shape. ``False`` and ``None`` are not supported. Default: ``"rms"``.
        mid_proj_bias (bool): Whether the Mamba1 middle projection has a bias.
            Default: ``False``.
        out_proj_bias (bool): Whether the Mamba1 output projection has a bias.
            Default: ``False``.
        reverse (bool): Whether Mamba1 scans in reverse. The output retains the original
            sequence order. Default: ``False``.

    """

    def __init__(
        self,
        embed_dim: int,
        hidden_size: Optional[int] = None,
        kernel_size: _size_1_t = 4,
        num_states: int = 16,
        delta_rank: Optional[int] = None,
        layer_norm_eps: float = 1e-5,
        batch_first: bool = False,
        norm: Optional[
            Union[bool, str, nn.Module, Callable[[torch.Tensor], torch.Tensor]]
        ] = "rms",
        mid_proj_bias: bool = False,
        out_proj_bias: bool = False,
        reverse: bool = False,
    ) -> None:
        super().__init__()

        self.mamba = Mamba1(
            embed_dim,
            hidden_size=hidden_size,
            kernel_size=kernel_size,
            num_states=num_states,
            delta_rank=delta_rank,
            batch_first=batch_first,
            reverse=reverse,
            mid_proj_bias=mid_proj_bias,
            out_proj_bias=out_proj_bias,
        )

        if isinstance(norm, bool):
            if norm:
                if hasattr(nn, "RMSNorm"):
                    norm_cls = nn.RMSNorm
                else:
                    from .normalization import RMSNorm

                    norm_cls = RMSNorm
            else:
                raise ValueError("norm=False is not supported")

            self.norm = norm_cls(embed_dim, eps=layer_norm_eps)
        elif isinstance(norm, str):
            if norm == "rms":
                if hasattr(nn, "RMSNorm"):
                    norm_cls = nn.RMSNorm
                else:
                    from .normalization import RMSNorm

                    norm_cls = RMSNorm
            else:
                raise ValueError(f"Unsupported norm: {norm}")

            self.norm = norm_cls(embed_dim, eps=layer_norm_eps)
        elif callable(norm):
            self.norm = copy.deepcopy(norm)
        else:
            raise ValueError(f"Unsupported norm: {norm}")

        self.batch_first = batch_first

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Apply normalization, Mamba1, and residual addition.

        Args:
            input (torch.Tensor): Sequence of shape ``(length, batch_size, embed_dim)``,
                or ``(batch_size, length, embed_dim)`` if ``batch_first=True``.

        Returns:
            torch.Tensor: Output with the same shape as input.

        """
        x = self.norm(input)
        x = self.mamba(x)
        output = x + input

        return output


class Mamba1(nn.Module):
    """Mamba1 with an optional reverse scan direction.

    Args:
        embed_dim (int): Input and output feature size.
        hidden_size (int, optional): Internal feature size. Defaults to twice ``embed_dim``.
        kernel_size (int or tuple of int): Kernel size of the causal depthwise convolution.
            Default: ``4``.
        num_states (int): Number of states per internal feature. Default: ``16``.
        delta_rank (int, optional): Rank of the step size projection. Defaults to
            ``ceil(embed_dim / 16)``.
        batch_first (bool): Whether inputs use ``(batch_size, length, embed_dim)``.
            Default: ``False``.
        reverse (bool): If ``True``, reverse the sequence before convolution and scanning,
            then restore the original sequence order in the output. Default: ``False``.
        mid_proj_bias (bool): Whether the middle projection has a bias. Default: ``False``.
        out_proj_bias (bool): Whether the output projection has a bias. Default: ``False``.

    """

    def __init__(
        self,
        embed_dim: int,
        hidden_size: Optional[int] = None,
        kernel_size: _size_1_t = 4,
        num_states: int = 16,
        delta_rank: Optional[int] = None,
        batch_first: bool = False,
        reverse: bool = False,
        mid_proj_bias: bool = False,
        out_proj_bias: bool = False,
    ) -> None:
        super().__init__()

        if hidden_size is None:
            hidden_size = 2 * embed_dim

        if delta_rank is None:
            delta_rank = (embed_dim - 1) // 16 + 1

        log_decay = torch.empty((hidden_size, num_states))
        skip_weight = torch.empty((hidden_size,))
        in_proj_weight = torch.empty((2 * hidden_size, embed_dim))

        self.log_decay = nn.Parameter(log_decay)
        self.skip_weight = nn.Parameter(skip_weight)

        self.in_proj_weight = nn.Parameter(in_proj_weight)
        self.conv1d = nn.Conv1d(
            hidden_size, hidden_size, kernel_size=kernel_size, groups=hidden_size
        )
        self.mid_proj = nn.Linear(hidden_size, delta_rank + 2 * num_states, bias=mid_proj_bias)
        self.delta_proj = nn.Linear(delta_rank, hidden_size)
        self.out_proj = nn.Linear(hidden_size, embed_dim, bias=out_proj_bias)

        self.embed_dim = embed_dim
        self.hidden_size = hidden_size
        self.kernel_size = _single(kernel_size)
        self.num_states = num_states
        self.delta_rank = delta_rank
        self.batch_first = batch_first
        self.reverse = reverse

        self._reset_parameters()

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """Forward pass of Mamba1.

        Args:
            input (torch.Tensor): Input sequence of shape ``(length, batch_size, embed_dim)``.
                If ``batch_first=True``, shape is ``(batch_size, length, embed_dim)``.

        Returns:
            torch.Tensor: Output sequence with the same shape and sequence order as input,
                including when ``reverse=True``.

        """
        hidden_size = self.hidden_size
        (kernel_size,) = self.kernel_size
        num_states = self.num_states
        delta_rank = self.delta_rank
        d = self.skip_weight

        if self.batch_first:
            x = input
        else:
            x = input.transpose(0, 1)

        if self.reverse:
            x = torch.flip(x, dims=(-2,))

        x = F.linear(x, self.in_proj_weight)
        u, z = torch.split(x, [hidden_size, hidden_size], dim=-1)
        u = u.transpose(1, 2)
        u = F.pad(u, (kernel_size - 1, 0))
        u = self.conv1d(u)
        u = F.silu(u)
        _u = self.mid_proj(u.transpose(1, 2))
        delta, b, c = torch.split(_u, [delta_rank, num_states, num_states], dim=-1)
        delta = self.delta_proj(delta)
        delta = F.softplus(delta)
        b = b.transpose(1, 2)
        c = c.transpose(1, 2)
        delta = delta.transpose(1, 2)
        a = -torch.exp(self.log_decay)
        y, _ = selective_scan(u, delta, a, b, c, d)
        y = y.transpose(1, 2)
        y = y * F.silu(z)
        x = self.out_proj(y)

        if self.reverse:
            x = torch.flip(x, dims=(-2,))

        if self.batch_first:
            output = x
        else:
            output = x.transpose(0, 1)

        return output

    def extra_repr(self) -> str:
        return f"reverse={self.reverse}"

    @torch.no_grad()
    def _reset_parameters(self) -> None:
        num_states = self.num_states
        factory_kwargs = {
            "device": self.log_decay.device,
            "dtype": self.log_decay.dtype,
        }

        nn.init.kaiming_uniform_(self.in_proj_weight, a=math.sqrt(5))

        decay = torch.arange(1, num_states + 1, **factory_kwargs)
        log_decay = torch.log(decay)
        self.log_decay.copy_(log_decay)
        nn.init.ones_(self.skip_weight)
