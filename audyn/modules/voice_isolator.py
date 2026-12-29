import copy
from typing import Callable, Optional, Union

import torch
import torch.nn as nn
from torch.nn.common_types import _size_1_t

from .mamba import Mamba1


class BiMamba1(nn.Module):
    """Bidirectional Mamba1 with residual connections and output normalization.

    Independent Mamba1 modules scan the sequence in opposite directions.
    Each direction's output is added to the input, then the two results are
    concatenated, projected to ``embed_dim``, and normalized.

    Args:
        embed_dim (int): Input and output feature size.
        hidden_size (int, optional): Internal Mamba1 feature size. Defaults to twice
            ``embed_dim``.
        kernel_size (int or tuple of int): Kernel size of the causal depthwise convolution.
            Default: ``4``.
        num_states (int): Number of states per internal feature. Default: ``16``.
        delta_rank (int, optional): Rank of the step size projection. Defaults to
            ``ceil(embed_dim / 16)``.
        layer_norm_eps (float): Epsilon for the built-in normalization.
            Ignored when ``norm`` is a custom callable. Default: ``1e-5``.
        batch_first (bool): Whether inputs use ``(batch_size, length, embed_dim)``.
            Default: ``False``.
        norm (bool, str, nn.Module or callable): ``True`` selects LayerNorm;
            ``"rms"`` selects RMSNorm. A custom module or callable is deep-copied
            and must preserve the input shape. ``False`` and ``None`` are not
            supported. Default: ``True``.
        mid_proj_bias (bool): Whether the Mamba1 middle projection has a bias.
            Default: ``False``.
        out_proj_bias (bool): Whether the Mamba1 output projection has a bias.
            Default: ``False``.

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
        norm: Optional[Union[bool, str, nn.Module, Callable[[torch.Tensor], torch.Tensor]]] = True,
        mid_proj_bias: bool = False,
        out_proj_bias: bool = False,
    ) -> None:
        super().__init__()

        self.forward_mamba = Mamba1(
            embed_dim,
            hidden_size=hidden_size,
            kernel_size=kernel_size,
            num_states=num_states,
            delta_rank=delta_rank,
            batch_first=batch_first,
            mid_proj_bias=mid_proj_bias,
            out_proj_bias=out_proj_bias,
        )
        self.backward_mamba = Mamba1(
            embed_dim,
            hidden_size=hidden_size,
            kernel_size=kernel_size,
            num_states=num_states,
            delta_rank=delta_rank,
            batch_first=batch_first,
            mid_proj_bias=mid_proj_bias,
            out_proj_bias=out_proj_bias,
        )
        self.linear = nn.Linear(2 * embed_dim, embed_dim)

        if isinstance(norm, bool):
            if not norm:
                raise ValueError("norm=False is not supported")

            self.norm = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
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
        """Combine both scan directions with residuals, projection, and normalization.

        Args:
            input (torch.Tensor): Sequence of shape ``(length, batch_size, embed_dim)``,
                or ``(batch_size, length, embed_dim)`` if ``batch_first=True``.

        Returns:
            torch.Tensor: Output with the same shape as input.

        """
        x_forward = self.forward_mamba(input)

        if self.batch_first:
            dim = -2
        else:
            dim = -3

        x_backward = torch.flip(input, dims=(dim,))
        x_backward = self.backward_mamba(x_backward)
        x_backward = torch.flip(x_backward, dims=(dim,))

        x_forward = x_forward + input
        x_backward = x_backward + input
        x = torch.cat([x_forward, x_backward], dim=-1)
        x = self.linear(x)
        output = self.norm(x)

        return output
