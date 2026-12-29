"""Real selective scan with an optional CUDA extension."""

from types import ModuleType
from typing import Tuple

import torch


def selective_scan(
    input: torch.Tensor,
    delta: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
) -> torch.Tensor:
    """Compute a selective recurrence with zero initial state.

    Args:
        input (torch.Tensor): Input of shape ``(batch_size, num_features, timesteps)``.
        delta (torch.Tensor): Transformed step size of shape
            ``(batch_size, num_features, timesteps)``.
        a (torch.Tensor): State coefficient of shape ``(num_features, num_states)``.
        b (torch.Tensor): Input coefficient of shape ``(batch_size, num_states, timesteps)``.
        c (torch.Tensor): Output coefficient of shape ``(batch_size, num_states, timesteps)``.
        d (torch.Tensor): Skip coefficient of shape ``(num_features,)``.

    Returns:
        torch.Tensor: Output of shape ``(batch_size, num_features, timesteps)``.

    All inputs must share a device and have float32 or float64 dtype. No softplus
    is applied to ``delta``. Coefficients ``b`` and ``c`` are shared over features.
    On CUDA, ``num_features`` must not exceed the device's grid.y limit.
    """
    tensors = (input, delta, a, b, c, d)

    if not all(isinstance(x, torch.Tensor) for x in tensors):
        raise TypeError("all inputs must be torch.Tensor objects")

    if any(x.device != input.device for x in tensors):
        raise ValueError("all inputs must be on the same device")

    if input.dtype not in (torch.float32, torch.float64) or any(
        x.dtype != input.dtype for x in tensors
    ):
        raise ValueError("all inputs must have the same float32 or float64 dtype")

    if (input.dim(), delta.dim(), a.dim(), b.dim(), c.dim(), d.dim()) != (3, 3, 2, 3, 3, 1):
        raise ValueError(
            "expected input,delta=(batch_size,num_features,time), a=(num_features,num_states), "
            "b,c=(batch_size,num_states,timesteps), d=(num_features,)"
        )

    batch_size, num_features, timesteps = input.size()
    num_states = a.size(1)

    if min(batch_size, num_features, timesteps, num_states) < 1:
        raise ValueError("all dimensions must be positive")

    if (
        delta.size() != input.size()
        or a.size() != (num_features, num_states)
        or b.size() != (batch_size, num_states, timesteps)
        or c.size() != b.size()
        or d.size() != (num_features,)
    ):
        raise ValueError("incompatible selective scan shapes")

    if input.is_cuda and _extension() is not None:  # pragma: no cover
        return _SelectiveScan.apply(*(x.contiguous() for x in tensors))

    return _selective_scan(input, delta, a, b, c, d)


class _SelectiveScan(torch.autograd.Function):  # pragma: no cover
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        delta: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
    ) -> torch.Tensor:
        extension = _extension()

        assert extension is not None

        output, last_states = extension.forward(input, delta, a, b, c, d)
        ctx.save_for_backward(input, delta, a, b, c, d, last_states)

        return output

    @staticmethod
    def backward(
        ctx, grad_output
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        extension = _extension()

        assert extension is not None

        (
            grad_input,
            grad_delta,
            grad_a,
            grad_b,
            grad_c,
            grad_d,
        ) = extension.backward(grad_output.contiguous(), *ctx.saved_tensors)

        return (
            grad_input,
            grad_delta,
            grad_a,
            grad_b,
            grad_c,
            grad_d,
        )


def _extension() -> ModuleType | None:  # pragma: no cover
    try:
        from audyn._C import selective_scan
    except ImportError:
        return None

    return selective_scan


def _selective_scan(
    input: torch.Tensor,
    delta: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
) -> torch.Tensor:
    """Compute a selective recurrence with zero initial state using Python.

    Args:
        input (torch.Tensor): Input of shape ``(batch_size, num_features, timesteps)``.
        delta (torch.Tensor): Transformed step size of shape
            ``(batch_size, num_features, timesteps)``.
        a (torch.Tensor): State coefficient of shape ``(num_features, num_states)``.
        b (torch.Tensor): Input coefficient of shape ``(batch_size, num_states, timesteps)``.
        c (torch.Tensor): Output coefficient of shape ``(batch_size, num_states, timesteps)``.
        d (torch.Tensor): Skip coefficient of shape ``(num_features,)``.

    Returns:
        torch.Tensor: Output of shape ``(batch_size, num_features, timesteps)``.

    """
    factory_kwargs = {
        "device": input.device,
        "dtype": input.dtype,
    }

    batch_size, num_features, timesteps = input.size()
    num_states = a.size(1)

    hidden_state = torch.zeros((batch_size, num_features, num_states), **factory_kwargs)
    output = []

    for timestep in range(timesteps):
        step = delta[:, :, timestep]
        _input = input[:, :, timestep]
        _a = torch.exp(step.unsqueeze(dim=-1) * a)
        _b = b[:, :, timestep]
        _c = c[:, :, timestep]
        _drive = d * _input
        _input = step * _input
        _b = _input.unsqueeze(dim=-1) * _b.unsqueeze(dim=1)
        hidden_state = _a * hidden_state + _b
        _c = hidden_state * _c.unsqueeze(dim=1)

        output.append(_c.sum(dim=-1) + _drive)

    output = torch.stack(output, dim=-1)

    return output
