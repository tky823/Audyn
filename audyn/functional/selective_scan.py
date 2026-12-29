"""Real selective scan with an optional CUDA extension."""

from types import ModuleType
from typing import Tuple

import torch


def selective_scan(
    u: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    delta: torch.Tensor,
) -> torch.Tensor:
    """Compute a selective recurrence with zero initial state.

    Args:
        u (torch.Tensor): Input of shape ``(batch_size, num_features, timesteps)``.
        a (torch.Tensor): State coefficient of shape ``(num_features, num_states)``.
        b (torch.Tensor): Input coefficient of shape ``(batch_size, num_states, timesteps)``.
        c (torch.Tensor): Output coefficient of shape ``(batch_size, num_states, timesteps)``.
        d (torch.Tensor): Skip coefficient of shape ``(num_features,)``.
        delta (torch.Tensor): Transformed step size of shape
            ``(batch_size, num_features, timesteps)``.

    Returns:
        torch.Tensor: Output of shape ``(batch_size, num_features, timesteps)``.

    All inputs must share a device and have float32 or float64 dtype. No softplus
    is applied to ``delta``. Coefficients ``b`` and ``c`` are shared over features.
    On CUDA, ``num_features`` must not exceed the device's grid.y limit.
    """
    tensors = (u, a, b, c, d, delta)

    if not all(isinstance(x, torch.Tensor) for x in tensors):
        raise TypeError("all inputs must be torch.Tensor objects")

    if any(x.device != u.device for x in tensors):
        raise ValueError("all inputs must be on the same device")

    if u.dtype not in (torch.float32, torch.float64) or any(x.dtype != u.dtype for x in tensors):
        raise ValueError("all inputs must have the same float32 or float64 dtype")

    if (u.dim(), a.dim(), b.dim(), c.dim(), d.dim(), delta.dim()) != (3, 2, 3, 3, 1, 3):
        raise ValueError(
            "expected u,delta=(batch_size,num_features,time), a=(num_features,num_states), "
            "b,c=(batch_size,num_states,timesteps), d=(num_features,)"
        )

    batch_size, num_features, timesteps = u.size()
    num_states = a.size(1)

    if min(batch_size, num_features, timesteps, num_states) < 1:
        raise ValueError("all dimensions must be positive")

    if (
        delta.size() != u.size()
        or a.size() != (num_features, num_states)
        or b.size() != (batch_size, num_states, timesteps)
        or c.size() != b.size()
        or d.size() != (num_features,)
    ):
        raise ValueError("incompatible selective scan shapes")

    if u.is_cuda and _extension() is not None:
        return _SelectiveScan.apply(*(x.contiguous() for x in tensors))

    return _selective_scan(u, a, b, c, d, delta)


class _SelectiveScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        u: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
        delta: torch.Tensor,
    ) -> torch.Tensor:
        extension = _extension()

        assert extension is not None

        output, last_states = extension.forward(u, a, b, c, d, delta)
        ctx.save_for_backward(u, a, b, c, d, delta, last_states)

        return output

    @staticmethod
    def backward(
        ctx, grad_output
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        extension = _extension()

        assert extension is not None

        (
            grad_u,
            grad_a,
            grad_b,
            grad_c,
            grad_d,
            grad_delta,
        ) = extension.backward(grad_output.contiguous(), *ctx.saved_tensors)

        return (
            grad_u,
            grad_a,
            grad_b,
            grad_c,
            grad_d,
            grad_delta,
        )


def _extension() -> ModuleType | None:
    try:
        from audyn._C import selective_scan
    except ImportError:
        return None

    return selective_scan


def _selective_scan(
    u: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    delta: torch.Tensor,
) -> torch.Tensor:
    """Compute a selective recurrence with zero initial state using Python.

    Args:
        u (torch.Tensor): Input of shape ``(batch_size, num_features, timesteps)``.
        a (torch.Tensor): State coefficient of shape ``(num_features, num_states)``.
        b (torch.Tensor): Input coefficient of shape ``(batch_size, num_states, timesteps)``.
        c (torch.Tensor): Output coefficient of shape ``(batch_size, num_states, timesteps)``.
        d (torch.Tensor): Skip coefficient of shape ``(num_features,)``.
        delta (torch.Tensor): Transformed step size of shape
            ``(batch_size, num_features, timesteps)``.

    Returns:
        torch.Tensor: Output of shape ``(batch_size, num_features, timesteps)``.

    """
    factory_kwargs = {
        "device": u.device,
        "dtype": u.dtype,
    }

    batch_size, num_features, timesteps = u.size()
    num_states = a.size(1)

    hidden_state = torch.zeros((batch_size, num_features, num_states), **factory_kwargs)
    output = []

    for timestep in range(timesteps):
        step = delta[:, :, timestep]
        _u = u[:, :, timestep]
        _a = torch.exp(step.unsqueeze(dim=-1) * a)
        _b = b[:, :, timestep]
        _c = c[:, :, timestep]
        _drive = d * _u
        _u = step * _u
        _b = _u.unsqueeze(dim=-1) * _b.unsqueeze(dim=1)
        hidden_state = _a * hidden_state + _b
        _c = hidden_state * _c.unsqueeze(dim=1)

        output.append(_c.sum(dim=-1) + _drive)

    output = torch.stack(output, dim=-1)

    return output
