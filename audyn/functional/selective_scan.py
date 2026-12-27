"""Selective scan with the optional CUDA extension."""

from types import ModuleType

import torch


def selective_scan(
    u: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
) -> torch.Tensor:
    """Compute the discrete selective scan with zero initial hidden state.

    Args:
        u: Input with shape ``(batch_size, timesteps, num_features)``.
        a: Discrete recurrence coefficient with shape
            ``(batch_size, timesteps, num_features, num_states)``.
        b: Input coefficient with the same shape as ``a``.
        c: Output coefficient with shape ``(batch_size, timesteps, num_states)``.
        d: Skip coefficient with shape ``(num_features,)``.

    Returns:
        Output with shape ``(batch_size, timesteps, num_features)``. All inputs must be
        on the same device with dtype float32 or float64.
    """
    tensors = (u, a, b, c, d)

    if not all(isinstance(x, torch.Tensor) for x in tensors):
        raise TypeError("all inputs must be torch.Tensor objects")

    if any(x.device != u.device for x in tensors):
        raise ValueError("all inputs must be on the same device")

    if u.dtype not in (torch.float32, torch.float64) or any(x.dtype != u.dtype for x in tensors):
        raise ValueError("all inputs must have the same float32 or float64 dtype")

    if u.dim() != 3 or a.dim() != 4 or b.size() != a.size():
        raise ValueError(
            "expected u=(batch_size,timesteps,num_features) and "
            "a=b=(batch_size,timesteps,num_features,num_states)"
        )

    batch_size, timesteps, num_features = u.size()
    num_states = a.size(-1)

    if min(batch_size, timesteps, num_features, num_states) < 1 or a.size()[:3] != u.size():
        raise ValueError("a and b must match u and all dimensions must be positive")

    if c.size() != (batch_size, timesteps, num_states) or d.size() != (num_features,):
        raise ValueError("expected c=(batch_size,timesteps,num_states) and d=(num_features,)")

    drive = b * u.unsqueeze(-1)

    if u.is_cuda and _extension() is not None:
        hidden_state = _ScanState.apply(a, drive)
    else:
        hidden_state = _scan_state_cpu(a, drive)

    return torch.sum(hidden_state * c.unsqueeze(2), dim=-1) + u * d


class _ScanState(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx, input: torch.Tensor, drive: torch.Tensor
    ) -> torch.Tensor:
        input = input.contiguous()
        drive = drive.contiguous()
        extension = _extension()

        assert extension is not None

        hidden_state = extension.forward(input, drive)
        ctx.save_for_backward(input, hidden_state)

        return hidden_state

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad_hidden_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input, hidden_state = ctx.saved_tensors
        extension = _extension()

        assert extension is not None

        grad_input, grad_drive = extension.backward(
            grad_hidden_state.contiguous(), input, hidden_state
        )

        return grad_input, grad_drive


def _extension() -> ModuleType | None:
    try:
        from audyn._C import selective_scan
    except ImportError:
        return None

    return selective_scan


def _scan_state_cpu(input: torch.Tensor, drive: torch.Tensor) -> torch.Tensor:
    hidden_state = torch.zeros_like(input[:, 0])
    states = []

    for timestep in range(input.size(1)):
        hidden_state = input[:, timestep] * hidden_state + drive[:, timestep]
        states.append(hidden_state)

    return torch.stack(states, dim=1)
