"""Real selective scan with CPU and CUDA extensions."""

from types import ModuleType
from typing import Tuple

import torch


def selective_scan(
    input: torch.Tensor,
    delta: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute a selective recurrence with an optional initial state.

    Args:
        input (torch.Tensor): Input of shape ``(batch_size, num_features, timesteps)``.
        delta (torch.Tensor): Transformed step size of shape
            ``(batch_size, num_features, timesteps)``.
        a (torch.Tensor): State coefficient of shape ``(num_features, num_states)``.
        b (torch.Tensor): Input coefficient of shape ``(batch_size, num_states, timesteps)``.
        c (torch.Tensor): Output coefficient of shape ``(batch_size, num_states, timesteps)``.
        d (torch.Tensor, optional): Skip coefficient of shape ``(num_features,)``.
            If ``None``, omit the skip connection. Default: ``None``.
        initial_state (torch.Tensor, optional): State of shape
            ``(batch_size, num_features, num_states)``. Defaults to zeros.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Output sequence and final state of shape
            ``(batch_size, num_features, num_states)``.

    All inputs must share a device and have float32 or float64 dtype. No softplus
    is applied to ``delta``. Coefficients ``b`` and ``c`` are shared over features.
    CPU inputs require the compiled CPU extension. CUDA inputs use the PyTorch
    implementation when the CUDA extension is unavailable. Compiled backward
    supports first-order gradients only. On CUDA, ``num_features`` must not
    exceed the device's grid.y limit.
    """
    if d is None:
        tensors = (input, delta, a, b, c)
    else:
        tensors = (input, delta, a, b, c, d)

    if not all(isinstance(x, torch.Tensor) for x in tensors):
        raise TypeError("all inputs must be torch.Tensor objects")

    if any(x.device != input.device for x in tensors):
        raise ValueError("all inputs must be on the same device")

    if input.dtype not in (torch.float32, torch.float64) or any(
        x.dtype != input.dtype for x in tensors
    ):
        raise ValueError("all inputs must have the same float32 or float64 dtype")

    if (input.dim(), delta.dim(), a.dim(), b.dim(), c.dim()) != (3, 3, 2, 3, 3):
        raise ValueError(
            "expected input,delta=(batch_size,num_features,time), a=(num_features,num_states), "
            "b,c=(batch_size,num_states,timesteps)"
        )

    if d is not None and d.dim() != 1:
        raise ValueError("expected d=(num_features,)")

    batch_size, num_features, timesteps = input.size()
    num_states = a.size(1)

    if min(batch_size, num_features, timesteps, num_states) < 1:
        raise ValueError("all dimensions must be positive")

    if (
        delta.size() != input.size()
        or a.size() != (num_features, num_states)
        or b.size() != (batch_size, num_states, timesteps)
        or c.size() != b.size()
    ):
        raise ValueError("incompatible selective scan shapes")

    if d is not None and d.size() != (num_features,):
        raise ValueError("incompatible selective scan shapes")

    if d is None:
        d = torch.zeros(num_features, device=input.device, dtype=input.dtype)

    if initial_state is None:
        initial_state = torch.zeros(
            (batch_size, num_features, num_states), device=input.device, dtype=input.dtype
        )

    if not isinstance(initial_state, torch.Tensor):
        raise TypeError("initial_state must be a torch.Tensor")

    if (
        initial_state.size() != (batch_size, num_features, num_states)
        or initial_state.device != input.device
        or initial_state.dtype != input.dtype
    ):
        raise ValueError(
            "initial_state must match input device, dtype and "
            "(batch_size, num_features, num_states)"
        )

    tensors = (input, delta, a, b, c, d, initial_state)

    if input.device.type == "cpu":
        if _extension() is None:
            raise RuntimeError(
                "CPU selective_scan requires the compiled audyn._C.selective_scan extension"
            )

        return _SelectiveScan.apply(*(tensor.contiguous() for tensor in tensors))

    if input.is_cuda:
        extension = _cuda_extension()

        if extension is None:
            return _selective_scan(input, delta, a, b, c, d, initial_state)
        else:
            return _SelectiveScan.apply(*(tensor.contiguous() for tensor in tensors))

    raise NotImplementedError("selective_scan supports CPU and CUDA devices")


class _SelectiveScan(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input: torch.Tensor,
        delta: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor,
        initial_state: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx.is_cpu = input.device.type == "cpu"
        extension = _extension() if ctx.is_cpu else _cuda_extension()

        assert extension is not None

        if ctx.is_cpu:
            output, last_state = extension.forward_cpu(input, delta, a, b, c, d, initial_state)
            ctx.save_for_backward(input, delta, a, b, c, d, initial_state)
        else:  # pragma: no cover
            output, last_state, last_states = extension.forward(
                input, delta, a, b, c, d, initial_state
            )
            ctx.save_for_backward(input, delta, a, b, c, d, initial_state, last_states)

        return output, last_state

    @staticmethod
    def backward(
        ctx, grad_output, grad_last_state
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        extension = _extension() if ctx.is_cpu else _cuda_extension()

        assert extension is not None

        backward = extension.backward_cpu if ctx.is_cpu else extension.backward

        (
            grad_input,
            grad_delta,
            grad_a,
            grad_b,
            grad_c,
            grad_d,
            grad_initial_state,
        ) = backward(grad_output.contiguous(), grad_last_state.contiguous(), *ctx.saved_tensors)

        return (
            grad_input,
            grad_delta,
            grad_a,
            grad_b,
            grad_c,
            grad_d,
            grad_initial_state,
        )


def _extension() -> ModuleType | None:  # pragma: no cover
    try:
        from audyn._C import selective_scan
    except ImportError:
        return None

    return selective_scan


def _cuda_extension() -> ModuleType | None:  # pragma: no cover
    try:
        from audyn._C import selective_scan_cuda
    except ImportError:
        return None

    return selective_scan_cuda


def _selective_scan(
    input: torch.Tensor,
    delta: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute a selective recurrence with an optional initial state using Python.

    Args:
        input (torch.Tensor): Input of shape ``(batch_size, num_features, timesteps)``.
        delta (torch.Tensor): Transformed step size of shape
            ``(batch_size, num_features, timesteps)``.
        a (torch.Tensor): State coefficient of shape ``(num_features, num_states)``.
        b (torch.Tensor): Input coefficient of shape ``(batch_size, num_states, timesteps)``.
        c (torch.Tensor): Output coefficient of shape ``(batch_size, num_states, timesteps)``.
        d (torch.Tensor, optional): Skip coefficient of shape ``(num_features,)``.
            If ``None``, omit the skip connection. Default: ``None``.
        initial_state (torch.Tensor, optional): State of shape
            ``(batch_size, num_features, num_states)``. Defaults to zeros.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Output sequence and final state of shape
            ``(batch_size, num_features, num_states)``.

    """
    factory_kwargs = {
        "device": input.device,
        "dtype": input.dtype,
    }

    batch_size, num_features, timesteps = input.size()
    num_states = a.size(1)

    hidden_state = initial_state

    if hidden_state is None:
        hidden_state = torch.zeros((batch_size, num_features, num_states), **factory_kwargs)

    output = []

    for timestep in range(timesteps):
        _delta = delta[:, :, timestep]
        _input = input[:, :, timestep]
        _a = torch.exp(_delta.unsqueeze(dim=-1) * a)
        _b = b[:, :, timestep]
        _c = c[:, :, timestep]
        _drive = d * _input if d is not None else 0
        _input = _delta * _input
        _b = _input.unsqueeze(dim=-1) * _b.unsqueeze(dim=1)
        hidden_state = _a * hidden_state + _b
        _c = hidden_state * _c.unsqueeze(dim=1)

        output.append(_c.sum(dim=-1) + _drive)

    output = torch.stack(output, dim=-1)

    return output, hidden_state
