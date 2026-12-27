import pytest
import torch

from audyn.functional import selective_scan


def _reference(
    u: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
) -> torch.Tensor:
    batch_size, timesteps, num_features = u.size()
    num_states = a.size(-1)
    hidden_state = torch.zeros(
        batch_size, num_features, num_states, device=u.device, dtype=u.dtype
    )
    outputs = []

    for timestep in range(timesteps):
        _a = a[:, timestep]
        _b = b[:, timestep]
        _c = c[:, timestep]
        _u = u[:, timestep]
        hidden_state = _a * hidden_state + _b * _u.unsqueeze(dim=-1)
        outputs.append((hidden_state * _c.unsqueeze(dim=1)).sum(-1) + _u * d)

    return torch.stack(outputs, dim=1)


def test_selective_scan_rejects_cpu_tensors() -> None:
    u = torch.ones(1, 1, 1)
    a = torch.ones(1, 1, 1, 1)

    with pytest.raises(ValueError, match="CUDA"):
        selective_scan(u, a, a, u, torch.ones(1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_selective_scan_matches_reference_and_gradients() -> None:
    torch.manual_seed(0)
    timesteps = 33
    dtype = torch.float64
    shapes = [
        (2, timesteps, 3),
        (2, timesteps, 3, 4),
        (2, timesteps, 3, 4),
        (2, timesteps, 4),
        (3,),
    ]
    inputs = [torch.randn(shape, device="cuda", dtype=dtype).requires_grad_() for shape in shapes]
    expected_inputs = [x.detach().clone().requires_grad_() for x in inputs]

    outputs = selective_scan(*inputs)
    expected = _reference(*expected_inputs)
    tolerance = 1e-11
    torch.testing.assert_close(outputs, expected, atol=tolerance, rtol=tolerance)

    probe = torch.randn_like(outputs)
    output_gradients = torch.autograd.grad(outputs, inputs, probe)
    expected_gradients = torch.autograd.grad(expected, expected_inputs, probe)

    for output_gradient, expected_gradient in zip(output_gradients, expected_gradients):
        torch.testing.assert_close(
            output_gradient, expected_gradient, atol=tolerance, rtol=tolerance
        )
