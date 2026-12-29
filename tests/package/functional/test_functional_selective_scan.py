import pytest
import torch

from audyn.functional import selective_scan
from audyn.functional.selective_scan import _selective_scan


@pytest.fixture
def cuda_extension():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    # A CUDA test must exercise the compiled kernels, rather than the fallback.
    from audyn._C import selective_scan as extension

    return extension


@pytest.mark.parametrize("timesteps", [1, 31, 32, 33, 512, 513, 1024, 1025])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_selective_scan_matches_reference_and_gradients(cuda_extension, timesteps, dtype):
    device = "cuda"
    torch.manual_seed(0)
    batch_size, num_features, num_states = 2, 3, 4
    shapes = [
        (batch_size, num_features, timesteps),
        (batch_size, num_features, timesteps),
        (num_features, num_states),
        (batch_size, num_states, timesteps),
        (batch_size, num_states, timesteps),
        (num_features,),
    ]
    inputs = [torch.randn(shape, device=device, dtype=dtype).requires_grad_() for shape in shapes]

    # Keep the recurrence numerically well conditioned at chunk boundaries.
    with torch.no_grad():
        inputs[2].mul_(0.1).sub_(0.5)
        inputs[1].mul_(0.1)

    expected_inputs = [x.detach().clone().requires_grad_() for x in inputs]
    output = selective_scan(*inputs)
    expected = _selective_scan(*expected_inputs)
    tolerance = 1e-4 if dtype == torch.float32 else 1e-10

    torch.testing.assert_close(output, expected, atol=tolerance, rtol=tolerance)

    probe = torch.randn_like(output)
    gradients = torch.autograd.grad(output, inputs, probe)
    expected_gradients = torch.autograd.grad(expected, expected_inputs, probe)

    for gradient, expected_gradient in zip(gradients, expected_gradients):
        torch.testing.assert_close(gradient, expected_gradient, atol=tolerance, rtol=tolerance)


def test_selective_scan_cuda_feature_limit(cuda_extension):
    num_features = 65536
    input = torch.ones(1, num_features, 1, device="cuda")
    a = torch.zeros(num_features, 1, device="cuda")
    b = torch.ones(1, 1, 1, device="cuda")
    d = torch.zeros(num_features, device="cuda")

    try:
        output, _ = cuda_extension.forward(input, input, a, b, b, d)
    except RuntimeError as e:
        # Devices with a larger grid.y limit may accept this shape.
        message = str(e)

        assert "(device grid.y limit)" in message

        limit = int(message.split("num_features must be at most ")[1].split()[0])

        assert limit < num_features
    else:
        torch.testing.assert_close(output, input)
