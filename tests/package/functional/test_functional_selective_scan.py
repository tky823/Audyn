import pytest
import torch

from audyn.functional import selective_scan
from audyn.functional.selective_scan import _selective_scan


@pytest.fixture
def cuda_extension():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    # A CUDA test must exercise the compiled kernels, rather than the fallback.
    from audyn._C import selective_scan_cuda as extension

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


@pytest.mark.parametrize("invalid", ["shape", "dtype", "contiguous", "autograd"])
def test_cpu_forward_validation(invalid):
    from audyn._C import selective_scan as extension

    inputs = [
        torch.ones(shape) for shape in [(2, 3, 5), (2, 3, 5), (3, 4), (2, 4, 5), (2, 4, 5), (3,)]
    ]
    if invalid == "shape":
        inputs[2] = torch.ones(2, 4)
    elif invalid == "dtype":
        inputs[2] = inputs[2].double()
    elif invalid == "contiguous":
        inputs[0] = inputs[0].transpose(0, 1)
    else:
        inputs[0].requires_grad_()
    with pytest.raises(RuntimeError):
        extension.forward_cpu(*inputs)


@pytest.mark.parametrize("with_skip", [False, True])
def test_cpu_backward_gradcheck(with_skip):
    torch.manual_seed(0)
    shapes = [(2, 2, 3), (2, 2, 3), (2, 2), (2, 2, 3), (2, 2, 3), (2,)]
    inputs = [
        torch.randn(shape, dtype=torch.float64).mul_(0.1).requires_grad_() for shape in shapes
    ]

    if not with_skip:
        inputs = inputs[:-1]

    assert torch.autograd.gradcheck(selective_scan, tuple(inputs))


@pytest.mark.parametrize("invalid", ["shape", "dtype", "contiguous"])
def test_cpu_backward_validation(invalid):
    from audyn._C import selective_scan as extension

    inputs = [
        torch.ones(shape) for shape in [(2, 3, 5), (2, 3, 5), (3, 4), (2, 4, 5), (2, 4, 5), (3,)]
    ]
    grad_output = torch.ones_like(inputs[0])

    if invalid == "shape":
        grad_output = grad_output[:, :, :1].contiguous()
    elif invalid == "dtype":
        grad_output = grad_output.double()
    else:
        grad_output = grad_output.transpose(0, 1)
    with pytest.raises(RuntimeError, match="grad_output"):
        extension.backward_cpu(grad_output, *inputs)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "timesteps,noncontiguous,num_threads", [(1, False, 1), (33, True, 2), (513, False, 2)]
)
def test_cpu_public_dispatch(monkeypatch, dtype, timesteps, noncontiguous, num_threads):
    import importlib

    module = importlib.import_module("audyn.functional.selective_scan")
    torch.manual_seed(0)
    shapes = [
        (2, 3, timesteps),
        (2, 3, timesteps),
        (3, 4),
        (2, 4, timesteps),
        (2, 4, timesteps),
        (3,),
    ]
    inputs = []

    for shape in shapes:
        tensor = torch.randn((*shape, 2), dtype=dtype)[..., 0] * 0.1

        if noncontiguous:
            tensor = torch.stack((tensor, tensor), dim=-1)[..., 0]
            assert not tensor.is_contiguous()

        inputs.append(tensor.requires_grad_())

    expected = _selective_scan(*inputs)
    grad_output = torch.randn((*expected.shape, 2), dtype=dtype)[..., 0]
    expected_gradients = torch.autograd.grad(expected, inputs, grad_output)

    def unexpected_fallback(*args):
        raise AssertionError("CPU must use the C++ extension")

    monkeypatch.setattr(module, "_selective_scan", unexpected_fallback)
    monkeypatch.setattr(module, "_cuda_extension", unexpected_fallback)
    original_threads = torch.get_num_threads()

    try:
        torch.set_num_threads(num_threads)
        output = selective_scan(*inputs)
        gradients = torch.autograd.grad(output, inputs, grad_output)
        tolerance = 1e-4 if dtype == torch.float32 else 1e-10

        for actual, reference in zip([output, *gradients], [expected, *expected_gradients]):
            torch.testing.assert_close(actual, reference, atol=tolerance, rtol=tolerance)
        with torch.no_grad():
            torch.testing.assert_close(
                selective_scan(*inputs), expected, atol=tolerance, rtol=tolerance
            )

    finally:
        torch.set_num_threads(original_threads)


def test_cpu_extension_required(monkeypatch):
    import importlib

    module = importlib.import_module("audyn.functional.selective_scan")
    monkeypatch.setattr(module, "_extension", lambda: None)
    inputs = [
        torch.ones(shape) for shape in [(1, 1, 1), (1, 1, 1), (1, 1), (1, 1, 1), (1, 1, 1), (1,)]
    ]

    with pytest.raises(RuntimeError, match="requires the compiled"):
        selective_scan(*inputs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_extension_fallback(monkeypatch):
    import importlib

    module = importlib.import_module("audyn.functional.selective_scan")
    monkeypatch.setattr(module, "_cuda_extension", lambda: None)
    shapes = [(1, 2, 3), (1, 2, 3), (2, 2), (1, 2, 3), (1, 2, 3), (2,)]
    inputs = [torch.randn(shape, device="cuda").mul_(0.1).requires_grad_() for shape in shapes]
    expected = _selective_scan(*inputs)
    output = selective_scan(*inputs)
    torch.testing.assert_close(output, expected)

    for gradient, reference in zip(
        torch.autograd.grad(output.sum(), inputs), torch.autograd.grad(expected.sum(), inputs)
    ):
        torch.testing.assert_close(gradient, reference)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("backend", ["cpu", "cuda", "cuda_fallback"])
def test_selective_scan_without_skip(monkeypatch, dtype, backend):
    import importlib

    module = importlib.import_module("audyn.functional.selective_scan")
    device = "cpu" if backend == "cpu" else "cuda"

    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA required")
        if backend == "cuda":
            assert module._cuda_extension() is not None
        else:
            monkeypatch.setattr(module, "_cuda_extension", lambda: None)

    torch.manual_seed(0)
    shapes = [(2, 3, 7), (2, 3, 7), (3, 4), (2, 4, 7), (2, 4, 7)]

    inputs = []

    for shape in shapes:
        inputs.append(torch.randn(shape, device=device, dtype=dtype).mul_(0.1).requires_grad_())

    expected = _selective_scan(*inputs, torch.zeros(3, device=device, dtype=dtype))
    output = selective_scan(*inputs)
    tolerance = 1e-4 if dtype == torch.float32 else 1e-10

    torch.testing.assert_close(output, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(
        selective_scan(*inputs, d=None), output, atol=tolerance, rtol=tolerance
    )
    torch.testing.assert_close(_selective_scan(*inputs), expected, atol=tolerance, rtol=tolerance)
    grad_output = torch.randn_like(output)

    for gradient, reference in zip(
        torch.autograd.grad(output, inputs, grad_output),
        torch.autograd.grad(expected, inputs, grad_output),
    ):
        torch.testing.assert_close(gradient, reference, atol=tolerance, rtol=tolerance)
