import importlib

import pytest
import torch

from audyn.functional import selective_scan
from audyn.functional.selective_scan import _selective_scan


@pytest.fixture(params=["cpu", "cuda", "cuda_fallback"])
def backend(request, monkeypatch):
    module = importlib.import_module("audyn.functional.selective_scan")

    if request.param == "cpu":
        return "cpu"

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    if request.param == "cuda_fallback":
        monkeypatch.setattr(module, "_cuda_extension", lambda: None)
    else:
        assert module._cuda_extension() is not None

    return "cuda"


def make_inputs(device: str, dtype: torch.dtype, timesteps: int = 33) -> list[torch.Tensor]:
    shapes = [
        (2, 3, timesteps),
        (2, 3, timesteps),
        (3, 4),
        (2, 4, timesteps),
        (2, 4, timesteps),
        (3,),
        (2, 3, 4),
    ]
    torch.manual_seed(0)
    inputs = [torch.randn(shape, device=device, dtype=dtype) * 0.1 for shape in shapes]
    inputs[1] = inputs[1].abs()
    inputs[2] = -inputs[2].abs()

    return [tensor.requires_grad_() for tensor in inputs]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("timesteps", [1, 31, 32, 33, 513, 1025])
def test_reference(backend, dtype, timesteps):
    inputs = make_inputs(backend, dtype, timesteps)
    actual = selective_scan(*inputs)
    expected = _selective_scan(*inputs)
    tolerance = 1e-4 if dtype == torch.float32 else 1e-10

    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference, atol=tolerance, rtol=tolerance)

    probes = [torch.randn_like(value) for value in actual]

    for value, reference in zip(
        torch.autograd.grad(actual, inputs, probes), torch.autograd.grad(expected, inputs, probes)
    ):
        torch.testing.assert_close(value, reference, atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("loss_kind", ["output", "state"])
def test_single_output_loss(backend, loss_kind):
    inputs = make_inputs(backend, torch.float64)
    actual = selective_scan(*inputs)
    expected = _selective_scan(*inputs)
    index = 0 if loss_kind == "output" else 1
    gradients = torch.autograd.grad(actual[index].sum(), inputs, allow_unused=True)
    references = torch.autograd.grad(expected[index].sum(), inputs, allow_unused=True)

    for gradient, reference, tensor in zip(gradients, references, inputs):
        if reference is None:
            reference = torch.zeros(tensor.size(), device=tensor.device, dtype=tensor.dtype)

        torch.testing.assert_close(gradient, reference)


def test_split_sequence(backend):
    inputs = make_inputs(backend, torch.float64, 65)
    whole_output, whole_state = selective_scan(*inputs)
    first_inputs = [
        tensor[..., :31] if index in (0, 1, 3, 4) else tensor
        for index, tensor in enumerate(inputs)
    ]

    first_output, first_state = selective_scan(*first_inputs)

    second_inputs = [
        tensor[..., 31:] if index in (0, 1, 3, 4) else tensor
        for index, tensor in enumerate(inputs)
    ]
    second_inputs[-1] = first_state
    second_output, second_state = selective_scan(*second_inputs)
    split_output = torch.cat((first_output, second_output), dim=-1)
    torch.testing.assert_close(split_output, whole_output)
    torch.testing.assert_close(second_state, whole_state)
    whole_grads = torch.autograd.grad(whole_output.sum() + whole_state.sum(), inputs)
    split_grads = torch.autograd.grad(split_output.sum() + second_state.sum(), inputs)

    for gradient, reference in zip(split_grads, whole_grads):
        torch.testing.assert_close(gradient, reference)


@pytest.mark.parametrize("with_initial_state", [False, True])
def test_defaults(backend, with_initial_state):
    inputs = make_inputs(backend, torch.float64)
    initial_state = inputs[-1] if with_initial_state else None
    zero_state = torch.zeros((2, 3, 4), device=backend, dtype=torch.float64)
    expected = selective_scan(
        *inputs[:5],
        torch.zeros(3, device=backend, dtype=torch.float64),
        initial_state if with_initial_state else zero_state,
    )
    for value, reference in zip(
        selective_scan(*inputs[:5], initial_state=initial_state), expected
    ):
        torch.testing.assert_close(value, reference)


def test_gradcheck():
    inputs = make_inputs("cpu", torch.float64, 2)

    assert torch.autograd.gradcheck(selective_scan, tuple(inputs))


@pytest.mark.parametrize("invalid", ["shape", "dtype", "type"])
def test_initial_state_validation(invalid):
    inputs = make_inputs("cpu", torch.float32)
    if invalid == "shape":
        inputs[-1] = torch.zeros(2, 4, 3)
    elif invalid == "dtype":
        inputs[-1] = inputs[-1].double()
    else:
        inputs[-1] = 1

    with pytest.raises((ValueError, TypeError)):
        selective_scan(*inputs)


def test_noncontiguous_state():
    inputs = make_inputs("cpu", torch.float64)
    state = inputs[-1]
    inputs[-1] = state.transpose(1, 2).contiguous().transpose(1, 2)
    actual = selective_scan(*inputs)
    expected = _selective_scan(*inputs)

    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference)


def test_cpu_extension_required(monkeypatch):
    module = importlib.import_module("audyn.functional.selective_scan")
    monkeypatch.setattr(module, "_extension", lambda: None)
    with pytest.raises(RuntimeError, match="requires the compiled"):
        selective_scan(*make_inputs("cpu", torch.float32))


@pytest.mark.parametrize("num_threads", [1, 2])
def test_cpu_dispatch(monkeypatch, num_threads):
    module = importlib.import_module("audyn.functional.selective_scan")

    def unexpected_fallback(*args):
        raise AssertionError("CPU must use the CPU extension")

    inputs = make_inputs("cpu", torch.float64)
    expected = _selective_scan(*inputs)
    monkeypatch.setattr(module, "_selective_scan", unexpected_fallback)
    monkeypatch.setattr(module, "_cuda_extension", unexpected_fallback)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(num_threads)
        actual = selective_scan(*inputs)
        for value, reference in zip(actual, expected):
            torch.testing.assert_close(value, reference)
        for value, reference in zip(
            torch.autograd.grad(sum(tensor.sum() for tensor in actual), inputs),
            torch.autograd.grad(sum(tensor.sum() for tensor in expected), inputs),
        ):
            torch.testing.assert_close(value, reference)
    finally:
        torch.set_num_threads(previous_threads)
