from typing import Callable

import pytest
import torch
import torch.nn as nn

from audyn.modules.mamba import Mamba1, Mamba1Layer


@pytest.mark.parametrize(
    "batch_first,reverse,kernel_size,length",
    [(False, False, 4, 5), (True, True, (3,), 5), (True, False, 1, 1)],
)
def test_mamba1_shape_and_gradients(
    batch_first: bool, reverse: bool, kernel_size: int | tuple[int], length: int
) -> None:
    torch.manual_seed(0)
    model = Mamba1(
        4,
        hidden_size=6,
        num_states=2,
        kernel_size=kernel_size,
        batch_first=batch_first,
        reverse=reverse,
        mid_proj_bias=True,
        out_proj_bias=True,
    )
    shape = (2, length, 4) if batch_first else (length, 2, 4)
    input = torch.randn(shape, requires_grad=True)
    output = model(input)

    assert output.size() == input.size()

    output.square().mean().backward()

    for tensor in [input, *model.parameters()]:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()


@pytest.mark.parametrize("cls", [Mamba1, Mamba1Layer])
def test_batch_layout_equivalence(cls: type[torch.nn.Module]) -> None:
    torch.manual_seed(0)
    sequence_first = cls(4, num_states=2)
    batch_first = cls(4, num_states=2, batch_first=True)
    batch_first.load_state_dict(sequence_first.state_dict())
    input = torch.randn(5, 2, 4)

    torch.testing.assert_close(
        sequence_first(input), batch_first(input.transpose(0, 1)).transpose(0, 1)
    )


def test_reverse_scan_equivalence() -> None:
    torch.manual_seed(0)
    forward = Mamba1(4, num_states=2, batch_first=True)
    backward = Mamba1(4, num_states=2, batch_first=True, reverse=True)
    backward.load_state_dict(forward.state_dict())
    input = torch.randn(2, 5, 4)
    expected = forward(input.flip(dims=(1,)))
    expected = expected.flip(dims=(1,))

    torch.testing.assert_close(backward(input), expected)


@pytest.mark.parametrize("reverse", [False, True])
def test_mamba1_causality(reverse: bool) -> None:
    torch.manual_seed(0)
    model = Mamba1(4, num_states=2, batch_first=True, reverse=reverse)
    input = torch.randn(2, 6, 4)
    changed = input.clone()

    if reverse:
        changed[:, :3] += torch.randn_like(changed[:, :3])
        unaffected = slice(3, None)
    else:
        changed[:, 3:] += torch.randn_like(changed[:, 3:])
        unaffected = slice(None, 3)

    torch.testing.assert_close(model(input)[:, unaffected], model(changed)[:, unaffected])


def test_mamba1_defaults_and_initialization() -> None:
    model = Mamba1(17, num_states=3)
    assert model.hidden_size == 34
    assert model.delta_rank == 2
    assert model.mid_proj.bias is None
    assert model.out_proj.bias is None

    torch.testing.assert_close(model.log_decay.exp(), torch.arange(1, 4).float().expand(34, -1))
    torch.testing.assert_close(model.skip_weight, torch.ones(34))


@pytest.mark.parametrize("norm", [True, "rms", nn.LayerNorm(4), torch.tanh])
def test_mamba1_layer_normalization_and_residual(
    norm: bool | str | torch.nn.Module | Callable[[torch.Tensor], torch.Tensor],
) -> None:
    model = Mamba1Layer(4, num_states=2, norm=norm, batch_first=True)
    input = torch.randn(2, 5, 4, requires_grad=True)

    if isinstance(norm, nn.Module):
        assert model.norm is not norm
        assert model.norm.weight is not norm.weight

    if norm is True or norm == "rms":
        torch.testing.assert_close(
            model.norm(input), input * torch.rsqrt(input.square().mean(-1, keepdim=True) + 1e-5)
        )
    # Zeroing the branch must leave the residual exactly unchanged.
    with torch.no_grad():
        model.mamba.out_proj.weight.zero_()

    output = model(input)

    torch.testing.assert_close(output, input)

    output.sum().backward()

    torch.testing.assert_close(input.grad, torch.ones_like(input))


@pytest.mark.parametrize("norm", [False, None, "layer", 1])
def test_mamba1_layer_rejects_unsupported_normalization(norm: bool | str | int | None) -> None:
    with pytest.raises(ValueError):
        Mamba1Layer(4, norm=norm)
