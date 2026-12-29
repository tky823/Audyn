from typing import Callable

import pytest
import torch
import torch.nn as nn

from audyn.modules.voice_isolator import (
    BiMamba1,
    DPBiMamba1Block,
    InterChunkBiMamba1,
    IntraChunkBiMamba1,
)


@pytest.mark.parametrize("batch_first", [False, True])
@pytest.mark.parametrize("norm", [True, "rms", nn.LayerNorm(4), torch.tanh])
def test_bimamba1_shape_and_gradients(
    batch_first: bool, norm: bool | str | torch.nn.Module | Callable[[torch.Tensor], torch.Tensor]
) -> None:
    model = BiMamba1(
        4,
        hidden_size=6,
        num_states=2,
        norm=norm,
        batch_first=batch_first,
        mid_proj_bias=True,
        out_proj_bias=True,
    )
    input = torch.randn((2, 5, 4) if batch_first else (5, 2, 4), requires_grad=True)
    output = model(input)

    assert output.size() == input.size()

    output.square().mean().backward()

    for tensor in [input, *model.parameters()]:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()

    if isinstance(norm, nn.Module):
        assert model.norm is not norm
        assert model.norm.weight is not norm.weight


@pytest.mark.parametrize("batch_first", [False, True])
def test_bimamba1_directional_residuals(batch_first: bool) -> None:
    model = BiMamba1(4, num_states=2, norm=nn.Identity(), batch_first=batch_first)

    assert model.forward_mamba.reverse is False
    assert model.backward_mamba.reverse is True
    assert model.forward_mamba.in_proj_weight is not model.backward_mamba.in_proj_weight

    with torch.no_grad():
        model.forward_mamba.out_proj.weight.zero_()
        model.backward_mamba.out_proj.weight.zero_()
        model.linear.weight.copy_(torch.cat((torch.eye(4), 2 * torch.eye(4)), dim=1))
        model.linear.bias.zero_()

    input = torch.randn((2, 5, 4) if batch_first else (5, 2, 4))

    torch.testing.assert_close(model(input), 3 * input)


def test_bimamba1_batch_layout_equivalence() -> None:
    sequence_first = BiMamba1(4, num_states=2)
    batch_first = BiMamba1(4, num_states=2, batch_first=True)
    batch_first.load_state_dict(sequence_first.state_dict())
    input = torch.randn(5, 2, 4)

    torch.testing.assert_close(
        sequence_first(input), batch_first(input.transpose(0, 1)).transpose(0, 1)
    )


@pytest.mark.parametrize(
    "cls", [BiMamba1, IntraChunkBiMamba1, InterChunkBiMamba1, DPBiMamba1Block]
)
@pytest.mark.parametrize("norm", [False, None, "layer", 1])
def test_rejects_unsupported_normalization(
    cls: type[torch.nn.Module], norm: bool | str | int | None
) -> None:
    with pytest.raises(ValueError):
        cls(4, norm=norm)


@pytest.mark.parametrize("cls,axis", [(IntraChunkBiMamba1, -1), (InterChunkBiMamba1, -2)])
def test_chunk_paths_match_independent_sequences(cls: type[torch.nn.Module], axis: int) -> None:
    torch.manual_seed(0)
    model = cls(4, hidden_size=6, num_states=2)
    reference = BiMamba1(4, hidden_size=6, num_states=2, batch_first=True)
    reference.load_state_dict(model.state_dict())
    input = torch.randn(2, 4, 3, 5, requires_grad=True)
    expected = torch.empty_like(input)

    if axis == -1:
        for index in range(input.size(2)):
            sequence = input[:, :, index, :].transpose(1, 2)
            expected[:, :, index, :] = reference(sequence).transpose(1, 2) + input[:, :, index, :]
    else:
        for index in range(input.size(3)):
            sequence = input[:, :, :, index].transpose(1, 2)
            expected[:, :, :, index] = reference(sequence).transpose(1, 2) + input[:, :, :, index]

    output = model(input)

    torch.testing.assert_close(output, expected)

    probe = torch.randn_like(input)
    grad = torch.autograd.grad(output, input, probe, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, input, probe)[0]

    torch.testing.assert_close(grad, expected_grad)


@pytest.mark.parametrize("norm", [True, "rms"])
@pytest.mark.parametrize("shape", [(2, 4, 3, 5), (1, 4, 1, 3), (1, 4, 3, 1)])
def test_dual_path_shape_gradients_and_order(
    norm: bool | str | torch.nn.Module | Callable[[torch.Tensor], torch.Tensor],
    shape: tuple[int, ...],
) -> None:
    model = DPBiMamba1Block(4, hidden_size=6, num_states=2, norm=norm)
    observed = []
    handles = []

    for path in [model.temporal_block.forward_mamba, model.band_block.forward_mamba]:
        handle = path.register_forward_pre_hook(lambda _, args: observed.append(args[0].size()))
        handles.append(handle)

    input = torch.randn(shape, requires_grad=True)

    try:
        output = model(input)
    finally:
        for handle in handles:
            handle.remove()

    batch_size, channels, bands, frames = shape

    assert observed == [
        torch.Size((batch_size * bands, frames, channels)),
        torch.Size((batch_size * frames, bands, channels)),
    ]
    assert output.size() == input.size()

    output.square().mean().backward()

    for tensor in [input, *model.parameters()]:
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
