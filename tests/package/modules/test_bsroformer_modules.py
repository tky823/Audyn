import pytest
import torch

from audyn.modules.bsroformer import (
    BandSplitRoFormerBackbone,
    InterChunkRoFormer,
    IntraChunkRoFormer,
)


@pytest.mark.parametrize(
    "cls,expected",
    [
        (IntraChunkRoFormer, (6, 5, 4)),
        (InterChunkRoFormer, (10, 3, 4)),
    ],
)
def test_roformer_sequence_axis(cls: type[torch.nn.Module], expected: tuple[int, ...]) -> None:
    model = cls(4, 2, 2, 8, norm=False, dropout=0)
    observed = []
    handle = model.roformer.register_forward_pre_hook(
        lambda _, args: observed.append(args[0].size())
    )
    input = torch.randn(2, 4, 3, 5)

    try:
        with torch.no_grad():
            output = model(input)
    finally:
        handle.remove()

    assert observed == [torch.Size(expected)]
    assert output.size() == input.size()


def test_backbone_sequence_axes_and_order() -> None:
    model = BandSplitRoFormerBackbone(4, 2, 2, 8, num_blocks=2, norm=False, dropout=0)
    observed = []
    handles = []

    for index, block in enumerate(model.backbone):
        for name, path in [("time", block.temporal_block), ("band", block.band_block)]:
            handle = path.roformer.register_forward_pre_hook(
                lambda _, args, index=index, name=name: observed.append(
                    (index, name, args[0].size())
                )
            )
            handles.append(handle)

    input = torch.randn(2, 4, 3, 5, requires_grad=True)

    try:
        output = model(input)
    finally:
        for handle in handles:
            handle.remove()

    assert observed == [
        (0, "band", (10, 3, 4)),
        (0, "time", (6, 5, 4)),
        (1, "band", (10, 3, 4)),
        (1, "time", (6, 5, 4)),
    ]
    assert output.size() == input.size()

    output.square().mean().backward()

    assert torch.isfinite(input.grad).all()
