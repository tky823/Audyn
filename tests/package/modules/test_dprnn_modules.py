import pytest
import torch

from audyn.modules.dprnn import InterChunkRNN, IntraChunkRNN


@pytest.mark.parametrize("cls,expected", [(IntraChunkRNN, (6, 5, 4)), (InterChunkRNN, (10, 3, 4))])
def test_chunk_sequence_axis(cls: type[torch.nn.Module], expected: tuple[int, ...]) -> None:
    model = cls(4, 6, norm=False)
    observed = []
    handle = model.rnn.register_forward_pre_hook(lambda _, args: observed.append(args[0].size()))
    input = torch.randn(2, 4, 3, 5)

    try:
        with torch.no_grad():
            output = model(input)
    finally:
        handle.remove()

    assert observed == [torch.Size(expected)]
    assert output.size() == input.size()
