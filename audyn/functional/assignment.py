import os
from types import ModuleType

import torch
from packaging import version

IS_TORCH_GE_2_4 = version.parse(torch.__version__) >= version.parse("2.4")

__all__ = [
    "optimal_assignment",
]


@torch.no_grad()
def optimal_assignment(cost: torch.Tensor) -> torch.LongTensor:
    """Find minimum-cost assignment for square cost matrices.

    Args:
        cost (torch.Tensor): Cost matrix of shape (num_rows, num_rows) or cost matrices
            of shape (batch_size, num_rows, num_rows). Supported dtypes are ``torch.float16``,
            ``torch.bfloat16``, ``torch.float32``, and ``torch.float64``.

    Returns:
        torch.LongTensor: Column index for each row of shape (num_rows,) or
            (batch_size, num_rows). The output is on the same device as ``cost``.

    .. note::

        Assignment is always computed on CPU. Float16 and bfloat16 inputs are
        converted to float32 for computation.

    """
    if cost.dim() not in [2, 3]:
        raise ValueError("cost must be a 2- or 3-dimensional tensor.")

    if cost.size(-2) != cost.size(-1):
        raise ValueError("cost must contain square matrices.")

    if cost.dtype not in [torch.float16, torch.bfloat16, torch.float32, torch.float64]:
        raise ValueError("cost must have float16, bfloat16, float32, or float64 dtype.")

    is_batched = cost.dim() == 3
    device = cost.device

    if cost.dtype in [torch.float16, torch.bfloat16]:
        cost = cost.to(device="cpu", dtype=torch.float32)
    else:
        cost = cost.cpu()

    if not is_batched:
        cost = cost.unsqueeze(dim=0)

    cost = cost.contiguous()
    hungarian = _load_hungarian()

    if IS_TORCH_GE_2_4:
        _hungarian = torch.ops.audyn.hungarian.default
    else:
        _hungarian = hungarian.hungarian

    assignment = _hungarian(cost)

    if not is_batched:
        assignment = assignment.squeeze(dim=0)

    assignment = assignment.to(device)

    return assignment


def _load_hungarian() -> ModuleType:
    try:
        from .._C import hungarian
    except ImportError:
        from os.path import dirname

        from torch.utils.cpp_extension import load

        source_dir = os.path.join((dirname(dirname(dirname(os.path.abspath(__file__))))), "csrc")

        if IS_TORCH_GE_2_4:
            source_name = "hungarian_torch_2_4.cpp"
        else:
            source_name = "hungarian.cpp"

        return load(name="audyn._C.hungarian", sources=[os.path.join(source_dir, source_name)])

    return hungarian
