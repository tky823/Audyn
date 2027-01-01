import warnings

import torch


def allclose(
    input: torch.Tensor,
    other: torch.Tensor,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    equal_nan: bool = False,
) -> None:
    """Wrapper of torch.testing.assert_close.

    Raises:
        AssertionError: When the tensors are not close.

    """
    warnings.warn(
        "allclose is deprecated. Use torch.testing.assert_close directly instead.",
        FutureWarning,
        stacklevel=2,
    )
    torch.testing.assert_close(input, other, rtol=rtol, atol=atol, equal_nan=equal_nan)
