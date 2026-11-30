from typing import Optional

import torch.nn as nn

from ...models.muq import MuQ
from ...transforms.muq import (
    MuQMelSpectrogram,
)

__all__ = [
    "muq_melspectrogram",
    "muq",
]


def muq_melspectrogram(
    dataset: str = "msd",
) -> MuQMelSpectrogram:
    """Build MuQMelSpectrogram.

    Args:
        dataset (str): Dataset in pretraining.

    Returns:
        MuQMelSpectrogram: MelSpectrogramTransform.

    """
    transform = MuQMelSpectrogram.build_from_pretrained(dataset=dataset)

    return transform


def muq(
    dataset: str = "msd",
    aggregator: Optional[nn.Module] = None,
    head: Optional[nn.Module] = None,
) -> MuQ:
    """Build MuQ.

    Args:
        dataset (str): Dataset in pretraining.
        aggregator (nn.Module, optional): Aggregator module.
        head (nn.Module, optional): Head module.

    Returns:
        MuQ: Pretrained MuQ.

    """
    if dataset == "msd":
        pretrained_model_name = "muq_msd"
    else:
        raise ValueError(f"{dataset} is not supported as dataset.")

    model = MuQ.build_from_pretrained(
        pretrained_model_name,
        aggregator=aggregator,
        head=head,
    )

    return model
