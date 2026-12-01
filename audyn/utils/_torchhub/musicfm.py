from typing import Optional

import torch.nn as nn

from ...models.musicfm import MusicFM
from ...transforms.musicfm import (
    MusicFMMelSpectrogram,
)

__all__ = [
    "musicfm_melspectrogram",
    "musicfm",
]


def musicfm_melspectrogram(
    dataset: str = "fma",
) -> MusicFMMelSpectrogram:
    """Build a mel-spectrogram transform for MusicFM.

    Args:
        dataset (str): Dataset whose normalization statistics are used.
            Supported values are ``fma`` and ``msd``. Defaults to ``fma``.

    Returns:
        MusicFMMelSpectrogram: Mel-spectrogram transform for MusicFM.

    """
    transform = MusicFMMelSpectrogram.build_from_pretrained(dataset=dataset)

    return transform


def musicfm(
    dataset: str = "fma",
    aggregator: Optional[nn.Module] = None,
    head: Optional[nn.Module] = None,
) -> MusicFM:
    """Build a pretrained MusicFM model.

    Args:
        dataset (str): Pretraining dataset. Supported values are ``fma`` and ``msd``.
            Defaults to ``fma``.
        aggregator (nn.Module, optional): Aggregator module.
        head (nn.Module, optional): Head module.

    Returns:
        MusicFM: Pretrained MusicFM model.

    """
    if dataset == "fma":
        pretrained_model_name = "musicfm_fma"
    elif dataset == "msd":
        pretrained_model_name = "musicfm_msd"
    else:
        raise ValueError(f"{dataset} is not supported as dataset.")

    model = MusicFM.build_from_pretrained(
        pretrained_model_name,
        aggregator=aggregator,
        head=head,
    )

    return model
