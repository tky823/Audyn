import itertools
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..functional.assignment import optimal_assignment
from ..functional.diarization import multilabel_to_powerset, powerset_to_multilabel

__all__ = [
    "PowersetPITLoss",
]


class PowersetPITLoss(nn.Module):
    """Compute a powerset classification loss after resolving speaker permutations.

    Args:
        num_classes (int): Number of multilabel speaker classes.
        max_subset (int): Maximum number of active speakers in a powerset class.
        approximate (str or bool): Method used to select a speaker permutation.
            ``"mse"`` (default) and ``"mae"`` compare hard multilabel predictions
            with the target. ``"none"`` minimizes the powerset cross-entropy.
            ``True`` is equivalent to ``"mse"`` and ``False`` to ``"none"``.

    """

    def __init__(
        self,
        num_classes: int,
        max_subset: int,
        approximate: Union[str, bool] = "mse",
    ) -> None:
        super().__init__()

        if not isinstance(num_classes, int) or num_classes < 1:
            raise ValueError("num_classes must be a positive integer.")

        if not isinstance(max_subset, int) or not 0 <= max_subset <= num_classes:
            raise ValueError("max_subset must be an integer between 0 and num_classes.")

        if not isinstance(approximate, (str, bool)):
            raise ValueError('approximate must be "mse", "mae", "none", or a bool.')

        if approximate is True:
            approximate = "mse"
        elif approximate is False:
            approximate = "none"

        if approximate == "mse":
            surrogate_criterion = nn.MSELoss(reduction="none")
        elif approximate == "mae":
            surrogate_criterion = nn.L1Loss(reduction="none")
        elif approximate == "none":
            surrogate_criterion = None
        else:
            raise ValueError('approximate must be "mse", "mae", "none", or a bool.')

        if approximate == "none":
            permutations = itertools.permutations(range(num_classes))
            permutations = torch.tensor(list(permutations), dtype=torch.long)
        else:
            permutations = None

        self.num_classes = num_classes
        self.max_subset = max_subset
        self.criterion = nn.CrossEntropyLoss()
        self.approximate = approximate != "none"
        self.surrogate_criterion = surrogate_criterion
        self.register_buffer("permutations", permutations, persistent=False)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute the loss for powerset logits and binary multilabel targets.

        Args:
            input (torch.Tensor): Powerset logits of shape
                ``(batch_size, num_powerset_classes, num_frames)``.
            target (torch.Tensor): Binary activity of shape
                ``(batch_size, num_classes, num_frames)``.

        Returns:
            torch.Tensor: Scalar cross-entropy loss.

        """
        # TODO: Generalize beyond 3D frame-level powerset classification.
        if input.dim() != 3 or target.dim() != 3:
            raise ValueError("input and target must both be 3-dimensional tensors.")

        if target.size(1) != self.num_classes:
            raise ValueError(
                f"Expected {self.num_classes} target classes, but got {target.size(1)}."
            )

        if input.size(0) != target.size(0) or input.size(2) != target.size(2):
            raise ValueError("input and target must have matching batch and frame dimensions.")

        with torch.no_grad():
            if self.approximate:
                multilabel_input = powerset_to_multilabel(
                    input, num_classes=self.num_classes, max_subset=self.max_subset
                )
                multilabel_input = multilabel_input.to(dtype=input.dtype)
                _input = multilabel_input.unsqueeze(dim=2)
                _input = _input.expand(-1, -1, self.num_classes, -1)
                _target = target.to(dtype=input.dtype)
                _target = _target.unsqueeze(dim=1)
                _target = _target.expand(-1, self.num_classes, -1, -1)
                pairwise_loss = self.surrogate_criterion(_input, _target)
                cost = pairwise_loss.mean(dim=-1)
                permutation = optimal_assignment(cost.float())
            else:
                possible_permutation_loss = []

                for permutation in self.permutations:
                    permuted_target = target[:, permutation]
                    powerset_target = multilabel_to_powerset(
                        permuted_target, num_classes=self.num_classes, max_subset=self.max_subset
                    )
                    permutation_loss = F.cross_entropy(input, powerset_target, reduction="none")
                    permutation_loss = permutation_loss.mean(dim=-1)

                    possible_permutation_loss.append(permutation_loss)

                possible_permutation_loss = torch.stack(possible_permutation_loss, dim=0)
                indices = torch.argmin(possible_permutation_loss, dim=0)
                permutation = self.permutations[indices]

            permutation = permutation.unsqueeze(dim=-1).expand_as(target)
            permuted_target = torch.gather(target, dim=1, index=permutation)
            powerset_target = multilabel_to_powerset(
                permuted_target, num_classes=self.num_classes, max_subset=self.max_subset
            )

        # TODO: Support frame-wise weights in the final cross-entropy loss.
        loss = self.criterion(input, powerset_target)

        return loss
