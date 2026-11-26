"""Shared tensor primitives for spatial concepts."""

from __future__ import annotations

import torch


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BaseConcept:
    """Interface implemented by category concepts."""

    def __init__(self, scan_data: dict, label_type: str | None = None) -> None:
        self.scan_data = scan_data
        self._init_params(label_type)

    def _init_params(self, label_type: str | None) -> None:
        raise NotImplementedError

    def forward(self, *args, **kwargs) -> torch.Tensor:
        raise NotImplementedError


class ObjectRelation:
    """Base for relations that consume ``[center_xyz, size_xyz]`` boxes."""

    def __init__(self, object_locations: torch.Tensor) -> None:
        self.object_locations = object_locations.to(DEVICE)

    @property
    def centers(self) -> torch.Tensor:
        return self.object_locations[:, :3]

    @property
    def sizes(self) -> torch.Tensor:
        return self.object_locations[:, 3:]

    def bounds(self) -> tuple[torch.Tensor, torch.Tensor]:
        half_sizes = self.sizes / 2
        return self.centers - half_sizes, self.centers + half_sizes


def zero_diagonal(scores: torch.Tensor) -> torch.Tensor:
    """Clear self-relations and return the same tensor."""

    scores.fill_diagonal_(0)
    return scores
