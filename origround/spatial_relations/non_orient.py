"""Spatial relations that do not depend on object orientation."""

from __future__ import annotations

import torch

from origround.spatial_relations.base import DEVICE, ObjectRelation, zero_diagonal


def _positive_denominator(values: torch.Tensor) -> torch.Tensor:
    """Clamp non-negative divisors only when they would be numerically unsafe."""

    return values.clamp_min(torch.finfo(values.dtype).eps)


class _DistanceRelation(ObjectRelation):
    def __init__(self, object_locations: torch.Tensor) -> None:
        super().__init__(object_locations)
        self.avg_size_norm = self.sizes.mean(dim=0).norm().to(DEVICE)

    def _distance_decay(self) -> torch.Tensor:
        distances = (self.centers.unsqueeze(1) - self.centers.unsqueeze(0)).norm(dim=2)
        return torch.exp(-distances / (self.avg_size_norm + 1e-6))


class Near(_DistanceRelation):
    def forward(self) -> torch.Tensor:
        return zero_diagonal(self._distance_decay()).to(DEVICE)


class Far(_DistanceRelation):
    def forward(self) -> torch.Tensor:
        return zero_diagonal(1.0 - self._distance_decay()).to(DEVICE)


class AgainstTheWall(ObjectRelation):
    def __init__(
        self,
        object_locations: torch.Tensor,
        scene_point_cloud: torch.Tensor,
    ) -> None:
        del scene_point_cloud
        super().__init__(object_locations)
        conditions = (torch.max(self.sizes, dim=1).values > 10.0) & (
            torch.min(self.sizes[:, :2], dim=1).values < 0.5
        )
        self.walls = torch.where(conditions)[0]

    @staticmethod
    def _wall_overlaps(
        index: int,
        object_mins: torch.Tensor,
        object_maxs: torch.Tensor,
        wall_mins: torch.Tensor,
        wall_maxs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        overlaps_x = torch.clamp(
            torch.min(object_maxs[index, 0], wall_maxs[:, 0])
            - torch.max(object_mins[index, 0], wall_mins[:, 0]),
            min=0,
        )
        overlaps_y = torch.clamp(
            torch.min(object_maxs[index, 1], wall_maxs[:, 1])
            - torch.max(object_mins[index, 1], wall_mins[:, 1]),
            min=0,
        )
        return overlaps_x, overlaps_y, (overlaps_x > 0) & (overlaps_y > 0)

    def forward(self) -> torch.Tensor:
        scores = torch.zeros(self.object_locations.shape[0], device=DEVICE)
        if len(self.walls) == 0:
            return scores

        object_mins, object_maxs = self.bounds()
        wall_centers = self.centers[self.walls]
        wall_mins = object_mins[self.walls]
        wall_maxs = object_maxs[self.walls]

        for index in range(self.object_locations.shape[0]):
            overlaps_x, overlaps_y, valid = self._wall_overlaps(
                index, object_mins, object_maxs, wall_mins, wall_maxs
            )
            if valid.any():
                vertical_alignment = 1 / (
                    1 + torch.abs(self.centers[index, 2] - wall_centers[valid, 2])
                )
                scores[index] = (
                    overlaps_x[valid] * overlaps_y[valid] * vertical_alignment
                ).max()
        return scores


class Tall(ObjectRelation):
    def __init__(
        self,
        object_locations: torch.Tensor,
        scene_point_cloud: torch.Tensor | None,
    ) -> None:
        del scene_point_cloud
        super().__init__(object_locations)
        self.param = self.object_locations[:, 5]

    def forward(self) -> torch.Tensor:
        return self.param / _positive_denominator(torch.sum(self.param))


class Low(ObjectRelation):
    def __init__(
        self,
        object_locations: torch.Tensor,
        scene_point_cloud: torch.Tensor | None,
    ) -> None:
        del scene_point_cloud
        super().__init__(object_locations)
        base_positions = self.object_locations[:, 2] - self.object_locations[:, 5] / 2
        self.param = torch.max(base_positions) - base_positions

    def forward(self) -> torch.Tensor:
        return self.param / _positive_denominator(torch.sum(self.param))


class OnTheFloor(ObjectRelation):
    def __init__(
        self,
        object_locations: torch.Tensor,
        scene_point_cloud: torch.Tensor,
    ) -> None:
        super().__init__(object_locations)
        scene_point_cloud = scene_point_cloud.to(DEVICE)
        self.bottom_z = self.object_locations[:, 2] - self.object_locations[:, 5] * 0.5
        self.floor_z = scene_point_cloud[:, 2].min()

    def forward(self) -> torch.Tensor:
        return torch.exp(-(self.bottom_z - self.floor_z).abs())


class _VolumeRelation(ObjectRelation):
    def __init__(
        self,
        object_locations: torch.Tensor,
        scene_point_cloud: torch.Tensor | None,
    ) -> None:
        del scene_point_cloud
        super().__init__(object_locations)
        sizes = self.object_locations[:, 3:6]
        self.volumes = sizes[:, 0] * sizes[:, 1] * sizes[:, 2]


class Small(_VolumeRelation):
    def forward(self) -> torch.Tensor:
        inverse_volumes = 1.0 / (self.volumes + 1e-8)
        return inverse_volumes / torch.max(inverse_volumes)


class Large(_VolumeRelation):
    def forward(self) -> torch.Tensor:
        return self.volumes / _positive_denominator(torch.max(self.volumes))


class AtTheCorner(ObjectRelation):
    def __init__(
        self,
        object_locations: torch.Tensor,
        scene_point_cloud: torch.Tensor,
    ) -> None:
        super().__init__(object_locations)
        scene_point_cloud = scene_point_cloud.to(DEVICE)
        self.scene_min = scene_point_cloud.min(dim=0)[0]
        self.scene_max = scene_point_cloud.max(dim=0)[0]
        self.scene_size = self.scene_max - self.scene_min

    def forward(self) -> torch.Tensor:
        object_mins, object_maxs = self.bounds()
        dist_x = torch.minimum(
            object_mins[:, 0] - self.scene_min[0],
            self.scene_max[0] - object_maxs[:, 0],
        ) / _positive_denominator(self.scene_size[0])
        dist_y = torch.minimum(
            object_mins[:, 1] - self.scene_min[1],
            self.scene_max[1] - object_maxs[:, 1],
        ) / _positive_denominator(self.scene_size[1])
        return torch.exp(-4 * (dist_x + dist_y))


class _VerticalRelation(ObjectRelation):
    def __init__(self, object_locations: torch.Tensor) -> None:
        super().__init__(object_locations)
        self.bottoms, self.tops = self.bounds()


class Above(_VerticalRelation):
    def forward(self) -> torch.Tensor:
        vertical_gaps = self.bottoms[:, None, 2] - self.tops[None, :, 2]
        vertical = torch.exp(-torch.abs(vertical_gaps).clamp(min=0.01))

        overlap_x = torch.max(
            torch.tensor(0.0, device=DEVICE),
            torch.min(self.tops[:, None, 0], self.tops[None, :, 0])
            - torch.max(self.bottoms[:, None, 0], self.bottoms[None, :, 0]),
        )
        overlap_y = torch.max(
            torch.tensor(0.0, device=DEVICE),
            torch.min(self.tops[:, None, 1], self.tops[None, :, 1])
            - torch.max(self.bottoms[:, None, 1], self.bottoms[None, :, 1]),
        )
        overlap_area = overlap_x * overlap_y
        areas = self.sizes[:, 0] * self.sizes[:, 1]
        union_area = areas[:, None] + areas[None, :] - overlap_area
        horizontal = overlap_area / _positive_denominator(union_area)
        return zero_diagonal(vertical * horizontal)


class Below(_VerticalRelation):
    def forward(self) -> torch.Tensor:
        vertical_distances = self.tops[:, None, 2] - self.bottoms[None, :, 2]
        vertical = torch.exp(-vertical_distances.clamp(min=0.0))
        horizontal_distances = torch.abs(
            self.centers[:, None, :2] - self.centers[None, :, :2]
        )
        size_ratios = (self.sizes[:, None, :2] + self.sizes[None, :, :2]) / 2
        horizontal = torch.exp(
            -(horizontal_distances / _positive_denominator(size_ratios)).sum(dim=-1)
        )
        zero_diagonal(vertical)
        zero_diagonal(horizontal)
        return vertical * horizontal


class Between(ObjectRelation):
    def __init__(
        self,
        object_locations: torch.Tensor,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or DEVICE
        self.object_locations = object_locations.to(self.device)
        self.N = object_locations.shape[0]

    def forward(self) -> torch.Tensor:
        centers = self.object_locations[:, :3]
        centers_i = centers.unsqueeze(0).unsqueeze(0)
        centers_j = centers.unsqueeze(0).unsqueeze(2)
        centers_k = centers.unsqueeze(1).unsqueeze(2)

        vector_ij = centers_j - centers_i
        distance_ij = torch.norm(vector_ij, dim=-1, keepdim=True)
        vector_ik = centers_k - centers_i
        projection = torch.sum(vector_ik * vector_ij, dim=-1) / (
            distance_ij.squeeze(-1) + 1e-6
        )
        perpendicular_sq = torch.sum(vector_ik**2, dim=-1) - projection**2
        perpendicular = torch.sqrt(torch.clamp(perpendicular_sq, min=0))
        between = (projection >= 0) & (projection <= distance_ij.squeeze(-1))
        scores = torch.exp(-perpendicular) * between.float()
        indices = range(self.N)
        scores[indices, indices, :] = 0
        scores[:, indices, indices] = 0
        scores[indices, :, indices] = 0
        return scores
