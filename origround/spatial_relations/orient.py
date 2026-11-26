"""Orientation-aware spatial relations."""

from __future__ import annotations

import torch

from origround.spatial_relations.base import DEVICE, ObjectRelation, zero_diagonal
from origround.spatial_relations.initial import load_orientations
from origround.spatial_relations.non_orient import AgainstTheWall, AtTheCorner
from origround.utils.scene_cache import IdentityLRU, feature_caches_enabled

# Axes depend only on (orientation map, scan, object IDs, count), not on box
# positions; Front/Behind and Left/Right therefore share one computation.
_DIRECTION_VECTOR_CACHE = IdentityLRU(maxsize=16, enabled=feature_caches_enabled)


class BaseOrientView(ObjectRelation):
    """Resolve per-object axes from predicted front directions."""

    def __init__(self, object_locations: torch.Tensor, scan_id: str, obj_ids=None, orientations=None) -> None:
        super().__init__(object_locations)
        self.scan_id = scan_id
        self.orientations = load_orientations() if orientations is None else orientations
        self.num_objects = object_locations.shape[0]
        self.obj_ids = range(self.num_objects) if obj_ids is None else obj_ids
        if len(self.obj_ids) != self.num_objects:
            raise ValueError(f"{scan_id}: each feature row must have one orientation ID")

    def _orientation_key(self, index: int) -> str:
        return f"{self.scan_id}_{int(self.obj_ids[index])}"

    def _front_vector(self, index: int) -> torch.Tensor:
        entry = self.orientations.get(self._orientation_key(index), {})
        if "front" not in entry:
            return torch.zeros(3, device=DEVICE)
        vector = torch.tensor(entry["front"], device=DEVICE, dtype=torch.float32)
        norm = torch.norm(vector)
        return vector / norm if norm > 1e-6 else vector

    def _get_direction_vectors(self, direction_key: str) -> torch.Tensor:
        vectors = _DIRECTION_VECTOR_CACHE.get_or_compute(
            anchors=(self.orientations, self.obj_ids),
            key=(self.scan_id, self.num_objects, direction_key),
            factory=lambda: self._compute_direction_vectors(direction_key),
        )
        return vectors.clone()

    def _compute_direction_vectors(self, direction_key: str) -> torch.Tensor:
        vectors = []
        world_up = torch.tensor([0.0, 0.0, 1.0], device=DEVICE)

        for index in range(self.num_objects):
            front = self._front_vector(index)
            if direction_key == "front":
                target = front
            elif direction_key in {"left", "right"}:
                left = -torch.cross(world_up, front, dim=0)
                if torch.norm(left) < 1e-3:
                    stored = self.orientations.get(self._orientation_key(index), {}).get(
                        "left"
                    )
                    left = (
                        torch.tensor(stored, device=DEVICE, dtype=torch.float32)
                        if stored is not None
                        else torch.zeros(3, device=DEVICE)
                    )
                else:
                    left = left / torch.norm(left)
                target = left if direction_key == "left" else -left
            else:
                stored = self.orientations.get(self._orientation_key(index), {}).get(
                    direction_key
                )
                target = (
                    torch.tensor(stored, device=DEVICE, dtype=torch.float32)
                    if stored is not None
                    else torch.zeros(3, device=DEVICE)
                )
            vectors.append(target)

        if vectors:
            return torch.stack(vectors)
        return torch.zeros((0, 3), device=DEVICE)

    def _direction_scores(self, axis: str, sign: float = 1.0) -> torch.Tensor:
        reference_vectors = sign * self._get_direction_vectors(axis).unsqueeze(0)
        relative = self.centers.unsqueeze(1) - self.centers.unsqueeze(0)
        normalized = relative / (relative.norm(dim=2, keepdim=True) + 1e-6)
        return zero_diagonal(torch.relu((normalized * reference_vectors).sum(dim=2)))


class Front(BaseOrientView):
    def forward(self) -> torch.Tensor:
        return self._direction_scores("front")


class Behind(BaseOrientView):
    def forward(self) -> torch.Tensor:
        return self._direction_scores("front", sign=-1.0)


class Left(BaseOrientView):
    def forward(self) -> torch.Tensor:
        return self._direction_scores("left")


class Right(BaseOrientView):
    def forward(self) -> torch.Tensor:
        return self._direction_scores("left", sign=-1.0)


class AgainstTheWallOrient(AgainstTheWall):
    """Refine wall contact with the object's predicted front direction."""

    def __init__(
        self,
        object_locations: torch.Tensor,
        scene_point_cloud: torch.Tensor,
        scan_id: str | None = None,
        obj_ids=None,
        orientations=None,
    ) -> None:
        super().__init__(object_locations, scene_point_cloud)
        self.orient_loader = (
            BaseOrientView(object_locations, scan_id, obj_ids, orientations) if scan_id else None
        )

    def forward(self) -> torch.Tensor:
        scores = super().forward()
        if self.orient_loader is None or len(self.walls) == 0:
            return scores

        front_vectors = self.orient_loader._get_direction_vectors("front")
        wall_centers = self.centers[self.walls]
        wall_sizes = self.sizes[self.walls]
        object_mins, object_maxs = self.bounds()
        wall_mins = object_mins[self.walls]
        wall_maxs = object_maxs[self.walls]

        for index in range(self.object_locations.shape[0]):
            if scores[index] < 0.01:
                continue
            _, _, valid = self._wall_overlaps(
                index, object_mins, object_maxs, wall_mins, wall_maxs
            )
            if not valid.any():
                continue

            distances = torch.norm(self.centers[index] - wall_centers, dim=1)
            distances[~valid] = float("inf")
            wall_index = torch.argmin(distances)
            wall_size = wall_sizes[wall_index]
            wall_center = wall_centers[wall_index]
            wall_to_object = self.centers[index] - wall_center

            if wall_size[0] < wall_size[1]:
                normal = torch.tensor(
                    [1.0 if wall_to_object[0] > 0 else -1.0, 0.0, 0.0],
                    device=DEVICE,
                )
            else:
                normal = torch.tensor(
                    [0.0, 1.0 if wall_to_object[1] > 0 else -1.0, 0.0],
                    device=DEVICE,
                )

            alignment = torch.dot(front_vectors[index], normal)
            scores[index] *= 0.8 + 0.4 * torch.relu(alignment)
        return scores


class AtTheCornerOrient(AtTheCorner):
    """Refine geometric corner proximity with front-vector diagonality."""

    def __init__(
        self,
        object_locations: torch.Tensor,
        scene_point_cloud: torch.Tensor,
        scan_id: str | None = None,
        obj_ids=None,
        orientations=None,
    ) -> None:
        super().__init__(object_locations, scene_point_cloud)
        self.orient_loader = (
            BaseOrientView(object_locations, scan_id, obj_ids, orientations) if scan_id else None
        )

    def forward(self) -> torch.Tensor:
        scores = super().forward()
        if self.orient_loader is None:
            return scores
        front = self.orient_loader._get_direction_vectors("front")
        diagonality = torch.clamp(
            1.0 - torch.abs(torch.abs(front[:, 0]) - torch.abs(front[:, 1])),
            min=0.0,
        )
        return scores * (0.8 + 0.4 * diagonality)
