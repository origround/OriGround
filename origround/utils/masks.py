from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from origround.utils.scene_cache import IdentityLRU, caches_enabled

DEFAULT_MASKS_ROOT = Path("data/nr3d_masks")
MASK_FRAME_SIZE = (640, 480)

# Records are clustered by scene, so keeping the two most recent scenes is
# enough to serve every sample of a scene without re-reading its archives.
_SCENE_MASKS_CACHE: "OrderedDict[str, list]" = OrderedDict()
_SCENE_MASKS_CACHE_SIZE = 2
_BBOX_AREA_CACHE = IdentityLRU(maxsize=8192)


def resolve_frame_path(directory: Path, name: str, suffixes=(".jpg", ".jpeg", ".png")) -> Path:
    """Match a mask frame to the same ScanNet exposure, including padded frame IDs."""
    if Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError(f"Invalid mask frame name: {name!r}")
    frame = Path(name)
    exact = directory / name
    if frame.suffix.lower() in suffixes and exact.is_file():
        return exact
    stems = [frame.stem]
    if frame.stem.isascii() and frame.stem.isdecimal():
        number = int(frame.stem)
        stems.extend((str(number), f"{number:06d}"))
    for stem in dict.fromkeys(stems):
        for suffix in suffixes:
            candidate = directory / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate
    return directory / f"{frame.stem}{suffixes[0]}"


def indices_yx(indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if indices.ndim != 2:
        raise ValueError(f"Unexpected mask indices shape: {indices.shape}")
    if indices.shape[0] == 2:
        ys, xs = indices
    elif indices.shape[1] == 2:
        ys, xs = indices[:, 0], indices[:, 1]
    elif indices.shape[0] >= 2 and indices.shape[1] > 2:
        ys, xs = indices[:2]  # Legacy archives can contain extra coordinate channels.
    else:
        raise ValueError(f"Unexpected mask indices shape: {indices.shape}")
    return ys.astype(np.int32), xs.astype(np.int32)


def bbox_from_indices(indices: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = indices_yx(indices)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def bbox_area(indices: np.ndarray) -> int:
    x1, y1, x2, y2 = bbox_from_indices(indices)
    return max(0, x2 - x1) * max(0, y2 - y1)


def bbox_area_cached(indices: np.ndarray) -> int:
    """bbox_area memoized on the identity of a scene-cached indices array."""
    return _BBOX_AREA_CACHE.get_or_compute((indices,), (), lambda: bbox_area(indices))


def _read_scene_masks(scene_dir: Path):
    """Read every object archive of one scene, preserving directory order.

    Returns ``(object_id, per-frame indices)`` entries in ``os.listdir`` order
    so a cached replay inserts frames and objects exactly like the original
    per-sample read (frame order matters for equal-area tie breaks).
    """
    entries = []
    for object_dir_name in os.listdir(scene_dir):
        try:
            object_id = int(object_dir_name.split("_", 1)[0])
        except ValueError:
            continue
        archive_path = scene_dir / object_dir_name / "indices.npz"
        if not archive_path.exists():
            continue
        frames: Dict[str, np.ndarray] = {}
        with np.load(archive_path) as archive:
            for frame_name in archive.files:
                indices = archive[frame_name]
                if indices.size:
                    indices.setflags(write=False)
                    frames[frame_name] = indices
        entries.append((object_id, frames))
    return entries


def _cached_scene_masks(scene_dir: Path):
    key = str(scene_dir.resolve())
    cached = _SCENE_MASKS_CACHE.get(key)
    if cached is not None:
        _SCENE_MASKS_CACHE.move_to_end(key)
        return cached
    entries = _read_scene_masks(scene_dir)
    _SCENE_MASKS_CACHE[key] = entries
    while len(_SCENE_MASKS_CACHE) > _SCENE_MASKS_CACHE_SIZE:
        _SCENE_MASKS_CACHE.popitem(last=False)
    return entries


def gather_frame_masks(
    scan_id: str,
    object_ids: Sequence[int],
    frame_filter: Optional[Sequence[str]] = None,
    masks_root: Optional[Path] = None,
) -> Dict[str, Dict[int, np.ndarray]]:
    """Load per-frame mask indices for the requested scene objects once."""

    object_id_set = {int(object_id) for object_id in object_ids}
    if not object_id_set:
        return {}

    allowed_frames = set(frame_filter) if frame_filter is not None else None
    scene_dir = (Path(masks_root) if masks_root is not None else DEFAULT_MASKS_ROOT) / scan_id
    if not scene_dir.exists():
        return {}

    if caches_enabled():
        masks_by_frame: Dict[str, Dict[int, np.ndarray]] = {}
        for object_id, frames in _cached_scene_masks(scene_dir):
            if object_id not in object_id_set:
                continue
            for frame_name, indices in frames.items():
                if allowed_frames is not None and frame_name not in allowed_frames:
                    continue
                masks_by_frame.setdefault(frame_name, {})[object_id] = indices
        return masks_by_frame

    masks_by_frame = {}
    for object_dir_name in os.listdir(scene_dir):
        try:
            object_id = int(object_dir_name.split("_", 1)[0])
        except ValueError:
            continue
        if object_id not in object_id_set:
            continue

        archive_path = scene_dir / object_dir_name / "indices.npz"
        if not archive_path.exists():
            continue
        with np.load(archive_path) as archive:
            for frame_name in archive.files:
                if allowed_frames is not None and frame_name not in allowed_frames:
                    continue
                indices = archive[frame_name]
                if indices.size:
                    masks_by_frame.setdefault(frame_name, {})[object_id] = indices
    return masks_by_frame


def mask_from_indices(shape: Tuple[int, int], indices: np.ndarray) -> np.ndarray:
    height, width = shape
    ys, xs = indices_yx(indices)
    ys = np.clip(ys, 0, height - 1)
    xs = np.clip(xs, 0, width - 1)
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[ys, xs] = 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.dilate(mask, kernel, iterations=2)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)


def centroid_from_mask(mask: np.ndarray, indices: np.ndarray) -> Tuple[int, int]:
    moments = cv2.moments(mask)
    if moments["m00"] > 1e-6:
        return int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])

    x1, y1, x2, y2 = bbox_from_indices(indices)
    return int((x1 + x2) / 2), int((y1 + y2) / 2)
