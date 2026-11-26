from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from origround.utils.scene_cache import IdentityLRU

VIEWPOINT_DISTANCE_PX = 96
VIEWPOINT_RETREAT_PX = 200
ARROW_TARGET_RETREAT_PX = 200
CANVAS_WIDTH = 1024
CANVAS_HEIGHT = 1024
VIEWPOINT_GUIDE_MARKER_MARGIN = 18
VIEWPOINT_GUIDE_CLEARANCE_PX = 44
VIEWPOINT_GUIDE_RETREAT_STEP_PX = 10
VIEWPOINT_GUIDE_MAX_EXTRA_RETREAT_PX = 180

# Ordering is significant when a direction is equally close to two axes.
_EIGHT_WAY = np.asarray(
    [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)],
    dtype=np.float32,
)
_EIGHT_WAY /= np.linalg.norm(_EIGHT_WAY, axis=1, keepdims=True)
_CARDINAL = np.asarray([(1, 0), (-1, 0), (0, 1), (0, -1)], dtype=np.float32)


def _unit_vector(vector):
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    return None if norm < 1e-6 else vector / norm


def _rounded_pixel(point):
    return tuple(int(round(float(value))) for value in point)


def _canvas_bounds(width, height, margin):
    lower = float(max(0, int(margin)))
    return [(lower, float(max(int(size) - 1 - int(margin), int(lower))))
            for size in (width, height)]


_ROOM_BOUNDS_CACHE = IdentityLRU(maxsize=2)


def _scene_xy_bounds(scan_data):
    original = scan_data.get("room_points", [])

    def compute():
        points = np.asarray(original, dtype=np.float32)
        if points.ndim != 2 or not len(points) or points.shape[1] < 2:
            return None
        return points[:, :2].min(axis=0), points[:, :2].max(axis=0)

    return _ROOM_BOUNDS_CACHE.get_or_compute((original,), (), compute)


def get_front_vector_xy(
    orientation_map: Dict[str, Any],
    scan_id: str,
    obj_id: int,
    snap_to_eight_way: bool = True,
) -> Optional[np.ndarray]:
    if not orientation_map:
        return None

    key = f"{scan_id}_{int(obj_id)}"
    entry = orientation_map.get(key)
    if entry is None:
        scene_entry = orientation_map.get(str(scan_id), orientation_map.get(scan_id))
        if isinstance(scene_entry, dict):
            entry = scene_entry.get(int(obj_id), scene_entry.get(str(int(obj_id))))
    if not isinstance(entry, dict):
        return None

    front = entry.get("front")
    if front is None:
        return None
    front = np.asarray(front, dtype=np.float32).reshape(-1)
    if front.shape[0] < 2:
        return None

    front_xy = _unit_vector(front[:2])
    if front_xy is None or not snap_to_eight_way:
        return front_xy
    return _EIGHT_WAY[np.argmax(_EIGHT_WAY @ front_xy)].copy()

def project_xy_to_canvas(
    points_xy: np.ndarray,
    width: int,
    height: int,
    margin: int = 24,
    min_xy: Optional[np.ndarray] = None,
    max_xy: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    points_xy = np.asarray(points_xy, dtype=np.float32)
    if points_xy.ndim != 2 or points_xy.shape[1] < 2:
        empty = np.zeros((0,), dtype=np.int32)
        return empty, empty.copy(), np.zeros(2, dtype=np.float32), np.ones(2, dtype=np.float32)

    if min_xy is None or max_xy is None:
        min_xy = points_xy[:, :2].min(axis=0)
        max_xy = points_xy[:, :2].max(axis=0)
    min_xy = np.asarray(min_xy, dtype=np.float32)
    max_xy = np.asarray(max_xy, dtype=np.float32)
    span = np.maximum(max_xy - min_xy, 1e-6)

    x_norm = (points_xy[:, 0] - min_xy[0]) / span[0]
    y_norm = (points_xy[:, 1] - min_xy[1]) / span[1]
    px = (margin + x_norm * (int(width) - 2 * margin)).astype(np.int32)
    py = (int(height) - margin - y_norm * (int(height) - 2 * margin)).astype(np.int32)
    return px, py, min_xy, max_xy

def inset_segment_start_into_canvas(
    start_pt: Tuple[int, int],
    end_pt: Tuple[int, int],
    width: int,
    height: int,
    margin: int = VIEWPOINT_GUIDE_MARKER_MARGIN,
) -> Tuple[int, int]:
    if int(width) <= 0 or int(height) <= 0:
        return int(start_pt[0]), int(start_pt[1])

    bounds = _canvas_bounds(width, height, margin)
    start = list(map(float, start_pt))
    delta = [float(end) - value for value, end in zip(start, end_pt)]
    t_needed = 0.0
    for value, step, (lower, upper) in zip(start, delta, bounds):
        if value < lower and step > 1e-6:
            t_needed = max(t_needed, (lower - value) / step)
        elif value > upper and step < -1e-6:
            t_needed = max(t_needed, (upper - value) / step)
    if t_needed > 0.0:
        fraction = float(np.clip(t_needed, 0.0, 1.0))
        start = [value + step * fraction for value, step in zip(start, delta)]
    return _rounded_pixel([np.clip(value, lower, upper)
                           for value, (lower, upper) in zip(start, bounds)])

def point_to_segment_distance(
    point: Tuple[int, int],
    seg_start: Tuple[int, int],
    seg_end: Tuple[int, int],
) -> float:
    p = np.asarray(point, dtype=np.float32)
    a = np.asarray(seg_start, dtype=np.float32)
    b = np.asarray(seg_end, dtype=np.float32)
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-6:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(((p - a) @ ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))

def segment_to_segment_distance(
    seg1_start: Tuple[int, int],
    seg1_end: Tuple[int, int],
    seg2_start: Tuple[int, int],
    seg2_end: Tuple[int, int],
) -> float:
    return min(
        point_to_segment_distance(seg1_start, seg2_start, seg2_end),
        point_to_segment_distance(seg1_end, seg2_start, seg2_end),
        point_to_segment_distance(seg2_start, seg1_start, seg1_end),
        point_to_segment_distance(seg2_end, seg1_start, seg1_end),
    )

def retreat_viewpoint_guidance_segment(
    start_pt: Tuple[int, int],
    end_pt: Tuple[int, int],
    width: int,
    height: int,
    obstacle_segments: Sequence[Tuple[Tuple[int, int], Tuple[int, int]]] = (),
    marker_margin: int = VIEWPOINT_GUIDE_MARKER_MARGIN,
    desired_clearance_px: int = VIEWPOINT_GUIDE_CLEARANCE_PX,
    retreat_step_px: int = VIEWPOINT_GUIDE_RETREAT_STEP_PX,
    max_extra_retreat_px: int = VIEWPOINT_GUIDE_MAX_EXTRA_RETREAT_PX,
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    start0 = np.asarray(start_pt, dtype=np.float32)
    end0 = np.asarray(end_pt, dtype=np.float32)
    direction = end0 - start0
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        adjusted_start = inset_segment_start_into_canvas(start_pt, end_pt, width, height, marker_margin)
        return adjusted_start, (int(end_pt[0]), int(end_pt[1]))

    unit = direction / norm
    max_shift = float(max(0, int(max_extra_retreat_px)))
    for value, step, (lower, upper) in zip(end0, map(float, unit), _canvas_bounds(width, height, marker_margin)):
        if step > 1e-6:
            max_shift = min(max_shift, float((value - lower) / step))
        elif step < -1e-6:
            max_shift = min(max_shift, float((upper - value) / -step))
    max_shift = max(0.0, float(max_shift))

    shift_values = [0.0]
    step = max(1, int(retreat_step_px))
    if max_shift > 0.0:
        shift_values.extend([float(s) for s in range(step, int(np.floor(max_shift)) + 1, step)])
        if abs(shift_values[-1] - max_shift) > 1e-6:
            shift_values.append(float(max_shift))

    best_start = (int(start_pt[0]), int(start_pt[1]))
    best_end = (int(end_pt[0]), int(end_pt[1]))
    best_clearance = -1.0
    best_shift = -1.0
    obstacle_segments = [
        ((int(seg_start[0]), int(seg_start[1])), (int(seg_end[0]), int(seg_end[1])))
        for seg_start, seg_end in obstacle_segments
    ]

    for shift in shift_values:
        end_tuple = _rounded_pixel(end0 - unit * float(shift))
        start_tuple = inset_segment_start_into_canvas(
            start_pt=_rounded_pixel(start0 - unit * float(shift)),
            end_pt=end_tuple,
            width=int(width),
            height=int(height),
            margin=int(marker_margin),
        )

        segment = np.asarray(end_tuple, dtype=np.float32) - np.asarray(start_tuple, dtype=np.float32)
        seg_len = float(np.linalg.norm(segment))
        if seg_len < 24.0:
            continue

        if obstacle_segments:
            clearance = min(
                segment_to_segment_distance(start_tuple, end_tuple, obs_start, obs_end)
                for obs_start, obs_end in obstacle_segments
            )
        else:
            clearance = float("inf")

        if clearance > best_clearance or (abs(clearance - best_clearance) <= 1e-6 and shift > best_shift):
            best_start = start_tuple
            best_end = end_tuple
            best_clearance = float(clearance)
            best_shift = float(shift)

        if clearance >= float(desired_clearance_px):
            return best_start, best_end

    return best_start, best_end

def get_predicted_object_centers_xy(scan_data: Dict[str, Any], object_ids: Sequence[int]) -> Dict[int, np.ndarray]:
    centers: Dict[int, np.ndarray] = {}
    all_obj_ids = [int(x) for x in scan_data.get("obj_ids", [])]
    pred_locs = np.asarray(scan_data.get("pred_locs", []), dtype=np.float32)
    if pred_locs.ndim != 2 or pred_locs.shape[1] < 2 or len(all_obj_ids) == 0:
        return centers

    obj_to_idx = {int(obj_id): idx for idx, obj_id in enumerate(all_obj_ids)}
    for obj_id in object_ids:
        oid = int(obj_id)
        idx = obj_to_idx.get(oid)
        if idx is None or idx >= pred_locs.shape[0]:
            continue
        centers[oid] = np.asarray([pred_locs[idx, 0], pred_locs[idx, 1]], dtype=np.float32)
    return centers

def snap_direction_to_axis(direction_xy: np.ndarray) -> Optional[np.ndarray]:
    direction = _unit_vector(direction_xy)
    if direction is None:
        return None
    return _CARDINAL[np.argmax(_CARDINAL @ direction)].copy()

def direction_from_policy(front_image_xy: np.ndarray, policy: str) -> Optional[np.ndarray]:
    direction = _unit_vector(front_image_xy)
    if direction is None:
        return None

    if policy == "same_front":
        out = -direction
    elif policy == "opposite_front":
        out = direction
    elif policy == "left_of_front":
        out = np.asarray([-direction[1], direction[0]], dtype=np.float32)
    elif policy == "right_of_front":
        out = np.asarray([direction[1], -direction[0]], dtype=np.float32)
    else:
        return None

    return _unit_vector(out)

def project_object_ids_to_canvas_pixels(
    scan_data: Dict[str, Any],
    object_ids: Sequence[int],
    width: int,
    height: int,
) -> List[Tuple[int, int]]:
    bounds = _scene_xy_bounds(scan_data)
    if bounds is None:
        return []
    centers = get_predicted_object_centers_xy(scan_data, [int(x) for x in object_ids])
    points = [centers[int(obj)] for obj in object_ids if int(obj) in centers]
    if not points:
        return []
    px, py, _, _ = project_xy_to_canvas(points, width, height, min_xy=bounds[0], max_xy=bounds[1])
    return list(zip(map(int, px), map(int, py)))

def normalize_front_relation(value: Any) -> str:
    relation = str(value or "").strip().lower()
    if relation in {"same_front", "opposite_front", "left_of_front", "right_of_front"}:
        return relation
    return "unknown"

def build_viewpoint_hint(
    scan_data: Dict[str, Any],
    scan_id: str,
    reference_obj_id: int,
    focus_candidate_ids: Sequence[int],
    orientation_map: Dict[str, Any],
    policy: str = "same_front",
    width: int = CANVAS_WIDTH,
    height: int = CANVAS_HEIGHT,
) -> Optional[Dict[str, Any]]:
    """Build the single viewpoint hint used by the final Ori-Hint ablation."""

    bounds = _scene_xy_bounds(scan_data)
    if bounds is None:
        return None
    focus_candidate_ids = [int(x) for x in focus_candidate_ids]
    centers = get_predicted_object_centers_xy(scan_data, [int(reference_obj_id)] + focus_candidate_ids)
    if int(reference_obj_id) not in centers:
        return None

    valid_focus_candidate_ids = [obj_id for obj_id in focus_candidate_ids if int(obj_id) in centers]
    if not valid_focus_candidate_ids:
        return None

    front_xy_raw = get_front_vector_xy(
        orientation_map,
        scan_id=scan_id,
        obj_id=int(reference_obj_id),
        snap_to_eight_way=False,
    )
    if front_xy_raw is None:
        return None

    candidate_center_xy = np.mean(
        np.asarray([centers[int(obj_id)] for obj_id in valid_focus_candidate_ids], dtype=np.float32),
        axis=0,
    )
    px, py, _, _ = project_xy_to_canvas(
        [centers[int(reference_obj_id)], candidate_center_xy], width, height,
        min_xy=bounds[0], max_xy=bounds[1],
    )
    ref_px, ref_py = int(px[0]), int(py[0])
    base_x, base_y = int(px[1]), int(py[1])
    image_front_raw = _unit_vector([front_xy_raw[0], -front_xy_raw[1]])

    final_offset_px = VIEWPOINT_DISTANCE_PX + VIEWPOINT_RETREAT_PX
    target_retreat_px = min(ARROW_TARGET_RETREAT_PX, max(0, final_offset_px - 1))
    view_dir = direction_from_policy(image_front_raw, policy)
    snapped_view_dir = None if view_dir is None else snap_direction_to_axis(view_dir)
    if snapped_view_dir is None:
        return None

    nominal_vp_x = float(base_x + snapped_view_dir[0] * VIEWPOINT_DISTANCE_PX)
    nominal_vp_y = float(base_y + snapped_view_dir[1] * VIEWPOINT_DISTANCE_PX)
    vp_x = float(nominal_vp_x + snapped_view_dir[0] * VIEWPOINT_RETREAT_PX)
    vp_y = float(nominal_vp_y + snapped_view_dir[1] * VIEWPOINT_RETREAT_PX)

    clamped = not (0.0 <= vp_x <= float(width - 1) and 0.0 <= vp_y <= float(height - 1))
    if clamped:
        max_offset = float(final_offset_px)
        dx, dy = map(float, snapped_view_dir)
        for base, step, size in zip((base_x, base_y), (dx, dy), (width, height)):
            if abs(step) > 1e-6:
                limit = float(size - 1 - base if step > 0 else -base) / step
                if limit >= 0:
                    max_offset = min(max_offset, limit)
        max_offset = max(0.0, max_offset)
        vp_x = float(np.clip(base_x + dx * max_offset, 0, width - 1))
        vp_y = float(np.clip(base_y + dy * max_offset, 0, height - 1))

    vp_x_i, vp_y_i = int(round(vp_x)), int(round(vp_y))
    target_x = int(np.clip(base_x + snapped_view_dir[0] * target_retreat_px, 0, width - 1))
    target_y = int(np.clip(base_y + snapped_view_dir[1] * target_retreat_px, 0, height - 1))
    if clamped or abs(target_x - vp_x_i) + abs(target_y - vp_y_i) < 12:
        target_x, target_y = int(base_x), int(base_y)

    return {
        "reference_pixel": [int(ref_px), int(ref_py)],
        "candidate_pixel": [int(target_x), int(target_y)],
        "viewpoint_pixel": [int(vp_x_i), int(vp_y_i)],
    }

def rotate_canvas_to_selected_view(
    image: np.ndarray,
    viewpoint_px: Tuple[int, int],
    candidate_px: Tuple[int, int],
    border_value: Tuple[int, int, int] = (0, 0, 0),
) -> Tuple[np.ndarray, Dict[str, Any]]:
    vp = np.asarray([float(viewpoint_px[0]), float(viewpoint_px[1])], dtype=np.float32)
    cand = np.asarray([float(candidate_px[0]), float(candidate_px[1])], dtype=np.float32)
    direction = cand - vp
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return image, _rotation_metadata(np.eye(2, 3))

    current_deg = float(-np.degrees(np.arctan2(direction[1], direction[0])))
    desired_deg = 90.0
    ideal_rotate_deg = desired_deg - current_deg
    if ideal_rotate_deg > 180.0:
        ideal_rotate_deg -= 360.0
    elif ideal_rotate_deg < -180.0:
        ideal_rotate_deg += 360.0

    rotate_deg = float(np.clip(ideal_rotate_deg, -180.0, 180.0))

    h, w = image.shape[:2]
    center = (float(w) / 2.0, float(h) / 2.0)
    M = cv2.getRotationMatrix2D(center, rotate_deg, 1.0)

    cos = abs(M[0, 0])
    sin = abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))

    M[0, 2] += (new_w / 2.0) - center[0]
    M[1, 2] += (new_h / 2.0) - center[1]

    rotated = cv2.warpAffine(
        image,
        M,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=tuple(int(x) for x in border_value),
    )

    return rotated, _rotation_metadata(M)


def _rotation_metadata(matrix):
    return {
        "rotation_matrix": matrix.tolist(),
        "shift_matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "crop_origin": [0, 0],
    }

def transform_pixel(point: Tuple[int, int], transform_meta: Dict[str, Any]) -> Tuple[int, int]:
    M = np.asarray(transform_meta["rotation_matrix"], dtype=np.float32)
    T = np.asarray(transform_meta["shift_matrix"], dtype=np.float32)
    crop_origin = np.asarray(transform_meta["crop_origin"], dtype=np.float32)
    vec = np.asarray([float(point[0]), float(point[1]), 1.0], dtype=np.float32)
    pt_rot = M @ vec
    pt_shift = T @ np.asarray([float(pt_rot[0]), float(pt_rot[1]), 1.0], dtype=np.float32)
    return (
        int(round(float(pt_shift[0] - crop_origin[0]))),
        int(round(float(pt_shift[1] - crop_origin[1]))),
    )
