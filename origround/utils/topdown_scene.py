from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from origround.utils.scene_cache import IdentityLRU
from origround.utils.topdown_geometry import (
    _scene_xy_bounds,
    get_front_vector_xy,
    get_predicted_object_centers_xy,
    project_xy_to_canvas,
)

_ROOM_HULL_CACHE = IdentityLRU(maxsize=2)
_OBJECT_CONTOUR_CACHE = IdentityLRU(maxsize=512)
_COLOR_MAP_CACHE = IdentityLRU(maxsize=2)

WITHOUT_PC_COLOR_ENHANCE_SAT = 1.55
WITHOUT_PC_COLOR_ENHANCE_VAL = 1.18
TOPDOWN_ANCHOR_FRONT_COLOR = (0, 255, 255)
TOPDOWN_OVERLAP_COLOR = (255, 0, 255)
VIEWPOINT_ANCHOR_BOX_COLOR = (0, 255, 255)
RELATION_ANCHOR_BOX_COLOR = (0, 255, 255)
OBJECT_MARKER_RADIUS = 7
OBJECT_MARKER_BORDER_RADIUS = 9
OBJECT_LABEL_FONT_SCALE = 0.80
OBJECT_LABEL_THICKNESS = 2
VIEWPOINT_ARROW_TIP_LENGTH = 0.45
FRONT_ARROW_LENGTH_PX = 90
ARROW_OUTLINE_COLOR = (0, 0, 0)
ARROW_OUTLINE_EXTRA_THICKNESS = 2


def _as_numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _convex_hull(px, py, min_points=3):
    if len(px) < min_points:
        return None
    points = np.stack([px, py], axis=1).astype(np.int32)
    hull = cv2.convexHull(points.reshape(-1, 1, 2))
    return hull.reshape(-1, 2) if hull is not None and len(hull) >= 3 else None


def draw_outlined_arrow(
    img: np.ndarray,
    start_pt: Tuple[int, int],
    end_pt: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int,
    tip_length: float = VIEWPOINT_ARROW_TIP_LENGTH,
    outline_color: Tuple[int, int, int] = ARROW_OUTLINE_COLOR,
    outline_extra_thickness: int = ARROW_OUTLINE_EXTRA_THICKNESS,
) -> None:
    base_thickness = max(1, int(thickness))
    outline_thickness = max(base_thickness + int(outline_extra_thickness), base_thickness + 1)
    for stroke_color, stroke_width in ((outline_color, outline_thickness), (color, base_thickness)):
        cv2.arrowedLine(
            img, start_pt, end_pt, stroke_color, stroke_width,
            line_type=cv2.LINE_AA, tipLength=float(tip_length),
        )

def build_marked_object_contour_specs(
    scan_data: Dict[str, Any],
    object_ids: Sequence[int],
    width: int,
    height: int,
    min_points: int = 16,
    contour_min_points: int = 6,
) -> List[Dict[str, Any]]:
    room_points = np.asarray(scan_data.get("room_points", []), dtype=np.float32)
    if room_points.ndim != 2 or room_points.shape[0] == 0 or room_points.shape[1] < 2:
        return []

    all_obj_ids = [int(x) for x in scan_data.get("obj_ids", [])]
    pred_locs = np.asarray(scan_data.get("pred_locs", []), dtype=np.float32)
    pcds = scan_data.get("pcds", [])
    if len(all_obj_ids) == 0:
        return []

    obj_to_idx = {int(obj_id): idx for idx, obj_id in enumerate(all_obj_ids)}
    contour_source = str(scan_data.get("contour_source", "auto") or "auto").strip().lower()
    bounds = _scene_xy_bounds(scan_data)
    if bounds is None:
        return []
    min_xy, max_xy = bounds
    contour_specs: List[Dict[str, Any]] = []

    for obj_id in dict.fromkeys(map(int, object_ids)):
        idx = obj_to_idx.get(obj_id)
        if idx is None:
            continue

        contour_pts: Optional[np.ndarray] = None

        if contour_source == "real_mask" and 0 <= obj_id < len(pcds):
            raw_source = pcds[obj_id]

            def compute_contour(raw_source=raw_source, min_xy=min_xy, max_xy=max_xy):
                raw_pts = _as_numpy(raw_source)
                if raw_pts.ndim != 2 or raw_pts.shape[0] < int(min_points) or raw_pts.shape[1] < 2:
                    return None
                obj_xy = np.asarray(raw_pts[:, :2], dtype=np.float32)
                px, py, _, _ = project_xy_to_canvas(obj_xy, width, height, min_xy=min_xy, max_xy=max_xy)
                return _convex_hull(px, py, int(contour_min_points))

            contour_pts = _OBJECT_CONTOUR_CACHE.get_or_compute(
                (raw_source, scan_data.get("room_points", [])),
                (int(obj_id), int(width), int(height), int(min_points), int(contour_min_points)),
                compute_contour,
            )

        if contour_pts is None:
            if pred_locs.ndim != 2 or pred_locs.shape[1] < 5 or idx >= len(pred_locs):
                raise ValueError(f"Missing proposal box for object {obj_id}")
            loc = pred_locs[idx]
            center_x = float(loc[0])
            center_y = float(loc[1])
            half_x = max(0.03, float(abs(loc[3])) * 0.5)
            half_y = max(0.03, float(abs(loc[4])) * 0.5)

            corners_xy = np.asarray(
                [
                    [center_x - half_x, center_y - half_y],
                    [center_x + half_x, center_y - half_y],
                    [center_x + half_x, center_y + half_y],
                    [center_x - half_x, center_y + half_y],
                ],
                dtype=np.float32,
            )
            px, py, _, _ = project_xy_to_canvas(corners_xy, width, height, min_xy=min_xy, max_xy=max_xy)
            contour_pts = np.stack([px, py], axis=1).astype(np.int32)

        contour_specs.append({"obj_id": obj_id, "contour": contour_pts.astype(int).tolist()})

    return contour_specs

def build_object_color_map_from_scan(
    scan_data: Dict[str, Any],
    object_ids: Sequence[int],
) -> Dict[int, Tuple[int, int, int]]:
    """Map scene IDs to BGR using the point layout of each dataset."""
    requested = list(dict.fromkeys(map(int, object_ids)))
    if not requested:
        return {}

    def compute():
        rows = {int(obj_id): row for row, obj_id in enumerate(scan_data["obj_ids"])}
        colors = scan_data.get("colors", [])
        pcds = scan_data.get("pcds", [])
        color_map = {}
        for obj_id in rows:
            if scan_data["contour_source"] == "real_mask":
                # Nr3D's mean color array is indexed by ScanNet instance ID.
                if not 0 <= obj_id < len(colors):
                    continue
                rgb = _as_numpy(colors[obj_id]).reshape(-1)[:3]
                if rgb.size and np.max(rgb) <= 1.5:
                    rgb = rgb * 255.0
            else:
                # ScanRefer stores normalized [x,y,z,height,r,g,b] in proposal order.
                row = rows[obj_id]
                if row >= len(pcds):
                    continue
                points = _as_numpy(pcds[row])
                if points.ndim != 2 or points.shape[1] < 7 or not len(points):
                    continue
                rgb = (np.median(points[:, 4:7], axis=0) + 1.0) * 127.5
            if rgb.shape == (3,) and np.isfinite(rgb).all():
                color_map[obj_id] = tuple(np.clip(rgb[::-1], 0, 255).astype(int).tolist())
        return color_map

    full_map = _COLOR_MAP_CACHE.get_or_compute(
        (
            scan_data.get("pcds"),
            scan_data.get("colors"),
            scan_data.get("obj_ids"),
            scan_data.get("contour_source"),
        ),
        (),
        compute,
    )
    return {obj_id: full_map[obj_id] for obj_id in requested if obj_id in full_map}

def enhance_bgr_color(
    bgr: Tuple[int, int, int],
    sat_scale: float = WITHOUT_PC_COLOR_ENHANCE_SAT,
    val_scale: float = WITHOUT_PC_COLOR_ENHANCE_VAL,
) -> Tuple[int, int, int]:
    patch = np.zeros((1, 1, 3), dtype=np.uint8)
    patch[0, 0] = [int(bgr[0]), int(bgr[1]), int(bgr[2])]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[0, 0, 1] = np.clip(hsv[0, 0, 1] * float(sat_scale), 0.0, 255.0)
    hsv[0, 0, 2] = np.clip(hsv[0, 0, 2] * float(val_scale), 0.0, 255.0)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)[0, 0]
    return (int(out[0]), int(out[1]), int(out[2]))

def _room_pixels_and_hull(scan_data: Dict[str, Any], width: int, height: int):
    original = scan_data.get("room_points", [])

    def compute():
        points = np.asarray(original, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] < 2:
            return None
        px, py, _, _ = project_xy_to_canvas(points[:, :2], width, height)
        return px, py, _convex_hull(px, py)

    return _ROOM_HULL_CACHE.get_or_compute((original,), (int(width), int(height)), compute)


def build_room_boundary_contour(
    scan_data: Dict[str, Any],
    width: int,
    height: int,
) -> Optional[List[List[int]]]:
    geometry = _room_pixels_and_hull(scan_data, width, height)
    if geometry is None:
        return None
    hull = geometry[2]
    return None if hull is None else hull.tolist()

def build_object_annotation_specs(
    object_ids: Sequence[int],
    object_pixels: Sequence[Tuple[int, int]],
    candidate_ids: Sequence[int],
    anchor_ids: Sequence[int],
    label_map: Dict[int, str],
    relation_anchor_ids: Optional[Sequence[int]] = None,
    viewpoint_anchor_ids: Optional[Sequence[int]] = None,
) -> List[Dict[str, Any]]:
    candidate_set = {int(x) for x in candidate_ids}
    anchor_set = {int(x) for x in anchor_ids}
    relation_anchor_set = {int(x) for x in (relation_anchor_ids or [])}
    viewpoint_anchor_set = {int(x) for x in (viewpoint_anchor_ids or [])}

    annotations: List[Dict[str, Any]] = []
    seen_obj_ids = set()
    for obj_id, pixel in zip(object_ids, object_pixels):
        obj_id = int(obj_id)
        if obj_id in seen_obj_ids:
            continue
        seen_obj_ids.add(obj_id)
        if obj_id in viewpoint_anchor_set:
            color = VIEWPOINT_ANCHOR_BOX_COLOR
            kind = "viewpoint_anchor"
            prefix = "vp_anchor "
        elif obj_id in relation_anchor_set:
            color = RELATION_ANCHOR_BOX_COLOR
            kind = "relation_anchor"
            prefix = "rel_anchor "
        elif obj_id in anchor_set or obj_id not in candidate_set:
            color = VIEWPOINT_ANCHOR_BOX_COLOR
            kind = "anchor"
            prefix = "anchor "
        else:
            color = (0, 0, 255)
            kind = "candidate"
            prefix = ""
        if kind != "candidate" and obj_id in candidate_set:
            color = TOPDOWN_OVERLAP_COLOR
            kind += "_candidate"

        category = str(label_map.get(obj_id, "object"))
        short_category = category if len(category) <= 14 else (category[:12] + "..")
        annotations.append(
            {
                "pixel": [int(pixel[0]), int(pixel[1])],
                "label": f"{prefix}{obj_id}({short_category})",
                "color": [int(color[0]), int(color[1]), int(color[2])],
                "kind": kind,
            }
        )
    return annotations


def label_box(origin, text_size, baseline, image_shape):
    """Clamp a text origin and return its padded background rectangle."""
    height, width = image_shape[:2]
    tw, th = text_size
    tx = int(np.clip(origin[0], 4, width - tw - 8))
    ty = int(np.clip(origin[1], th + 6, height - baseline - 6))
    return tx, ty, (tx - 4, ty - th - 4, tx + tw + 4, ty + baseline + 4)


def draw_text_label(image, label, placement, font_scale, thickness):
    """Draw the shared black background and white label text."""
    tx, ty, rect = placement
    cv2.rectangle(image, rect[:2], rect[2:], (0, 0, 0), thickness=-1)
    cv2.putText(image, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (255, 255, 255), thickness)


def draw_object_annotations(
    img: np.ndarray,
    annotations: Sequence[Dict[str, Any]],
    avoid_rects: Optional[Sequence[Tuple[int, int, int, int]]] = None,
) -> None:
    occupied_label_boxes: List[Tuple[int, int, int, int]] = []
    extra_avoid_rects: List[Tuple[int, int, int, int]] = [
        (int(r[0]), int(r[1]), int(r[2]), int(r[3]))
        for r in (avoid_rects or [])
        if isinstance(r, (list, tuple)) and len(r) >= 4
    ]

    def _rect_intersection_area(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> int:
        width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return width * height

    def _find_label_pos(
        x: int,
        y: int,
        tw: int,
        th: int,
        baseline: int,
    ) -> Tuple[int, int, Tuple[int, int, int, int]]:
        radii = [10, 18, 28, 40, 54, 70, 88, 108, 132]
        candidate_positions: List[Tuple[int, int, float]] = []
        for r in radii:
            candidate_positions.extend(
                [
                    (x + r, y - r, float(r)),
                    (x + r, y + r + th, float(r)),
                    (x - tw - r, y - r, float(r)),
                    (x - tw - r, y + r + th, float(r)),
                    (x - (tw // 2), y - r, float(r) + 4.0),
                    (x - (tw // 2), y + r + th, float(r) + 4.0),
                    (x + r, y + (th // 2), float(r) + 6.0),
                    (x - tw - r, y + (th // 2), float(r) + 6.0),
                ]
            )

        best = None
        best_score = float("inf")
        for tx0, ty0, dist_cost in candidate_positions:
            tx, ty, rect = label_box((tx0, ty0), (tw, th), baseline, img.shape)
            overlap_existing = sum(_rect_intersection_area(rect, box) for box in occupied_label_boxes)
            overlap_arrows = sum(_rect_intersection_area(rect, box) for box in extra_avoid_rects)
            score = float(overlap_existing * 10000 + overlap_arrows * 100 + dist_cost)
            if score < best_score:
                best_score = score
                best = (tx, ty, rect)
            if overlap_existing == 0 and overlap_arrows == 0:
                return tx, ty, rect

        # The fixed candidate list is nonempty; retain its first minimum on ties.
        return best

    for ann in annotations:
        px = int(ann["pixel"][0])
        py = int(ann["pixel"][1])
        if px < 0 or py < 0 or px >= img.shape[1] or py >= img.shape[0]:
            continue

        ann_color_raw = ann.get("color", [0, 0, 255])
        try:
            ann_color = (int(ann_color_raw[0]), int(ann_color_raw[1]), int(ann_color_raw[2]))
        except Exception:
            ann_color = (0, 0, 255)

        cv2.circle(img, (px, py), OBJECT_MARKER_RADIUS, ann_color, thickness=-1)
        cv2.circle(img, (px, py), OBJECT_MARKER_BORDER_RADIUS, (0, 0, 0), thickness=1)

        ann_label = str(ann["label"])
        (tw, th), baseline = cv2.getTextSize(
            ann_label,
            cv2.FONT_HERSHEY_SIMPLEX,
            OBJECT_LABEL_FONT_SCALE,
            OBJECT_LABEL_THICKNESS,
        )
        placement = _find_label_pos(px, py, tw, th, baseline)
        occupied_label_boxes.append(placement[2])
        draw_text_label(img, ann_label, placement, OBJECT_LABEL_FONT_SCALE, OBJECT_LABEL_THICKNESS)

def make_arrow_avoid_rect(
    start_pt: Tuple[int, int],
    end_pt: Tuple[int, int],
    width: int,
    height: int,
    padding: int = 14,
) -> Optional[Tuple[int, int, int, int]]:
    pad = max(0, int(padding))
    x1 = int(min(int(start_pt[0]), int(end_pt[0])) - pad)
    y1 = int(min(int(start_pt[1]), int(end_pt[1])) - pad)
    x2 = int(max(int(start_pt[0]), int(end_pt[0])) + pad)
    y2 = int(max(int(start_pt[1]), int(end_pt[1])) + pad)
    x1 = int(np.clip(x1, 0, max(0, int(width) - 1)))
    y1 = int(np.clip(y1, 0, max(0, int(height) - 1)))
    x2 = int(np.clip(x2, 0, max(0, int(width) - 1)))
    y2 = int(np.clip(y2, 0, max(0, int(height) - 1)))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)

def get_marked_object_color(
    obj_id: int,
    candidate_ids: Sequence[int],
    anchor_ids: Sequence[int],
) -> Tuple[int, int, int]:
    candidate_set = {int(x) for x in candidate_ids}
    anchor_set = {int(x) for x in anchor_ids}
    if int(obj_id) in candidate_set and int(obj_id) in anchor_set:
        return TOPDOWN_OVERLAP_COLOR
    if int(obj_id) in anchor_set:
        return VIEWPOINT_ANCHOR_BOX_COLOR
    if int(obj_id) in candidate_set:
        return (0, 0, 255)
    return (0, 255, 255)

def build_object_front_arrow_segments(
    scan_data: Dict[str, Any],
    scan_id: str,
    object_ids: Sequence[int],
    orientation_map: Dict[str, Any],
    width: int,
    height: int,
    arrow_length_px: int = FRONT_ARROW_LENGTH_PX,
    start_offset_px: int = 10,
) -> List[Tuple[int, Tuple[int, int], Tuple[int, int]]]:
    bounds = _scene_xy_bounds(scan_data)
    if bounds is None:
        return []
    min_xy, max_xy = bounds
    centers = get_predicted_object_centers_xy(scan_data, [int(x) for x in object_ids])

    segments: List[Tuple[int, Tuple[int, int], Tuple[int, int]]] = []
    for obj_id_raw in object_ids:
        obj_id = int(obj_id_raw)
        center = centers.get(obj_id)
        if center is None:
            continue
        front_xy = get_front_vector_xy(orientation_map, scan_id=scan_id, obj_id=obj_id)
        if front_xy is None:
            continue

        obj_xy = np.asarray(center, dtype=np.float32)[None, :]
        px_arr, py_arr, _, _ = project_xy_to_canvas(obj_xy, width, height, min_xy=min_xy, max_xy=max_xy)
        cx, cy = int(px_arr[0]), int(py_arr[0])

        image_front = np.asarray([front_xy[0], -front_xy[1]], dtype=np.float32)
        norm = float(np.linalg.norm(image_front))
        if norm < 1e-6:
            continue
        image_front = image_front / norm

        sx = int(np.clip(cx + image_front[0] * float(start_offset_px), 0, width - 1))
        sy = int(np.clip(cy + image_front[1] * float(start_offset_px), 0, height - 1))
        ex = int(np.clip(sx + image_front[0] * float(arrow_length_px), 0, width - 1))
        ey = int(np.clip(sy + image_front[1] * float(arrow_length_px), 0, height - 1))
        segments.append((int(obj_id), (int(sx), int(sy)), (int(ex), int(ey))))

    return segments
