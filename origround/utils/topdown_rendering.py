"""Render the two point-cloud-free top-down views used by OriGround."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from origround.utils.topdown_geometry import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    retreat_viewpoint_guidance_segment,
    rotate_canvas_to_selected_view,
    transform_pixel,
)
from origround.utils.topdown_scene import (
    VIEWPOINT_ARROW_TIP_LENGTH,
    build_object_color_map_from_scan,
    build_object_front_arrow_segments,
    draw_object_annotations,
    draw_outlined_arrow,
    enhance_bgr_color,
    get_marked_object_color,
    make_arrow_avoid_rect,
    TOPDOWN_ANCHOR_FRONT_COLOR,
)

BACKGROUND_COLOR = (205, 205, 205)
ROOM_BOUNDARY_COLOR = (80, 80, 80)
ANCHOR_CENTER_COLOR = (0, 255, 255)
COLOR_FILL_ALPHA = 0.62
CONTOUR_THICKNESS = 2
ROOM_BOUNDARY_THICKNESS = 2
FRONT_ARROW_THICKNESS = 5
VIEWPOINT_ARROW_THICKNESS = 6
ARROW_AVOID_PADDING = 14


def _transform_contour(
    points: Sequence[Sequence[int]],
    transform: Optional[Dict[str, Any]],
) -> Optional[np.ndarray]:
    transformed: List[List[int]] = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        x, y = int(point[0]), int(point[1])
        if transform is not None:
            x, y = transform_pixel((x, y), transform)
        transformed.append([x, y])
    if len(transformed) < 3:
        return None
    return np.asarray(transformed, dtype=np.int32).reshape(-1, 1, 2)


def _draw_object_contours(
    image: np.ndarray,
    *,
    contour_specs: Sequence[Dict[str, Any]],
    color_map: Dict[int, Tuple[int, int, int]],
    candidate_ids: Sequence[int],
    anchor_ids: Sequence[int],
    transform: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    # Transform each contour once for both the fill and the outline.
    contours = [
        (int(spec.get("obj_id", -1)), _transform_contour(spec.get("contour", []), transform))
        for spec in contour_specs
    ]
    if contour_specs and color_map:
        fill_overlay = image.copy()
        for obj_id, contour in contours:
            fill_color = color_map.get(obj_id)
            if contour is None or fill_color is None:
                continue
            cv2.fillPoly(fill_overlay, [contour], color=enhance_bgr_color(fill_color))
        image = cv2.addWeighted(
            fill_overlay,
            float(np.clip(COLOR_FILL_ALPHA, 0.0, 1.0)),
            image,
            1.0 - COLOR_FILL_ALPHA,
            0.0,
        )

    for obj_id, contour in contours:
        if contour is None:
            continue
        color = get_marked_object_color(
            obj_id,
            candidate_ids=candidate_ids,
            anchor_ids=anchor_ids,
        )
        cv2.polylines(image, [contour], isClosed=True, color=color, thickness=CONTOUR_THICKNESS)
    return image


def _draw_room_boundary(
    image: np.ndarray,
    room_boundary: Optional[Sequence[Sequence[int]]],
    transform: Optional[Dict[str, Any]] = None,
) -> None:
    if room_boundary is None or len(room_boundary) < 3:
        return
    contour = _transform_contour(room_boundary, transform)
    if contour is not None:
        cv2.polylines(
            image,
            [contour],
            isClosed=True,
            color=ROOM_BOUNDARY_COLOR,
            thickness=ROOM_BOUNDARY_THICKNESS,
        )


def _draw_anchor_arrows(
    image: np.ndarray,
    *,
    scan_data: Dict[str, Any],
    scan_id: str,
    anchor_ids: Sequence[int],
    candidate_ids: Sequence[int],
    orientation_map: Dict[str, Any],
    transform: Optional[Dict[str, Any]] = None,
) -> Tuple[
    List[Tuple[int, int, int, int]],
    List[Tuple[Tuple[int, int], Tuple[int, int]]],
]:
    avoid_rects: List[Tuple[int, int, int, int]] = []
    drawn_segments: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
    segments = build_object_front_arrow_segments(
        scan_data=scan_data,
        scan_id=scan_id,
        object_ids=[object_id for object_id in anchor_ids if object_id not in candidate_ids],
        orientation_map=orientation_map,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
    )
    for obj_id, start_pt, end_pt in segments:
        if transform is not None:
            start_pt = transform_pixel(start_pt, transform)
            end_pt = transform_pixel(end_pt, transform)
        draw_outlined_arrow(
            image,
            start_pt,
            end_pt,
            TOPDOWN_ANCHOR_FRONT_COLOR,
            FRONT_ARROW_THICKNESS,
            tip_length=VIEWPOINT_ARROW_TIP_LENGTH,
        )
        drawn_segments.append((start_pt, end_pt))
        rect = make_arrow_avoid_rect(
            start_pt=start_pt,
            end_pt=end_pt,
            width=int(image.shape[1]),
            height=int(image.shape[0]),
            padding=ARROW_AVOID_PADDING,
        )
        if rect is not None:
            avoid_rects.append(rect)
    return avoid_rects, drawn_segments


def _prepare_scene(contour_specs, object_annotations, scan_data, candidate_ids,
                   anchor_ids, room_boundary, viewpoint_hint=None):
    """Prepare the shared scene layers, optionally rotated into the selected view."""
    canvas = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), BACKGROUND_COLOR, dtype=np.uint8)
    transform = None
    if viewpoint_hint is not None:
        canvas, transform = rotate_canvas_to_selected_view(
            canvas, tuple(map(int, viewpoint_hint["viewpoint_pixel"])),
            tuple(map(int, viewpoint_hint["candidate_pixel"])),
            border_value=BACKGROUND_COLOR,
        )
        object_annotations = [
            {**ann, "pixel": list(transform_pixel(tuple(map(int, ann["pixel"])), transform))}
            for ann in object_annotations
        ]
    contour_ids = [int(spec.get("obj_id", -1)) for spec in contour_specs]
    canvas = _draw_object_contours(
        canvas, contour_specs=contour_specs,
        color_map=build_object_color_map_from_scan(scan_data, contour_ids),
        candidate_ids=candidate_ids, anchor_ids=anchor_ids, transform=transform,
    )
    _draw_room_boundary(canvas, room_boundary, transform)
    return canvas, object_annotations, transform


def _finish_image(canvas, annotations, avoid_rects, output_path):
    draw_object_annotations(canvas, annotations, avoid_rects=avoid_rects)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), canvas):
        raise OSError(f"Could not write top-down image: {output_path}")


def render_topdown_image(
    *,
    output_path: Path,
    contour_specs: Sequence[Dict[str, Any]],
    object_annotations: Sequence[Dict[str, Any]],
    scan_data: Dict[str, Any],
    scan_id: str,
    candidate_ids: Sequence[int],
    anchor_ids: Sequence[int],
    orientation_map: Dict[str, Any],
    show_anchor_orientation: bool,
    room_boundary: Optional[Sequence[Sequence[int]]],
    viewpoint_hint: Optional[Dict[str, Any]] = None,
) -> None:
    """Render a scene, optionally rotated with anchor and viewpoint guidance."""

    canvas, annotations, transform = _prepare_scene(
        contour_specs, object_annotations, scan_data, candidate_ids, anchor_ids,
        room_boundary, viewpoint_hint,
    )

    avoid_rects: List[Tuple[int, int, int, int]] = []
    front_segments = []
    if show_anchor_orientation or viewpoint_hint is not None:
        avoid_rects, front_segments = _draw_anchor_arrows(
            canvas,
            scan_data=scan_data,
            scan_id=scan_id,
            anchor_ids=anchor_ids,
            candidate_ids=candidate_ids,
            orientation_map=orientation_map,
            transform=transform,
        )
    if viewpoint_hint is not None:
        _draw_viewpoint_guidance(canvas, viewpoint_hint, transform, front_segments, avoid_rects)
    _finish_image(canvas, annotations, avoid_rects, output_path)


def _draw_viewpoint_guidance(canvas, viewpoint_hint, transform, front_segments, avoid_rects):
    """Add the viewer arrow and reserve its label-free area."""
    ref_x, ref_y = transform_pixel(tuple(map(int, viewpoint_hint["reference_pixel"])), transform)
    cand_x, cand_y = transform_pixel(tuple(map(int, viewpoint_hint["candidate_pixel"])), transform)
    vp_x, vp_y = transform_pixel(tuple(map(int, viewpoint_hint["viewpoint_pixel"])), transform)
    (vp_x, vp_y), (cand_x, cand_y) = retreat_viewpoint_guidance_segment(
        start_pt=(vp_x, vp_y),
        end_pt=(cand_x, cand_y),
        width=int(canvas.shape[1]),
        height=int(canvas.shape[0]),
        obstacle_segments=front_segments,
    )
    draw_outlined_arrow(
        canvas,
        (vp_x, vp_y),
        (cand_x, cand_y),
        (0, 255, 0),
        VIEWPOINT_ARROW_THICKNESS,
        tip_length=VIEWPOINT_ARROW_TIP_LENGTH,
    )
    viewpoint_rect = make_arrow_avoid_rect(
        start_pt=(vp_x, vp_y),
        end_pt=(cand_x, cand_y),
        width=int(canvas.shape[1]),
        height=int(canvas.shape[0]),
        padding=ARROW_AVOID_PADDING,
    )
    if viewpoint_rect is not None:
        avoid_rects.append(viewpoint_rect)

    cv2.circle(canvas, (ref_x, ref_y), 8, ANCHOR_CENTER_COLOR, thickness=-1)
    cv2.circle(canvas, (ref_x, ref_y), 10, (0, 0, 0), thickness=2)
    cv2.circle(canvas, (vp_x, vp_y), 9, (0, 255, 0), thickness=-1)
    cv2.circle(canvas, (vp_x, vp_y), 10, (0, 0, 0), thickness=1)
