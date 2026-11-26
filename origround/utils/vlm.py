from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from origround import PROJECT_ROOT
from origround.utils.masks import (
    MASK_FRAME_SIZE,
    bbox_area_cached as _bbox_area,
    centroid_from_mask as _centroid_from_mask,
    gather_frame_masks,
    mask_from_indices as _mask_from_indices,
    resolve_frame_path,
)
from origround.utils.model_io import (
    encode_image_base64,
    parse_vlm_response,
    render_prompt,
    resize_for_vlm,
)
from origround.utils.scene_cache import caches_enabled
from origround.utils.topdown_scene import draw_text_label, label_box

# Decoded RGB frames repeat across samples of one scene (top-2 views per
# object); 128 frames of 640x480 BGR are about 118 MB.
_FRAME_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_FRAME_CACHE_SIZE = 128


def _load_color_frame(frame_path: Path) -> np.ndarray:
    key = str(frame_path)
    if caches_enabled():
        cached = _FRAME_CACHE.get(key)
        if cached is not None:
            _FRAME_CACHE.move_to_end(key)
            return cached.copy()
    img = cv2.imread(key)
    if img is None:
        raise OSError(f"Cannot read ScanNet RGB frame: {frame_path}")
    if (img.shape[1], img.shape[0]) != MASK_FRAME_SIZE:
        img = cv2.resize(img, MASK_FRAME_SIZE, interpolation=cv2.INTER_AREA)
    if caches_enabled():
        _FRAME_CACHE[key] = img
        while len(_FRAME_CACHE) > _FRAME_CACHE_SIZE:
            _FRAME_CACHE.popitem(last=False)
        return img.copy()
    return img

VLM_LABEL_FONT_SCALE = float(os.environ.get("ORIGROUND_VLM_LABEL_FONT_SCALE", "0.85"))
VLM_LABEL_FONT_THICKNESS = int(os.environ.get("ORIGROUND_VLM_LABEL_FONT_THICKNESS", "3"))
VLM_CONTOUR_THICKNESS = int(os.environ.get("ORIGROUND_VLM_CONTOUR_THICKNESS", "6"))
VLM_CONTOUR_OUTLINE_THICKNESS = int(os.environ.get("ORIGROUND_VLM_CONTOUR_OUTLINE_THICKNESS", "3"))


def get_scannet_extracted_root() -> Path:
    """Resolve the frame root lazily so values loaded from ``.env`` take effect."""

    return Path(
        os.environ.get("ORIGROUND_SCANNET_ROOT", PROJECT_ROOT / "data/scannet/extracted")
    ).expanduser()


def get_top_two_full_frames(
    candidate_id: int,
    merged_indices: Dict[str, Dict[int, np.ndarray]],
) -> List[str]:
    frames = [name for name, masks in merged_indices.items() if candidate_id in masks]
    frames.sort(key=lambda name: _bbox_area(merged_indices[name][candidate_id]), reverse=True)
    if not frames:
        return []
    return (frames * 2)[:2]


def render_full_frame_with_boxes(
    img: np.ndarray,
    candidate_indices: np.ndarray,
    category_name: str,
    candidate_id: int,
    anchor_boxes: Optional[Sequence[Tuple[int, np.ndarray, str]]] = None,
) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    occupied_label_boxes: List[Tuple[int, int, int, int]] = []

    def _find_label_pos(
        cx: int, cy: int, text_w: int, text_h: int, baseline: int,
    ) -> Tuple[int, int, Tuple[int, int, int, int]]:
        offsets = [
            (10, -10),
            (12, 22),
            (-text_w - 12, -10),
            (-text_w - 14, 22),
            (16, -30),
            (16, 38),
            (-text_w - 20, -30),
            (-text_w - 20, 38),
        ]
        positions = []
        for dx, dy in offsets:
            position = label_box((cx + dx, cy + dy), (text_w, text_h), baseline, out.shape)
            rect = position[2]
            positions.append(position)
            if not any(rect[2] >= a and c >= rect[0] and rect[3] >= b and d >= rect[1]
                       for a, b, c, d in occupied_label_boxes):
                return positions[-1]
        return positions[0]

    objects = [(candidate_indices, f"{category_name} (ID {candidate_id})", (0, 0, 255))]
    objects.extend(
        (indices, f"anchor {category} (ID {obj_id})", (0, 215, 255))
        for obj_id, indices, category in (anchor_boxes or ())
        if int(obj_id) != int(candidate_id)
    )
    for indices, label, color in objects:
        mask = _mask_from_indices((h, w), indices)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(out, contours, -1, (255, 255, 255), thickness=VLM_CONTOUR_OUTLINE_THICKNESS)
            cv2.drawContours(out, contours, -1, color, thickness=VLM_CONTOUR_THICKNESS)

        cx, cy = _centroid_from_mask(mask, indices)
        (text_w, text_h), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            VLM_LABEL_FONT_SCALE,
            VLM_LABEL_FONT_THICKNESS,
        )
        position = _find_label_pos(cx, cy, text_w, text_h, baseline)
        occupied_label_boxes.append(position[2])
        draw_text_label(out, label, position, VLM_LABEL_FONT_SCALE, VLM_LABEL_FONT_THICKNESS)
    return out


def _resize_to_height(img: np.ndarray, target_height: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h == target_height:
        return img
    scale = float(target_height) / float(max(1, h))
    target_width = max(1, int(round(w * scale)))
    return cv2.resize(img, (target_width, target_height), interpolation=cv2.INTER_AREA)


def build_candidate_two_view_image(
    scan_id: str,
    candidate_id: int,
    category_name: str,
    merged_indices: Dict[str, Dict[int, np.ndarray]],
    anchor_object_ids: Optional[Sequence[int]] = None,
    object_label_map: Optional[Dict[int, str]] = None,
    target_height: int = 512,
) -> Optional[Image.Image]:
    top_two_frames = get_top_two_full_frames(candidate_id, merged_indices)
    if not top_two_frames:
        return None

    anchor_ids = set(anchor_object_ids or ()) - {candidate_id}
    if anchor_ids:
        anchor_masks = {
            name: {obj: mask for obj, mask in masks.items() if obj in anchor_ids}
            for name, masks in merged_indices.items()
        }
        has_anchor_in_selected_frames = any(
            anchor_masks.get(frame_name)
            for frame_name in top_two_frames
        )

        if not has_anchor_in_selected_frames:
            candidate_anchor_co_frames: List[Tuple[str, int, int]] = []
            for frame_name, obj_masks in merged_indices.items():
                if candidate_id not in obj_masks:
                    continue
                frame_anchor_masks = anchor_masks.get(frame_name, {})
                if not frame_anchor_masks:
                    continue

                candidate_area = _bbox_area(obj_masks[candidate_id])
                best_anchor_area = max(_bbox_area(mask) for mask in frame_anchor_masks.values())
                candidate_anchor_co_frames.append((frame_name, candidate_area, best_anchor_area))

            if candidate_anchor_co_frames:
                candidate_anchor_co_frames.sort(key=lambda item: (item[1], item[2]), reverse=True)
                best_anchor_frame = candidate_anchor_co_frames[0][0]
                if best_anchor_frame != top_two_frames[0]:
                    top_two_frames = [top_two_frames[0], best_anchor_frame]

    image_root = get_scannet_extracted_root() / scan_id / "color"
    columns = []
    for frame_name in top_two_frames:
        frame_path = resolve_frame_path(image_root, frame_name)
        img = _load_color_frame(frame_path)
        original = img.copy()
        indices = merged_indices[frame_name][candidate_id]
        anchor_boxes = []
        frame_anchor_indices = anchor_masks.get(frame_name, {}) if anchor_ids else {}
        for anchor_id, anchor_indices in frame_anchor_indices.items():
            category = str((object_label_map or {}).get(int(anchor_id), "object"))
            anchor_boxes.append((int(anchor_id), anchor_indices, category))

        rendered = render_full_frame_with_boxes(
            img=img,
            candidate_indices=indices,
            category_name=category_name,
            candidate_id=candidate_id,
            anchor_boxes=anchor_boxes,
        )
        for view in (original, rendered):
            for color, thickness in (((255, 255, 255), 3), ((20, 20, 20), 1)):
                cv2.putText(view, frame_name, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, thickness)
        columns.append(cv2.vconcat([_resize_to_height(view, target_height) for view in (original, rendered)]))

    stitched = cv2.hconcat(columns)
    stitched_rgb = cv2.cvtColor(stitched, cv2.COLOR_BGR2RGB)
    return Image.fromarray(stitched_rgb)


def build_candidate_images(
    scan_id: str,
    candidate_ids: Sequence[int],
    object_label_map: Dict[int, str],
    anchor_categories: Sequence[str] = (),
    anchor_object_ids: Sequence[int] = (),
    masks_root: Optional[Path] = None,
) -> Tuple[List[Image.Image], List[int]]:
    """Build VLM panels and resolve explicit/category-derived anchor IDs once."""
    explicit_anchor_ids: List[int] = []
    for obj_id in anchor_object_ids:
        try:
            explicit_anchor_ids.append(int(obj_id))
        except (TypeError, ValueError):
            continue
    explicit_anchor_ids = list(dict.fromkeys(explicit_anchor_ids))
    anchor_category_set = {str(category).strip().lower() for category in anchor_categories if str(category).strip()}
    category_anchor_ids = []
    if not explicit_anchor_ids:
        category_anchor_ids = [
            int(obj_id)
            for obj_id, label in object_label_map.items()
            if str(label).strip().lower() in anchor_category_set
        ]
    resolved_anchor_ids = list(dict.fromkeys([*explicit_anchor_ids, *category_anchor_ids]))

    merged_indices = gather_frame_masks(
        scan_id, [*candidate_ids, *resolved_anchor_ids], masks_root=masks_root,
    )
    images: List[Image.Image] = []
    rendered_ids: List[int] = []
    for candidate_id in candidate_ids:
        obj_id = int(candidate_id)
        image = build_candidate_two_view_image(
            scan_id=scan_id,
            candidate_id=obj_id,
            category_name=str(object_label_map.get(obj_id, "object")),
            merged_indices=merged_indices,
            anchor_object_ids=resolved_anchor_ids,
            object_label_map=object_label_map,
            target_height=512,
        )
        if image is None:
            continue
        images.append(resize_for_vlm(image))
        rendered_ids.append(obj_id)

    return images, rendered_ids


def _build_vlm_messages(prompt_text: str, images: Sequence[Image.Image]):
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                *[
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{encode_image_base64(image)}",
                            "detail": "high",
                        },
                    }
                    for image in images
                ],
            ],
        }
    ]


def query_vlm(
    *,
    client,
    model_name: str,
    scan_id: str,
    caption: str,
    candidates: Sequence[int],
    target_category: str,
    label_map: Dict[int, str],
    anchor_categories: Sequence[str],
    anchor_ids: Sequence[int],
    masks_root: Path,
    topdown=None,
) -> tuple[int | None, int]:
    """Return the prediction and number of usable candidate panels."""
    if not (masks_root / scan_id).is_dir():
        raise FileNotFoundError(f"Missing mask directory: {masks_root / scan_id}")
    images, rendered_ids = build_candidate_images(
        scan_id, candidates, label_map,
        anchor_categories, anchor_ids, masks_root,
    )
    if not images:
        return None, 0

    prompt = "vlm_visual_only"
    if topdown is not None:
        with Image.open(topdown.image_path) as image:
            images.insert(0, resize_for_vlm(image.convert("RGB")))
        prompt = "vlm_viewpoint" if topdown.is_viewpoint else "vlm_non_viewpoint"

    prompt_text = render_prompt(
        prompt, utterance=caption, target_category=target_category,
        candidates=str(rendered_ids),
    )
    completion = client.chat.completions.create(
        model=model_name, messages=_build_vlm_messages(prompt_text, images),
        temperature=0.1, top_p=0.2, stream=False,
    )
    response = completion.choices[0].message.content
    predicted_id, _, payload = parse_vlm_response(response)
    raw_id = payload.get("object id") if payload else None
    if (type(raw_id) not in (int, str)
            or not str(raw_id).strip().isdecimal()
            or predicted_id not in rendered_ids):
        raise ValueError(f"VLM response must select one of {rendered_ids} for {scan_id}")
    return predicted_id, len(rendered_ids)
