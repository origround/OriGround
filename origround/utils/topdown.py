import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from origround.eval.symbolic import extract_anchor_categories
from origround.utils.topdown_geometry import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    build_viewpoint_hint,
    get_front_vector_xy,
    normalize_front_relation,
    project_object_ids_to_canvas_pixels,
)
from origround.utils.topdown_scene import (
    build_marked_object_contour_specs,
    build_object_annotation_specs,
    build_room_boundary_contour,
)
from origround.utils.topdown_rendering import render_topdown_image

FACING_PATTERN = re.compile(r"\bfacing\b", re.IGNORECASE)


@dataclass(frozen=True)
class TopdownRender:
    """Minimal in-memory handoff from rendering to VLM evaluation."""

    image_path: Optional[Path] = None
    anchor_ids: Tuple[int, ...] = ()
    is_viewpoint: bool = False


def load_orientation_map(orientation_path: Optional[str]) -> Dict[str, Any]:
    if not orientation_path:
        return {}
    path = Path(orientation_path)
    if not path.exists():
        print(f"[WARN] orientation file not found: {path}")
        return {}
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    return payload if isinstance(payload, dict) else {}


def is_facing_instruction(sentence: str) -> bool:
    return bool(FACING_PATTERN.search(str(sentence or "")))


def normalize_category_text(text: Any) -> str:
    raw = str(text or "").strip().lower()
    raw = re.sub(r"[^a-z0-9]+", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw


CATEGORY_SYNONYMS = {
    "loveseat": {"loveseat", "love seat", "couch", "sofa", "settee"},
    "love seat": {"loveseat", "love seat", "couch", "sofa", "settee"},
    "couch": {"couch", "sofa", "loveseat", "love seat", "settee"},
    "sofa": {"sofa", "couch", "loveseat", "love seat", "settee"},
    "settee": {"settee", "sofa", "couch", "loveseat", "love seat"},
}


def expand_category_aliases(text: Any) -> List[str]:
    normalized = normalize_category_text(text)
    if not normalized:
        return []
    expanded = set([normalized])
    alias_values = CATEGORY_SYNONYMS.get(normalized, set())
    for alias in alias_values:
        alias_norm = normalize_category_text(alias)
        if alias_norm:
            expanded.add(alias_norm)
    return sorted(expanded)


def is_viewpoint_instruction_sample(sample: Dict[str, Any], sentence: str) -> bool:
    if "is_viewpoint_instruction" in sample:
        value = sample.get("is_viewpoint_instruction")
        if isinstance(value, bool):
            return bool(value)
        text = str(value).strip().lower()
        return text in {"1", "true", "yes", "y"}
    return bool(is_facing_instruction(sentence))


def filter_candidate_ids_by_target_category(
    candidate_ids: Sequence[int],
    label_map: Dict[int, str],
    target_category: str,
) -> List[int]:
    target_aliases = expand_category_aliases(target_category)
    if not target_aliases:
        return [int(x) for x in candidate_ids]

    target_alias_set = set(target_aliases)
    target_tokens = {tok for alias in target_aliases for tok in alias.split(" ") if tok}
    filtered: List[int] = []
    for obj_id in candidate_ids:
        obj_id = int(obj_id)
        label_aliases = expand_category_aliases(label_map.get(obj_id, ""))
        if not label_aliases:
            continue
        label_alias_set = set(label_aliases)
        label_tokens = {tok for alias in label_aliases for tok in alias.split(" ") if tok}

        exact_match = bool(target_alias_set.intersection(label_alias_set))
        contains_match = any(
            (target_alias in label_alias) or (label_alias in target_alias)
            for target_alias in target_aliases
            for label_alias in label_aliases
        )
        token_match = any(tok in label_tokens for tok in target_tokens if len(tok) >= 3)

        if exact_match or contains_match or token_match:
            filtered.append(obj_id)

    return filtered


def resolve_anchor_ids(
    categories: Sequence[str],
    object_ids: Sequence[int],
    label_map: Dict[int, str],
    max_per_category: int = 2,
) -> List[int]:
    """Resolve ordered, de-duplicated category names to scene object IDs."""
    normalized_categories: List[str] = []
    seen_categories = set()
    for category in categories:
        text = str(category).strip()
        key = normalize_category_text(text)
        if key and key not in seen_categories:
            seen_categories.add(key)
            normalized_categories.append(text)

    resolved_ids: List[int] = []
    seen_ids = set()
    for category in normalized_categories:
        matches = filter_candidate_ids_by_target_category(
            candidate_ids=object_ids,
            label_map=label_map,
            target_category=category,
        )[:max_per_category]
        matches = [int(obj_id) for obj_id in matches]
        resolved_ids.extend(obj_id for obj_id in matches if obj_id not in seen_ids)
        seen_ids.update(matches)
    return resolved_ids


def extract_sentence_mentioned_object_ids(
    sentence: str,
    object_ids: Sequence[int],
    label_map: Dict[int, str],
) -> List[int]:
    text = str(sentence or "").lower()
    mentioned: List[int] = []
    seen = set()

    for obj_id in object_ids:
        obj_id = int(obj_id)
        label = str(label_map.get(obj_id, "")).strip().lower()
        if not label:
            continue

        tokens = [token for token in re.split(r"[^a-z0-9]+", label) if token]
        if not tokens:
            continue

        matched = False
        for token in tokens:
            if len(token) < 3:
                continue
            if re.search(rf"\b{re.escape(token)}\b", text):
                matched = True
                break

        if matched and obj_id not in seen:
            seen.add(obj_id)
            mentioned.append(obj_id)

    return mentioned


def render_evaluation_topdown(
    *,
    sample_index: int,
    sample: Dict[str, Any],
    scan_data: Dict[str, Any],
    label_map: Dict[int, str],
    orientation_map: Dict[str, Any],
    candidate_ids: Sequence[int],
    anchor_ids: Sequence[int],
    output_root: Path,
    include_orientation: bool,
) -> TopdownRender:
    sentence = str(sample.get("sentence", sample.get("caption", "")))
    scan_id = str(sample["scan_id"])
    is_viewpoint_instruction = include_orientation and is_viewpoint_instruction_sample(sample, sentence)

    candidate_ids = list(dict.fromkeys(int(x) for x in candidate_ids))

    out_dir = Path(output_root) / str(sample_index)
    out_dir.mkdir(parents=True, exist_ok=True)

    if len(candidate_ids) == 0:
        raise ValueError(f"No candidates for top-down rendering in {scan_id}")

    # The paper ablations render the complete symbolic shortlist. Category
    # labels remain annotations, not an additional candidate filter.
    relation_anchor_categories = extract_anchor_categories(sample.get("json_obj", {}))
    viewpoint_anchor_categories = sample.get("viewpoint_anchor_categories", [])
    if not isinstance(viewpoint_anchor_categories, list):
        viewpoint_anchor_categories = [viewpoint_anchor_categories]
    viewpoint_anchor_categories = [str(x) for x in viewpoint_anchor_categories if str(x).strip()]

    if is_viewpoint_instruction:
        raw_anchor_categories = list(viewpoint_anchor_categories)
    else:
        raw_anchor_categories = list(relation_anchor_categories + viewpoint_anchor_categories)

    all_scene_obj_ids = [int(x) for x in scan_data.get("obj_ids", [])]
    display_anchor_ids = resolve_anchor_ids(
        raw_anchor_categories,
        all_scene_obj_ids,
        label_map,
    )
    seen_anchor_ids = set(display_anchor_ids)

    for raw_obj_id in anchor_ids:
        obj_id = int(raw_obj_id)
        if obj_id not in seen_anchor_ids:
            seen_anchor_ids.add(obj_id)
            display_anchor_ids.append(obj_id)

    relation_anchor_ids_for_render = resolve_anchor_ids(
        relation_anchor_categories,
        all_scene_obj_ids,
        label_map,
    )

    viewpoint_anchor_ids = resolve_anchor_ids(
        viewpoint_anchor_categories,
        all_scene_obj_ids,
        label_map,
    )

    final_annotated_path = out_dir / "final_annotated.png"
    room_points = np.asarray(scan_data.get("room_points", []), dtype=np.float32)
    if room_points.ndim != 2 or room_points.shape[1] < 2 or room_points.shape[0] == 0:
        raise ValueError(f"No room geometry for top-down rendering in {scan_id}")

    anchor_groups = [*display_anchor_ids, *relation_anchor_ids_for_render, *viewpoint_anchor_ids]
    anchor_front_ids = list(dict.fromkeys(int(x) for x in anchor_groups))
    render_anchor_ids = anchor_front_ids
    render_object_ids = [*candidate_ids, *display_anchor_ids, *relation_anchor_ids_for_render, *viewpoint_anchor_ids]

    marked_object_ids = sorted(set([*candidate_ids, *display_anchor_ids, *relation_anchor_ids_for_render]))
    object_contours = build_marked_object_contour_specs(
        scan_data=scan_data,
        object_ids=marked_object_ids,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
    )
    room_boundary_contour = build_room_boundary_contour(
        scan_data=scan_data,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
    )

    object_pixels = project_object_ids_to_canvas_pixels(
        scan_data=scan_data,
        object_ids=render_object_ids,
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
    )
    object_annotations = build_object_annotation_specs(
        object_ids=render_object_ids,
        object_pixels=object_pixels,
        candidate_ids=candidate_ids,
        anchor_ids=render_anchor_ids,
        label_map=label_map,
        relation_anchor_ids=relation_anchor_ids_for_render,
        viewpoint_anchor_ids=viewpoint_anchor_ids,
    )

    def render(viewpoint_hint=None) -> TopdownRender:
        render_topdown_image(
            output_path=final_annotated_path,
            contour_specs=object_contours,
            object_annotations=object_annotations,
            scan_data=scan_data,
            scan_id=scan_id,
            candidate_ids=candidate_ids,
            anchor_ids=render_anchor_ids,
            orientation_map=orientation_map,
            show_anchor_orientation=bool(include_orientation),
            room_boundary=room_boundary_contour,
            viewpoint_hint=viewpoint_hint,
        )

        return TopdownRender(
            image_path=final_annotated_path,
            anchor_ids=tuple(anchor_front_ids),
            is_viewpoint=is_viewpoint_instruction,
        )

    if not is_viewpoint_instruction or not display_anchor_ids:
        return render()

    sentence_anchor_ids = extract_sentence_mentioned_object_ids(
        sentence=sentence,
        object_ids=viewpoint_anchor_ids,
        label_map=label_map,
    )
    reference_obj_id = None
    ordered_reference_anchors = [int(x) for x in sentence_anchor_ids] + [int(x) for x in viewpoint_anchor_ids]
    for anchor_id in dict.fromkeys(ordered_reference_anchors):
        if get_front_vector_xy(orientation_map, scan_id=scan_id, obj_id=int(anchor_id)) is not None:
            reference_obj_id = int(anchor_id)
            break
    if reference_obj_id is None:
        return render()

    viewpoint_anchor_front_relation = normalize_front_relation(sample.get("viewpoint_anchor_front_relation", "unknown"))
    preferred_policy = "same_front" if viewpoint_anchor_front_relation == "unknown" else viewpoint_anchor_front_relation

    viewpoint_hint = build_viewpoint_hint(
        scan_data=scan_data,
        scan_id=scan_id,
        reference_obj_id=int(reference_obj_id),
        focus_candidate_ids=candidate_ids,
        orientation_map=orientation_map,
        policy=str(preferred_policy),
        width=CANVAS_WIDTH,
        height=CANVAS_HEIGHT,
    )
    return render(viewpoint_hint)
