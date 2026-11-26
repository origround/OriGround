"""Ground a parsed utterance before consulting its benchmark annotation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from origround.eval.symbolic import execute_symbolic_program, extract_anchor_categories, resolve_anchor_objects
from origround.spatial_relations.build_scene_features import ALL_VALID_RELATIONS, rel_num
from origround.utils.topdown import render_evaluation_topdown
from origround.utils.vlm import query_vlm


@dataclass
class GroundingResult:
    indices: list[int]
    candidates: list[int]
    prediction: int | None
    rendered_count: int = 0
    used_viewpoint_fallback: bool = False


def rank_candidates(scores, object_ids, top_k, threshold=None):
    if top_k < 1:
        raise ValueError("--top_k must be positive")
    if scores.ndim != 1 or scores.numel() != len(object_ids):
        raise ValueError("One symbolic score is required per scene object")
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite symbolic score")
    indices = scores.topk(min(top_k, len(object_ids))).indices.tolist()
    if indices and threshold is not None:
        ranked = scores[indices]
        maximum = ranked.max().item()
        normalized = ranked / maximum if maximum > 0 else ranked
        indices = [idx for idx, score in zip(indices, normalized.tolist()) if score > threshold]
    return indices, [int(object_ids[idx]) for idx in indices]


def scene_labels(scene, features, object_ids, label_type):
    labels = (scene["inst_labels"] if label_type == "gt" else
              scene.get("pred_labels", features.get("__pred_labels__")))
    if labels is not None and len(labels) == len(object_ids):
        return {int(object_id): str(label) for object_id, label in zip(object_ids, labels)}

    # Older Nr3D feature files have category scores indexed by proposal row.
    categories = [
        name for name, scores in features.items()
        if name not in ALL_VALID_RELATIONS and torch.is_tensor(scores)
        and scores.shape == (len(object_ids),)
    ]
    if not categories:
        return {int(object_id): "object" for object_id in object_ids}
    winners = torch.stack([features[name] for name in categories]).argmax(dim=0).tolist()
    return {int(object_id): categories[index] for object_id, index in zip(object_ids, winners)}


def ground_sample(*, dataset_name, sample_index, record, scene, features, runtime,
                  top_k, label_type, mask_root: Path, threshold=None):
    scanrefer = dataset_name == "scanrefer"
    object_ids = scene["selected_idx" if scanrefer else "obj_ids"]
    if len(scene["pred_locs"]) != len(object_ids):
        raise ValueError(f"Object IDs and boxes differ in {record['scan_id']}")
    program = record["json_obj"]

    def score(node):
        return execute_symbolic_program(node, features, rel_num)

    scores = score(program)
    indices, candidates = rank_candidates(scores, object_ids, top_k, threshold)
    if not candidates or not runtime.ablation.use_vlm:
        return GroundingResult(indices, candidates, candidates[0] if candidates else None)

    labels = scene_labels(scene, features, object_ids, label_type)
    anchors = resolve_anchor_objects(program, score, object_ids, max_items=None if scanrefer else 3)
    anchor_ids = [anchor["obj_id"] for anchor in anchors]
    topdown = None
    if runtime.ablation.use_topdown:
        topdown = render_evaluation_topdown(
            sample_index=sample_index, sample=record,
            scan_data={**scene, "obj_ids": object_ids, "contour_source": "pred_box" if scanrefer else "real_mask"},
            label_map=labels, orientation_map=runtime.orientation_map,
            candidate_ids=candidates, anchor_ids=anchor_ids, output_root=runtime.topdown_root,
            include_orientation=runtime.ablation.use_orientation,
        )
        anchor_ids = topdown.anchor_ids or anchor_ids

    prediction, rendered = query_vlm(
        client=runtime.client, model_name=runtime.model_name, scan_id=record["scan_id"],
        caption=record["caption" if scanrefer else "sentence"], candidates=candidates,
        target_category=program.get("category") or "object", label_map=labels,
        anchor_categories=extract_anchor_categories(program), anchor_ids=anchor_ids,
        masks_root=mask_root, topdown=topdown,
    )
    used_fallback = runtime.ablation.use_orientation and "is_viewpoint_instruction" not in record
    return GroundingResult(indices, candidates, prediction, rendered, used_fallback)
