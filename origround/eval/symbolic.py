"""Shared recursive executor for OriGround symbolic programs.

The original research code carried near-identical ``parse`` implementations in
multiple evaluation and visualization modules.  Keeping the recursion here
ensures that feature evaluation, metric computation, and prompt visualization
all interpret a symbolic program in exactly the same way.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import torch


NEUTRAL_CATEGORIES = frozenset({"corner", "middle", "room", "center"})


def iter_anchor_nodes(json_obj: Any) -> Iterator[tuple[str, Mapping[str, Any]]]:
    """Yield ``(relation_name, anchor_node)`` pairs in traversal order."""

    def visit(node: Any) -> Iterator[tuple[str, Mapping[str, Any]]]:
        if not isinstance(node, Mapping):
            return
        relations = node.get("relations", [])
        if not isinstance(relations, Sequence) or isinstance(relations, (str, bytes)):
            return
        for relation in relations:
            if not isinstance(relation, Mapping):
                continue
            relation_name = str(relation.get("relation_name", "relation"))
            for anchor in _relation_objects(relation):
                yield relation_name, anchor
                yield from visit(anchor)

    yield from visit(json_obj)


def extract_anchor_categories(json_obj: Any) -> list[str]:
    """Return de-duplicated anchor categories in traversal order."""

    categories: list[str] = []
    seen: set[str] = set()
    for _, anchor in iter_anchor_nodes(json_obj):
        category = anchor.get("category", anchor.get("label"))
        if not category:
            continue
        key = str(category).strip().lower()
        if key and key not in seen:
            seen.add(key)
            categories.append(str(category))
    return categories


def resolve_anchor_objects(
    json_obj: Any,
    score_anchor: Callable[[Mapping[str, Any]], torch.Tensor],
    index_to_object_ids: Sequence[int],
    max_items: int | None = 3,
) -> list[dict[str, Any]]:
    """Resolve symbolic anchor nodes to scene object IDs."""

    resolved: list[dict[str, Any]] = []
    for relation_name, anchor in iter_anchor_nodes(json_obj):
        try:
            scores = score_anchor(anchor)
            if not torch.is_tensor(scores) or scores.numel() == 0:
                continue
            top_index = int(torch.argmax(scores).item())
            if top_index < 0 or top_index >= len(index_to_object_ids):
                continue
            resolved.append(
                {
                    "relation": relation_name,
                    "category": str(anchor.get("category", "object")),
                    "obj_id": int(index_to_object_ids[top_index]),
                    "score": float(scores[top_index].item()),
                }
            )
        except Exception:
            # One unresolved anchor must not discard the complete sample.
            continue

    best_by_object: dict[int, dict[str, Any]] = {}
    for item in sorted(resolved, key=lambda value: value["score"], reverse=True):
        best_by_object.setdefault(int(item["obj_id"]), item)
    result = list(best_by_object.values())
    return result if max_items is None else result[:max_items]


def _first_tensor(concepts: Mapping[str, Any]) -> torch.Tensor:
    for value in concepts.values():
        if torch.is_tensor(value) and value.ndim >= 1:
            return value
    raise ValueError("all_concepts does not contain a tensor")


def _relation_objects(relation: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    raw_objects = relation.get("anchors", relation.get("objects", []))
    if isinstance(raw_objects, Mapping):
        raw_objects = [raw_objects]
    if not isinstance(raw_objects, Sequence) or isinstance(raw_objects, (str, bytes)):
        return []
    return [item for item in raw_objects if isinstance(item, Mapping)]


def execute_symbolic_program(
    json_obj: Mapping[str, Any],
    all_concepts: Mapping[str, Any],
    relation_arities: Mapping[str, int],
    valid_ids: torch.Tensor | Sequence[int] | None = None,
    *,
    device: torch.device | str | None = None,
    max_depth: int = 32,
) -> torch.Tensor:
    """Evaluate a parsed spatial program into one score per valid object.

    ``relation_arities`` uses the convention already present in OriGround:
    ``0`` for unary, ``1`` for binary, and ``2`` for ternary relations.  The
    function never mutates ``json_obj``; this matters because the same parse is
    reused by evaluation, visualization, and resume workflows.
    """

    if not isinstance(json_obj, Mapping):
        raise TypeError("json_obj must be a mapping")

    reference = _first_tensor(all_concepts)
    resolved_device = torch.device(device) if device is not None else reference.device

    if valid_ids is None:
        object_count = int(reference.shape[0])
        ids = torch.arange(object_count, device=resolved_device)
    else:
        ids = torch.as_tensor(valid_ids, dtype=torch.long, device=resolved_device)
        if ids.ndim != 1:
            raise ValueError("valid_ids must be one-dimensional")

    score_dtype = reference.dtype if reference.is_floating_point() else torch.float32

    def neutral_scores() -> torch.Tensor:
        return torch.ones((len(ids),), device=resolved_device, dtype=score_dtype)

    def execute(node: Mapping[str, Any], depth: int) -> torch.Tensor:
        if depth > max_depth:
            raise ValueError(f"symbolic program exceeds max_depth={max_depth}")

        final_scores = neutral_scores()
        category = node.get("category")
        if category in NEUTRAL_CATEGORIES:
            return final_scores
        if category in relation_arities:
            raise NotImplementedError("a relation cannot be used as an object category")

        appearance = all_concepts.get(category)
        if not torch.is_tensor(appearance) or appearance.ndim != 1:
            return final_scores
        final_scores = torch.minimum(final_scores, appearance.to(resolved_device)[ids])

        relations = node.get("relations", [])
        if not isinstance(relations, Sequence) or isinstance(relations, (str, bytes)):
            return final_scores

        for relation in relations:
            if not isinstance(relation, Mapping):
                continue

            relation_name = relation.get("relation_name")
            arity = relation_arities.get(relation_name)
            relation_tensor = all_concepts.get(relation_name)
            if arity is None or not torch.is_tensor(relation_tensor):
                continue

            relation_tensor = relation_tensor.to(resolved_device)
            objects = _relation_objects(relation)

            if arity == 0:
                relation_scores = relation_tensor[ids]
            elif arity == 1:
                restricted = relation_tensor[ids, :][:, ids]
                if objects:
                    anchor_scores = execute(objects[0], depth + 1)
                else:
                    fallback = dict(node)
                    fallback["relations"] = []
                    fallback.pop("color", None)
                    fallback.pop("shape", None)
                    anchor_scores = execute(fallback, depth + 1)
                relation_scores = restricted @ anchor_scores
            elif arity == 2:
                restricted = relation_tensor[ids, :, :][:, ids, :][:, :, ids]
                if not objects:
                    fallback = dict(node)
                    fallback["relations"] = []
                    anchor_a = execute(fallback, depth + 1)
                    anchor_b = anchor_a
                elif len(objects) == 1:
                    anchor_a = execute(objects[0], depth + 1)
                    anchor_b = anchor_a
                elif len(objects) == 2:
                    anchor_a = execute(objects[0], depth + 1)
                    anchor_b = execute(objects[1], depth + 1)
                else:
                    raise NotImplementedError("relations with more than two anchors are unsupported")
                relation_scores = torch.einsum("ijk,j,k->i", restricted, anchor_a, anchor_b)
            else:
                raise NotImplementedError(f"unsupported relation arity: {arity}")

            relation_scores = torch.softmax(relation_scores, dim=0)
            if relation.get("negative") is True:
                relation_scores = relation_scores.max() - relation_scores
            final_scores = final_scores * relation_scores

        return final_scores

    return execute(json_obj, depth=0)
