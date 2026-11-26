import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from origround import PROJECT_ROOT
from origround.data.adapters import Nr3DDataset, ScanReferDataset
from origround.eval.symbolic import iter_anchor_nodes
from origround.spatial_relations.base import DEVICE
from origround.spatial_relations.initial import CategoryConcept, ScanReferCategoryConcept, load_orientations
from origround.spatial_relations.non_orient import (
    Above,
    Below,
    Between as MiddleConcept,
    Far,
    Large,
    Low,
    Near,
    OnTheFloor,
    Small,
    Tall,
)
from origround.spatial_relations.orient import (
    AgainstTheWallOrient as AgainstTheWall,
    AtTheCornerOrient as AtTheCorner,
    Behind,
    Front,
    Left,
    Right,
)
from origround.utils.model_io import load_project_dotenv
from origround.utils.records import atomic_output, iter_records
from origround.utils.scene_cache import feature_caches_enabled

load_project_dotenv(PROJECT_ROOT)

RELATION_CLASSES = {
    "beside": Near,
    "near": Near,
    "next to": Near,
    "within": Near,
    "in": Near,
    "inside": Near,
    "close": Near,
    "closer": Near,
    "closest": Near,
    "far": Far,
    "farthest": Far,
    "opposite": Far,
    "furthest": Far,
    "corner": AtTheCorner,
    "against wall": AgainstTheWall,
    "above": Above,
    "on top": Above,
    "on the top": Above,
    "on": Above,
    "below": Below,
    "under": Below,
    "higher": Tall,
    "taller": Tall,
    "lower": Low,
    "beneath": Below,
    "on the floor": OnTheFloor,
    "smaller": Small,
    "shorter": Small,
    "larger": Large,
    "bigger": Large,
    "middle": MiddleConcept,
    "center": MiddleConcept,
    "between": MiddleConcept,
    "surrounded by": Near,
    "around": Near,
    "left": Left,
    "right": Right,
    "cross": Far,
    "across": Far,
    "front": Front,
    "in front of": Front,
    "back": Behind,
    "behind": Behind,
    "facing": Near,
    "with": Near,
    "attached": Near,
    "largest": Large,
    "highest": Tall,
    "upper": Tall,
    "longer": Large,
}

RELATION_OBJECT_COUNTS = {
    Near: 2,
    Far: 2,
    AgainstTheWall: 1,
    Above: 2,
    Below: 2,
    Tall: 1,
    Low: 1,
    Small: 1,
    Large: 1,
    MiddleConcept: 3,
    Left: 2,
    Right: 2,
    Front: 2,
    AtTheCorner: 1,
    OnTheFloor: 1,
    Behind: 2,
}

rel_num = {
    name: RELATION_OBJECT_COUNTS[relation_class] - 1
    for name, relation_class in RELATION_CLASSES.items()
}
ALL_VALID_RELATIONS = RELATION_CLASSES.keys()

ROOM_RELATIONS = {"corner", "against wall", "on the floor"}
ORIENTED_ROOM_RELATIONS = {"corner", "against wall"}
ORIENTED_BINARY_RELATIONS = {
    "left",
    "right",
    "front",
    "back",
    "behind",
    "in front of",
}


def required_concepts(program):
    """Visit the same anchor tree used during symbolic execution, including unary relations."""
    nodes = [program, *(anchor for _, anchor in iter_anchor_nodes(program))]
    for node in nodes:
        yield node["category"]
        for relation in node.get("relations", []):
            yield relation["relation_name"]


def _relation_constructor_args(
    concept_name: str,
    object_locations: torch.Tensor,
    room_points: torch.Tensor | None,
    orientation_args: tuple,
) -> tuple:
    if concept_name in ORIENTED_ROOM_RELATIONS:
        return (object_locations, room_points, *orientation_args)
    if concept_name in ROOM_RELATIONS:
        return object_locations, room_points
    if concept_name in ORIENTED_BINARY_RELATIONS:
        return (object_locations, *orientation_args)
    if rel_num[concept_name] == 0:
        return object_locations, None
    return (object_locations,)


def get_all_features(scan_id, concept_names: list, dataset, dataset_type, label_type):
    scan_data = dataset.scans[scan_id]
    if len(scan_data["pred_locs"]) == 0:
        raise ValueError(f"{dataset_type} scene {scan_id} has no usable object boxes")
    all_concepts = {}
    if dataset_type == "scanrefer":
        category_concept = ScanReferCategoryConcept(scan_data, label_type=label_type)
    elif dataset_type == "nr3d":
        category_concept = CategoryConcept(scan_data, label_type=label_type)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_type}")

    object_locations = torch.from_numpy(np.vstack(scan_data["pred_locs"])).to(DEVICE)
    room_points = None
    orientation_args = ()
    if set(concept_names) & (ORIENTED_BINARY_RELATIONS | ORIENTED_ROOM_RELATIONS):
        id_key = "selected_idx" if dataset_type == "scanrefer" else "obj_ids"
        orientation_args = (scan_id, scan_data[id_key], load_orientations(dataset_type))

    # Aliases of one relation class share identical constructor arguments
    # within a scene; compute each (class, args) once and hand every alias an
    # independent copy so downstream mutation and file layout stay unchanged.
    relation_cache: dict = {}
    for concept_name in concept_names:
        if concept_name not in ALL_VALID_RELATIONS:
            all_concepts[concept_name] = category_concept.forward(concept_name)
            continue

        if concept_name in ROOM_RELATIONS and room_points is None:
            room_points = torch.from_numpy(scan_data["room_points"]).to(DEVICE)

        relation_class = RELATION_CLASSES[concept_name]
        constructor_args = _relation_constructor_args(
            concept_name,
            object_locations,
            room_points,
            orientation_args,
        )
        if feature_caches_enabled():
            cache_key = (relation_class, tuple(id(arg) for arg in constructor_args))
            if cache_key not in relation_cache:
                relation_cache[cache_key] = (
                    relation_class(*constructor_args).forward().float()
                )
            all_concepts[concept_name] = relation_cache[cache_key].clone()
        else:
            all_concepts[concept_name] = relation_class(*constructor_args).forward().float()

    if dataset_type == "nr3d" and label_type == "pred":
        all_concepts["__pred_labels__"] = list(category_concept.pred_class_list)
    return all_concepts


def compute_all_features(args):
    if args.dataset not in {"nr3d", "scanrefer"}:
        raise ValueError(f"Unsupported dataset: {args.dataset}")
    scanrefer = args.dataset == "scanrefer"
    if scanrefer and args.label == "gt":
        raise ValueError("ScanRefer requires predicted labels")
    record_path = Path(args.scanrefer_json_path if scanrefer else args.jsonl_path)
    concepts_by_scene = defaultdict(set)
    for record in iter_records(record_path):
        scan_id = record["scan_id"]
        program = record["json_obj"]
        concepts_by_scene[scan_id].update(required_concepts(program))
    if not concepts_by_scene:
        raise ValueError(f"No symbolic records in {record_path}")

    if scanrefer:
        dataset = ScanReferDataset(json_path=record_path)
        filename = "scanrefer_features_per_scene.pth"
    else:
        dataset = Nr3DDataset(label_type=args.label, scan_ids=concepts_by_scene)
        filename = f"nr3d_features_per_scene_{args.label}_label.pth"

    features = {}
    for scan_id, concept_names in tqdm(concepts_by_scene.items()):
        features[scan_id] = get_all_features(scan_id, concept_names, dataset, args.dataset, args.label)

    output_dir = Path(args.output)
    with atomic_output(output_dir / filename) as temporary:
        torch.save(features, temporary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["scanrefer", "nr3d"],
        default="scanrefer",
    )
    parser.add_argument("--output", type=str, default="data/relation_features")
    parser.add_argument("--label", type=str, choices=["pred", "gt"], default="pred")
    parser.add_argument(
        "--jsonl_path",
        type=str,
        default="data/symbolic_exp/nr3d_view.jsonl",
        help="NR3D symbolic/view-full jsonl used when --dataset nr3d",
    )
    parser.add_argument(
        "--scanrefer_json_path",
        type=str,
        default="data/symbolic_exp/scanrefer_view.jsonl",
        help="ScanRefer symbolic JSONL used when --dataset scanrefer",
    )
    compute_all_features(parser.parse_args())
