"""Evaluate ScanRefer proposal recall and final grounding at IoU 0.25 and 0.50."""

from pathlib import Path

from tqdm import tqdm

from origround.data.adapters import ScanReferDataset
from origround.eval.grounding import ground_sample
from origround.utils.evaluation import (
    EvaluationCoverage, empty_scanrefer_metrics, evaluation_parser, load_scene_features,
    prepare_evaluation_runtime, selected_records, update_scanrefer_metrics, write_metric_summary,
)
from origround.utils.geometry import axis_aligned_box_iou, construct_bbox_corners


def score_scanrefer(metrics, result, scene, target_id):
    # GT instance IDs and predicted proposal IDs refer to distinct namespaces.
    target_index = list(scene["obj_ids"]).index(target_id)
    target_box = scene["inst_locs"][target_index]
    target_corners = construct_bbox_corners(target_box[:3], target_box[3:])
    unique = scene["label_count"][scene["inst_labels"][target_id]] == 1
    ious = {}
    for row, proposal in zip(result.indices, result.candidates):
        box = scene["pred_locs"][row]
        ious[proposal] = axis_aligned_box_iou(construct_bbox_corners(box[:3], box[3:]), target_corners)
    for suffix, threshold in (("25", 0.25), ("50", 0.50)):
        recall = f"recall_topk_{suffix}"
        update_scanrefer_metrics(metrics, suffix, unique, "total")
        update_scanrefer_metrics(metrics, recall, unique, "total")
        if max(ious.values(), default=0.0) >= threshold:
            update_scanrefer_metrics(metrics, recall, unique, "correct")
        if ious.get(result.prediction, 0.0) >= threshold:
            update_scanrefer_metrics(metrics, suffix, unique, "correct")


def eval_scanrefer(args):
    records = selected_records(args.scanrefer_json_path, args.sample_start, args.sample_end)
    dataset = ScanReferDataset(json_path=args.scanrefer_json_path, scan_ids={r["scan_id"] for r in records})
    features = load_scene_features(args.features_path)
    runtime = prepare_evaluation_runtime("scanrefer", args.ablation, args.orientation_path, timeout=180)
    metrics = empty_scanrefer_metrics()
    coverage = EvaluationCoverage()

    for index, record in enumerate(tqdm(records, desc="scanrefer-eval"), start=args.sample_start):
        scan_id = record["scan_id"]
        scene = dataset.scans[scan_id]
        result = ground_sample(
            dataset_name="scanrefer", sample_index=index, record=record,
            scene=scene, features=features[scan_id], runtime=runtime,
            top_k=args.top_k, label_type="pred", mask_root=Path(args.mask_root),
        )
        coverage.observe(result, runtime.ablation.use_vlm)
        score_scanrefer(metrics, result, scene, int(record["target_id"]))

    write_metric_summary(runtime, metrics, vars(args), coverage)


def parse_args():
    parser = evaluation_parser("scanrefer")
    parser.add_argument("--scanrefer_json_path", default="data/symbolic_exp/scanrefer_view.jsonl")
    parser.add_argument("--mask_root", default="data/scanrefer_masks")
    return parser.parse_args()


if __name__ == "__main__":
    eval_scanrefer(parse_args())
