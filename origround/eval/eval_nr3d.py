"""Evaluate Nr3D object-ID accuracy and its standard splits."""

from pathlib import Path

from tqdm import tqdm

from origround.data.adapters import Nr3DDataset
from origround.eval.grounding import ground_sample
from origround.utils.evaluation import (
    EvaluationCoverage, build_nr3d_metadata_index, empty_nr3d_metrics,
    evaluation_parser, load_scene_features, prepare_evaluation_runtime,
    resolve_nr3d_metadata, selected_records, update_nr3d_metrics, write_metric_summary,
)


def eval_nr3d(args):
    records = selected_records(args.jsonl_path, args.sample_start, args.sample_end)
    dataset = Nr3DDataset(label_type=args.label_type, scan_ids={r["scan_id"] for r in records})
    metadata = build_nr3d_metadata_index(dataset)
    features = load_scene_features(args.features_path)
    runtime = prepare_evaluation_runtime("nr3d", args.ablation, args.orientation_path, timeout=120)
    metrics = empty_nr3d_metrics()
    coverage = EvaluationCoverage()

    for index, record in enumerate(tqdm(records, desc="nr3d-eval"), start=args.sample_start):
        scan_id = record["scan_id"]
        result = ground_sample(
            dataset_name="nr3d", sample_index=index, record=record,
            scene=dataset.scans[scan_id], features=features[scan_id], runtime=runtime,
            top_k=args.top_k, label_type=args.label_type, mask_root=Path("data/nr3d_masks"),
            threshold=args.threshold if runtime.ablation.use_vlm else None,
        )
        coverage.observe(result, runtime.ablation.use_vlm)
        split = resolve_nr3d_metadata(record, metadata)
        update_nr3d_metrics(metrics, split["is_hard"], split["is_view_dependent"], "total")
        if result.prediction == int(record["target_id"]):
            update_nr3d_metrics(metrics, split["is_hard"], split["is_view_dependent"], "correct")

    write_metric_summary(runtime, metrics, vars(args), coverage)


def parse_args():
    parser = evaluation_parser("nr3d")
    parser.add_argument("--jsonl_path", default="data/symbolic_exp/nr3d_view.jsonl")
    parser.add_argument("--label_type", choices=["pred", "gt"], default="pred")
    parser.add_argument("--threshold", type=float, default=0.0)
    return parser.parse_args()


if __name__ == "__main__":
    eval_nr3d(parse_args())
