"""Common utilities shared by OriGround evaluation entry points."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from origround import PROJECT_ROOT
from origround.utils.records import atomic_output, read_jsonl
from origround.utils.model_io import (
    build_openai_client,
    load_project_dotenv,
    resolve_vlm_api_key,
)


ABLATION_CHOICES = ("symbolic", "images", "topdown", "full")


@dataclass(frozen=True)
class AblationConfig:
    """Runtime stages enabled by one paper ablation setting."""

    name: str
    use_vlm: bool
    use_topdown: bool
    use_orientation: bool


@dataclass(frozen=True)
class EvaluationRuntime:
    """Shared runtime resources for one evaluation run."""

    ablation: AblationConfig
    run_root: Path
    topdown_root: Path | None
    orientation_map: dict[str, Any]
    client: Any = None
    model_name: str | None = None


def resolve_ablation(name: str) -> AblationConfig:
    normalized = str(name or "symbolic").strip().lower()
    if normalized not in ABLATION_CHOICES:
        choices = ", ".join(ABLATION_CHOICES)
        raise ValueError(f"Unknown ablation '{name}'. Choose one of: {choices}")
    return AblationConfig(
        name=normalized,
        use_vlm=normalized != "symbolic",
        use_topdown=normalized in {"topdown", "full"},
        use_orientation=normalized == "full",
    )


def resolve_project_path(path_str: str | Path, project_root: str | Path) -> Path:
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path
    return Path(project_root) / path


def evaluation_parser(dataset):
    parser = argparse.ArgumentParser(description=f"Evaluate OriGround on {dataset}.")
    parser.add_argument("--features_path", required=True)
    parser.add_argument("--ablation", choices=ABLATION_CHOICES, default="symbolic")
    parser.add_argument("--sample-start", type=int, default=0)
    parser.add_argument("--sample-end", type=int)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--orientation_path", default=f"data/orientations/pred_ori_{dataset}.pt")
    return parser


def selected_records(path, start, end):
    records = read_jsonl(Path(path))
    end = len(records) if end is None else end
    if not 0 <= start < end <= len(records):
        raise ValueError(f"Expected a nonempty [start, end) within {len(records)} records, got [{start}, {end})")
    return records[start:end]


def load_scene_features(path):
    # Legacy feature builders saved defaultdict(dict) rather than a plain dict.
    if not hasattr(torch.serialization, "safe_globals"):
        return torch.load(path, weights_only=True, map_location="cpu")
    with torch.serialization.safe_globals([defaultdict, dict]):
        return torch.load(path, weights_only=True, map_location="cpu")


def prepare_evaluation_runtime(
    dataset_name: str,
    ablation_name: str,
    orientation_path: str | Path,
    *,
    timeout: float,
) -> EvaluationRuntime:
    """Initialize only the resources required by the selected ablation."""

    project_root = PROJECT_ROOT
    load_project_dotenv(project_root)
    ablation = resolve_ablation(ablation_name)
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_root = project_root / "outputs/evaluation" / dataset_name / f"{run_tag}_{ablation.name}"
    run_root.mkdir(parents=True, exist_ok=False)

    topdown_root = None
    if ablation.use_topdown:
        topdown_root = run_root / "topdown"
        topdown_root.mkdir(parents=True, exist_ok=True)

    orientation_map: dict[str, Any] = {}
    if ablation.use_orientation:
        from origround.utils.topdown import load_orientation_map

        resolved_path = resolve_project_path(orientation_path, project_root)
        orientation_map = load_orientation_map(str(resolved_path))
        if not orientation_map:
            raise ValueError(f"Full ablation requires a valid orientation file: {resolved_path}")

    client = None
    model_name = None
    if ablation.use_vlm:
        base_url = os.getenv("OPENAI_BASE_URL") or "https://dashscope.aliyuncs.com/compatible-mode/v1"
        model_name = (
            os.getenv("ORIGROUND_VLM_MODEL")
            or os.getenv("OPENAI_MODEL")
            or "qwen3-vl-plus"
        )
        api_key = resolve_vlm_api_key(
            explicit="",
            model_name=model_name,
            base_url=base_url,
        )
        client = build_openai_client(
            api_key=api_key,
            base_url=base_url,
            timeout=float(timeout),
        )

    return EvaluationRuntime(
        ablation=ablation,
        run_root=run_root,
        topdown_root=topdown_root,
        orientation_map=orientation_map,
        client=client,
        model_name=model_name,
    )


def empty_nr3d_metrics() -> dict[str, dict[str, int]]:
    return {
        name: {"correct": 0, "total": 0}
        for name in ("easy", "hard", "view_dependent", "view_independent", "overall")
    }


def build_nr3d_metadata_index(dataset: Any) -> dict[tuple[str, int, str], dict[str, bool]]:
    """Index split metadata by scene, target, and normalized sentence."""

    index = {}
    for item_id in range(len(dataset)):
        item = dataset[item_id]
        key = (
            str(item["scan_id"]),
            int(item["tgt_object_id"]),
            " ".join(str(item["sentence"]).strip().lower().split()),
        )
        metadata = {
            "is_hard": bool(item["is_hard"]),
            "is_view_dependent": bool(item["is_view_dependent"]),
        }
        if key in index and index[key] != metadata:
            raise ValueError(f"Conflicting Nr3D metadata for {key}")
        index[key] = metadata
    return index


def resolve_nr3d_metadata(
    record: Mapping[str, Any],
    metadata_index: Mapping[tuple[str, int, str], Mapping[str, bool]],
) -> Mapping[str, bool]:
    key = (
        str(record["scan_id"]),
        int(record["target_id"]),
        " ".join(str(record["sentence"]).strip().lower().split()),
    )
    if key not in metadata_index:
        raise KeyError(f"Nr3D metadata not found for {key}")
    return metadata_index[key]


def update_nr3d_metrics(
    metrics: dict[str, dict[str, int]],
    is_hard: bool,
    is_view_dependent: bool,
    field: str,
) -> None:
    for name in (
        "hard" if is_hard else "easy",
        "view_dependent" if is_view_dependent else "view_independent",
        "overall",
    ):
        metrics[name][field] += 1


SCANREFER_SUFFIXES = ("25", "50", "recall_topk_25", "recall_topk_50")


def empty_scanrefer_metrics() -> dict[str, dict[str, int]]:
    return {
        f"{group}_{suffix}": {"correct": 0, "total": 0}
        for suffix in SCANREFER_SUFFIXES
        for group in ("single", "multiple", "total")
    }


def update_scanrefer_metrics(
    metrics: dict[str, dict[str, int]],
    suffix: str,
    unique: bool,
    field: str,
) -> None:
    metrics[f"{'single' if unique else 'multiple'}_{suffix}"][field] += 1
    metrics[f"total_{suffix}"][field] += 1


def print_metrics(metrics: Mapping[str, Mapping[str, int]]) -> None:
    for name, values in metrics.items():
        correct = int(values["correct"])
        total = int(values["total"])
        accuracy = correct / total if total else 0.0
        print(name, correct, total, accuracy)


@dataclass
class EvaluationCoverage:
    evaluated: int = 0
    empty_shortlists: int = 0
    vlm_predictions: int = 0
    missing_candidate_panels: int = 0
    samples_without_panels: int = 0
    viewpoint_fallbacks: int = 0

    def observe(self, result, use_vlm):
        self.evaluated += 1
        self.viewpoint_fallbacks += int(result.used_viewpoint_fallback)
        if not result.candidates:
            self.empty_shortlists += 1
        elif use_vlm:
            self.missing_candidate_panels += len(result.candidates) - result.rendered_count
            if result.prediction is None:
                self.samples_without_panels += 1
            else:
                self.vlm_predictions += 1


def write_metric_summary(runtime, metrics, config, coverage):
    """Report aggregate accuracy and coverage for the selected records."""
    if runtime.ablation.use_vlm and not coverage.vlm_predictions:
        raise RuntimeError(f"No VLM predictions completed: {asdict(coverage)}")
    payload = {
        "metrics": {
            name: {**values, "accuracy": values["correct"] / values["total"] if values["total"] else None}
            for name, values in metrics.items()
        },
        "config": {**config, "model_name": runtime.model_name},
        "coverage": asdict(coverage),
    }
    output_path = runtime.run_root / "results.json"
    with atomic_output(output_path) as temporary:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print_metrics(metrics)
    if coverage.viewpoint_fallbacks:
        print(f"{coverage.viewpoint_fallbacks} records lacked parsed viewpoint fields. "
              "Full evaluation used text-based viewpoint detection for those records.")
    print(f"results {output_path}")
