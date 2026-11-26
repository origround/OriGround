"""Generate OriGround symbolic annotations as JSONL."""

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

from origround import PROJECT_ROOT
from origround.utils.model_io import (
    build_openai_client,
    load_project_dotenv,
    render_prompt,
    resolve_vlm_api_key,
)
from origround.utils.records import atomic_output, output_directory_lock, read_json, read_jsonl

load_project_dotenv(PROJECT_ROOT)

DEFAULT_INPUT_PATHS = {
    "nr3d": PROJECT_ROOT / "data/symbolic_exp/nr3d/nr3d_test.csv",
    "scanrefer": PROJECT_ROOT
    / "data/symbolic_exp/scanrefer/ScanRefer_filtered_val.json",
}
DEFAULT_OUTPUT_PATHS = {
    "nr3d": PROJECT_ROOT / "data/symbolic_exp/nr3d_view.jsonl",
    "scanrefer": PROJECT_ROOT / "data/symbolic_exp/scanrefer_view.jsonl",
}
DEFAULT_BASE_URL = os.environ.get(
    "OPENAI_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
)
DEFAULT_MODEL_NAME = os.environ.get(
    "ORIGROUND_VLM_MODEL",
    os.environ.get("OPENAI_MODEL", "qwen3-vl-plus"),
)
VALID_FRONT_RELATIONS = {
    "same_front",
    "opposite_front",
    "left_of_front",
    "right_of_front",
    "unknown",
}


def parse_json_object(text: str, stage_name: str) -> Dict[str, Any]:
    """Parse one JSON object, accepting common fenced model output."""

    text = str(text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1].strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{stage_name} returned invalid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{stage_name} must return one JSON object")
    return payload


def validate_symbolic_node(node: Any, path: str = "json_obj") -> None:
    """Validate the symbolic schema while leaving model values unchanged."""

    if not isinstance(node, dict):
        raise ValueError(f"{path} must be an object")
    if not isinstance(node.get("category"), str) or not node["category"].strip():
        raise ValueError(f"{path}.category must be a non-empty string")
    relations = node.get("relations")
    if not isinstance(relations, list):
        raise ValueError(f"{path}.relations must be a list")

    for relation_index, relation in enumerate(relations):
        relation_path = f"{path}.relations[{relation_index}]"
        if not isinstance(relation, dict):
            raise ValueError(f"{relation_path} must be an object")
        if not isinstance(relation.get("relation_name"), str):
            raise ValueError(f"{relation_path}.relation_name must be a string")
        objects = relation.get("objects")
        if not isinstance(objects, list):
            raise ValueError(f"{relation_path}.objects must be a list")
        if "negative" in relation and not isinstance(relation["negative"], bool):
            raise ValueError(f"{relation_path}.negative must be boolean")
        for object_index, child in enumerate(objects):
            validate_symbolic_node(child, f"{relation_path}.objects[{object_index}]")


def validate_viewpoint_response(payload: Dict[str, Any]) -> None:
    """Validate the stage-two schema without coercion or normalization."""

    required_types = {
        "is_viewpoint_instruction": bool,
        "viewpoint_extraction_reason": str,
        "viewpoint_anchor_phrases": list,
        "viewpoint_anchor_categories": list,
        "viewpoint_anchor_front_relation": str,
    }
    for key, expected_type in required_types.items():
        if not isinstance(payload.get(key), expected_type):
            raise ValueError(f"viewpoint response field {key!r} must be {expected_type.__name__}")

    for key in ("viewpoint_anchor_phrases", "viewpoint_anchor_categories"):
        if not all(isinstance(value, str) for value in payload[key]):
            raise ValueError(f"viewpoint response field {key!r} must contain only strings")
    if payload["viewpoint_anchor_front_relation"] not in VALID_FRONT_RELATIONS:
        raise ValueError("invalid viewpoint_anchor_front_relation")


def call_llm_json(
    prompt: str,
    model_name: str,
    client: Any,
    stage_name: str,
) -> Dict[str, Any]:
    if client is None:
        raise RuntimeError("LLM client is not initialized")
    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            top_p=0.1,
            stream=False,
        )
    except Exception as exc:
        raise RuntimeError(f"{stage_name} LLM request failed: {exc}") from exc

    raw = completion.choices[0].message.content if completion.choices else ""
    if not raw:
        raise RuntimeError(f"{stage_name} LLM returned empty content")
    return parse_json_object(raw, stage_name)


def call_llm_relation_parse(sentence: str, model_name: str, client: Any) -> Dict[str, Any]:
    payload = call_llm_json(
        prompt=render_prompt("semantic_parser", sentence=sentence),
        model_name=model_name,
        client=client,
        stage_name="relation_parse",
    )
    validate_symbolic_node(payload)
    return payload


def call_llm_viewpoint_parse(
    sentence: str,
    json_obj: Dict[str, Any],
    model_name: str,
    client: Any,
) -> Dict[str, Any]:
    payload = call_llm_json(
        prompt=render_prompt(
            "viewpoint_parser",
            sentence=sentence,
            json_obj_text=json.dumps(json_obj, ensure_ascii=False, separators=(",", ":")),
        ),
        model_name=model_name,
        client=client,
        stage_name="viewpoint_parse",
    )
    validate_viewpoint_response(payload)
    return payload


def file_version(path: Path):
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_ino, info.st_size, info.st_mtime_ns


def write_checkpoint(path, rows, expected_version):
    with output_directory_lock(path):
        if file_version(path) != expected_version:
            raise RuntimeError(f"Output changed during parsing: {path}. Resume from the new file.")
        with atomic_output(path) as temporary:
            with temporary.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return file_version(path)


def read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        rows = []
        for dataset_idx, row in enumerate(csv.DictReader(handle)):
            sentence = str(row.get("utterance") or row.get("sentence") or "").strip()
            if not sentence:
                continue
            target_id = row.get("target_id")
            rows.append(
                {
                    "dataset_idx": dataset_idx,
                    "scan_id": str(row.get("scan_id") or "").strip(),
                    "target_id": int(target_id) if target_id not in (None, "") else -1,
                    "target_label": str(
                        row.get("instance_type") or row.get("target_label") or ""
                    ).strip(),
                    "sentence": sentence,
                    "raw_row": row,
                }
            )
    return rows


def read_input_rows(path: Path) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        return read_csv_rows(path)
    if path.suffix.lower() == ".jsonl":
        rows = read_jsonl(path)
    elif path.suffix.lower() == ".json":
        rows = read_json(path)
    else:
        raise ValueError(f"Unsupported input format: {path}")

    output = []
    for dataset_idx, row in enumerate(rows):
        sentence = str(
            row.get("sentence")
            or row.get("utterance")
            or row.get("caption")
            or row.get("description")
            or ""
        ).strip()
        if not sentence:
            continue
        target_id = row.get("target_id", row.get("object_id"))
        output.append(
            {
                "dataset_idx": int(row.get("dataset_idx", dataset_idx)),
                "scan_id": str(row.get("scan_id") or row.get("scene_id") or "").strip(),
                "target_id": int(target_id) if target_id not in (None, "") else -1,
                "target_label": str(
                    row.get("target_label")
                    or row.get("instance_type")
                    or row.get("object_name")
                    or ""
                ).strip(),
                "sentence": sentence,
                "raw_row": row,
            }
        )
    return output


def apply_reference_order(
    rows: Sequence[Dict[str, Any]],
    reference_jsonl: Path,
) -> List[Dict[str, Any]]:
    index = {int(row["dataset_idx"]): row for row in rows}
    ordered = []
    for reference in read_jsonl(reference_jsonl):
        dataset_idx = int(reference.get("dataset_idx", -1))
        row = index.get(dataset_idx)
        if row is None:
            raise KeyError(f"dataset_idx {dataset_idx} from reference_jsonl not found in input")
        if reference.get("scan_id") and str(reference["scan_id"]) != str(row["scan_id"]):
            raise ValueError(f"dataset_idx {dataset_idx} scan_id mismatch")
        ordered.append(dict(row))
    return ordered


def iter_rows_in_range(
    rows: Sequence[Dict[str, Any]],
    start: int,
    end: Optional[int],
) -> Iterable[Dict[str, Any]]:
    start = max(0, int(start))
    end = len(rows) if end is None else min(len(rows), int(end))
    if end < start:
        raise ValueError("Invalid range: end must be >= start")
    yield from rows[start:end]


def retry_request(
    request: Callable[[Any], Dict[str, Any]],
    client: Any,
    client_kwargs: Dict[str, Any],
    args: argparse.Namespace,
    stage_name: str,
    sample_id: int,
    dataset_idx: int,
) -> tuple[Dict[str, Any], Any]:
    max_retries = max(1, int(args.max_retries))
    for attempt in range(1, max_retries + 1):
        try:
            return request(client), client
        except Exception as exc:
            print(
                f"[{stage_name} {attempt}/{max_retries}] sample_id={sample_id} "
                f"dataset_idx={dataset_idx}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            if attempt == max_retries:
                raise RuntimeError(
                    f"{stage_name} failed at sample_id={sample_id}, dataset_idx={dataset_idx}"
                ) from exc
            sleep_seconds = min(
                max(0.0, float(args.retry_sleep))
                * (float(args.retry_backoff) ** (attempt - 1)),
                max(0.0, float(args.retry_max_sleep)),
            )
            time.sleep(sleep_seconds)
            client = build_openai_client(**client_kwargs, max_retries=3)
    raise AssertionError("unreachable")


def build_output_record(
    row: Dict[str, Any],
    sample_id: int,
    json_obj: Dict[str, Any],
    viewpoint: Dict[str, Any],
) -> Dict[str, Any]:
    raw_row = row.get("raw_row", {})
    sentence = str(row.get("sentence") or "")
    return {
        "scan_id": str(row.get("scan_id") or ""),
        "dataset_idx": int(row.get("dataset_idx", sample_id)),
        "target_id": int(row.get("target_id", -1)),
        "target_label": str(row.get("target_label") or ""),
        "sentence": sentence,
        "caption": str(
            raw_row.get("caption")
            or raw_row.get("sentence")
            or raw_row.get("utterance")
            or raw_row.get("description")
            or sentence
        ),
        "json_obj": json_obj,
        "sample_id": sample_id,
        "is_viewpoint_instruction": viewpoint["is_viewpoint_instruction"],
        "viewpoint_extraction_reason": viewpoint["viewpoint_extraction_reason"],
        "viewpoint_anchor_phrases": viewpoint["viewpoint_anchor_phrases"],
        "viewpoint_anchor_categories": viewpoint["viewpoint_anchor_categories"],
        "viewpoint_anchor_front_relation": viewpoint["viewpoint_anchor_front_relation"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate symbolic relation and viewpoint annotations as JSONL."
    )
    parser.add_argument("--dataset", choices=["nr3d", "scanrefer"], default="nr3d")
    parser.add_argument("--input_path", default=None)
    parser.add_argument("--output_path", default=None)
    parser.add_argument(
        "--reference_jsonl",
        default=None,
        help="Optional JSONL that defines sample order and selection.",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None, help="Exclusive sample end index")
    parser.add_argument("--api_key", default="")
    parser.add_argument("--base_url", default=DEFAULT_BASE_URL)
    parser.add_argument("--model_name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--max_retries", type=int, default=8)
    parser.add_argument("--retry_sleep", type=float, default=3.0)
    parser.add_argument("--retry_backoff", type=float, default=1.8)
    parser.add_argument("--retry_max_sleep", type=float, default=60.0)
    parser.add_argument("--request_interval", type=float, default=0.5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = (
        Path(args.input_path or DEFAULT_INPUT_PATHS[args.dataset])
        .expanduser()
        .resolve()
    )
    output_path = (
        Path(args.output_path or DEFAULT_OUTPUT_PATHS[args.dataset])
        .expanduser()
        .resolve()
    )
    reference_jsonl = (
        Path(args.reference_jsonl).expanduser().resolve() if args.reference_jsonl else None
    )

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if output_path.suffix.lower() != ".jsonl":
        raise ValueError(f"output_path must end with .jsonl: {output_path}")
    if args.resume and args.overwrite:
        raise ValueError("--resume and --overwrite cannot be used together")
    version = file_version(output_path)
    if version is not None and not args.overwrite and not args.resume:
        raise FileExistsError(f"Output exists: {output_path}. Use --overwrite or --resume.")
    if reference_jsonl is not None and not reference_jsonl.exists():
        raise FileNotFoundError(f"reference_jsonl not found: {reference_jsonl}")

    rows = read_input_rows(input_path)
    if reference_jsonl is not None:
        rows = apply_reference_order(rows, reference_jsonl)
    selected_rows = list(iter_rows_in_range(rows, args.start, args.end))
    if not selected_rows:
        raise ValueError("The requested range contains no input records")

    row_by_id = {row["dataset_idx"]: row for row in rows}
    if len(row_by_id) != len(rows):
        raise ValueError("Input selection has duplicate dataset_idx values")
    records_by_dataset_idx = {}
    needs_viewpoint = set()
    if args.resume and version is not None:
        for record in read_jsonl(output_path):
            idx = int(record["dataset_idx"])
            row = row_by_id.get(idx)
            sentence = str(record.get("sentence") or record.get("caption") or "").strip()
            if (row is None or idx in records_by_dataset_idx or record.get("scan_id") != row["scan_id"]
                    or int(record["target_id"]) != row["target_id"] or sentence != row["sentence"]):
                raise ValueError(f"Existing output is incompatible with the input at dataset_idx={idx}")
            if not isinstance(record.get("json_obj"), dict) or not record["json_obj"].get("category"):
                raise ValueError(f"Missing symbolic program at dataset_idx={idx}. Use --overwrite to regenerate.")
            try:
                validate_viewpoint_response(record)
            except ValueError:
                needs_viewpoint.add(idx)
            records_by_dataset_idx[idx] = record
    pending = [row for row in selected_rows if row["dataset_idx"] not in records_by_dataset_idx
               or row["dataset_idx"] in needs_viewpoint]
    if not pending:
        print(f"All {len(selected_rows)} selected records already exist at {output_path}")
        return

    api_key = resolve_vlm_api_key(
        explicit=args.api_key,
        model_name=args.model_name,
        base_url=args.base_url,
    )
    if not api_key:
        raise ValueError("Missing API key. Pass --api_key or configure the environment.")
    client_kwargs = {
        "api_key": api_key,
        "base_url": args.base_url,
        "timeout": float(args.timeout),
    }
    client = build_openai_client(**client_kwargs, max_retries=3)
    if client is None:
        raise RuntimeError("Failed to initialize the LLM client")

    positions = {row["dataset_idx"]: pos for pos, row in enumerate(rows)}
    for row in pending:
        dataset_idx = row["dataset_idx"]
        sample_id = positions[dataset_idx]

        sentence = str(row.get("sentence") or "")
        if dataset_idx in needs_viewpoint:
            json_obj = records_by_dataset_idx[dataset_idx]["json_obj"]
        else:
            json_obj, client = retry_request(
                lambda active_client: call_llm_relation_parse(
                    sentence, args.model_name, active_client
                ),
                client, client_kwargs, args, "relation_parse", sample_id, dataset_idx,
            )
        viewpoint, client = retry_request(
            lambda active_client: call_llm_viewpoint_parse(
                sentence, json_obj, args.model_name, active_client
            ),
            client,
            client_kwargs,
            args,
            "viewpoint_parse",
            sample_id,
            dataset_idx,
        )
        records_by_dataset_idx[dataset_idx] = build_output_record(
            row, sample_id, json_obj, viewpoint
        )
        ordered = (records_by_dataset_idx[idx] for idx in positions if idx in records_by_dataset_idx)
        version = write_checkpoint(output_path, ordered, version)
        if args.request_interval > 0:
            time.sleep(args.request_interval)

    print(f"Input rows: {len(rows)}")
    print(f"Selected rows: {len(selected_rows)}")
    print(f"Reused: {len(selected_rows) - len(pending)}")
    print(f"Generated: {len(pending)}")
    print(f"Wrote JSONL: {output_path}")


if __name__ == "__main__":
    main()
