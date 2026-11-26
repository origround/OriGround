#!/usr/bin/env bash
# Invoked by the two public dataset launchers.
set -euo pipefail

dataset="$1"
action="${2:-all}"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
python_bin="${PYTHON_BIN:-python}"
output_dir="${OUTPUT_DIR:-data/relation_features}"
orientation_path="${ORIENTATION_PATH:-data/orientations/pred_ori_${dataset}.pt}"
export ORIGROUND_ORIENTATION_PATH="$orientation_path"
case "$dataset" in
  nr3d)
    label="${LABEL_TYPE:-pred}"
    records=(--jsonl_path "${JSONL_PATH:-data/symbolic_exp/nr3d_view.jsonl}")
    default_features="$output_dir/nr3d_features_per_scene_${label}_label.pth"
    eval_args=(--label_type "$label" --threshold "${THRESHOLD:-0.9}") ;;
  scanrefer)
    label=pred
    records=(--scanrefer_json_path "${SCANREFER_JSON_PATH:-data/symbolic_exp/scanrefer_view.jsonl}")
    default_features="$output_dir/scanrefer_features_per_scene.pth"
    eval_args=(--mask_root "${MASK_ROOT:-data/scanrefer_masks}") ;;
  *) echo "Unknown dataset: $dataset" >&2; exit 2 ;;
esac
features_path="${FEATURES_PATH:-$default_features}"
run_features() {
  "$python_bin" -m origround.spatial_relations.build_scene_features \
    --dataset "$dataset" "${records[@]}" --output "$output_dir" --label "$label"
}
run_eval() {
  if [[ -n "${SAMPLE_END:-}" ]]; then eval_args+=(--sample-end "$SAMPLE_END"); fi
  "$python_bin" -m "origround.eval.eval_${dataset}" "${records[@]}" "${eval_args[@]}" \
    --features_path "$features_path" --top_k "${TOP_K:-5}" --ablation "${ABLATION:-full}" \
    --sample-start "${SAMPLE_START:-0}" --orientation_path "$orientation_path"
}

case "$action" in
  features) run_features ;;
  eval) run_eval ;;
  all)
    if [[ "$features_path" != "$default_features" ]]; then
      echo "For 'all', set OUTPUT_DIR to write and evaluate the same feature file. FEATURES_PATH is for 'eval'." >&2
      exit 2
    fi
    run_features
    run_eval ;;
  *) echo "Usage: scripts/run_${dataset}.sh [features|eval|all]" >&2; exit 2 ;;
esac
