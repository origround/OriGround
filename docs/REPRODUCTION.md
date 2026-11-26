# Reproduction

## 1. Install

```bash
git clone https://github.com/origround/OriGround.git
cd OriGround
conda create -n origround python=3.11 -y
conda activate origround
conda env config vars set PYTHONNOUSERSITE=1
conda deactivate && conda activate origround
pip install -e .
cp .env.example .env
```

Add a valid API key to `.env` and never commit this file.

Use Python 3.11 for the verified setup. `requirements.txt` and the package metadata pin the same dependencies for symbolic parsing, relation features, and evaluation. Regenerating orientations also requires the separate Orient Anything V2 runtime described below.

The minimal configuration is:

```dotenv
OPENAI_API_KEY=your_key
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
ORIGROUND_VLM_MODEL=qwen3-vl-plus
```

Run the commands below from the checkout root. The launchers use its `data/`, `outputs/` and `.env`. With a wheel installation, run the Python modules from the workspace containing your `data/` and `.env`.

## 2. Prepare data and models

Download and arrange the source data as shown in the README. Export ScanNet RGB frames, camera poses, and scene metadata to `data/scannet/extracted/<scene_id>/`.

The checkout includes both symbolic JSONL files and `data/orientations/pred_ori_nr3d.pt`. Nr3D includes parsed viewpoint fields. The released ScanRefer file contains the semantic programs only. Before full ScanRefer evaluation, complete its viewpoint annotations and generate `pred_ori_scanrefer.pt` as shown below. The feature builder downloads [CLIP](https://huggingface.co/openai/clip-vit-base-patch16) on first use.

For ScanRefer orientation estimation or to regenerate Nr3D orientations, follow the [Orient Anything V2 setup](https://github.com/SpatialVision/Orient-Anything-V2#quick-start) in a separate environment. Run the orientation command in Section 3 from the OriGround checkout using that environment, then return to `origround` for feature construction and evaluation. Export `ORIENT_ANYTHING_ROOT` as the upstream directory that provides `vision_tower` and `utils.app_utils`, then download the checkpoint:

```bash
python - <<'PY'
from pathlib import Path
from huggingface_hub import hf_hub_download

target = Path("data/orientations/orient_anything")
path = hf_hub_download(
    repo_id="Viglong/OriAnyV2_ckpt",
    filename="demo_ckpts/rotmod_realrotaug_best.pt",
    local_dir=target,
)
print(f"Downloaded checkpoint to {path}")
PY
```

Set `ORIENT_ANYTHING_CHECKPOINT` only if your weights are stored elsewhere.

## 3. Generate intermediate data

To reuse the released ScanRefer semantic programs, complete their viewpoint fields in place:

```bash
python -m origround.parse.language --dataset scanrefer --input_path data/symbolic_exp/scanrefer_view.jsonl --resume
```

This calls the API once per missing viewpoint record, apart from retries. Alternatively, regenerate both parsing stages from original annotations:

```bash
python -m origround.parse.language --dataset nr3d --overwrite
python -m origround.parse.language --dataset scanrefer --overwrite
```

Generate ScanRefer orientations from its masks and the ScanNet exports. Use `--dataset nr3d` to regenerate the included Nr3D estimates.

```bash
python -m origround.ori.estimate --dataset scanrefer
```

For a small check, add `--start 0 --end 10` to symbolic parsing and use `--scene_id` or `--scene_list` for orientation estimation. Use separate output files (`--output_path` for parsing, `--output` for estimation) to preserve full-dataset artifacts.

## 4. Build features and evaluate

Each launcher with `all` builds the relation-feature PTH and then evaluates the selected dataset:

```bash
scripts/run_nr3d.sh all
scripts/run_scanrefer.sh all
```

The reusable files remain at fixed paths:

```text
data/
├── symbolic_exp/
│   ├── nr3d_view.jsonl
│   └── scanrefer_view.jsonl
├── orientations/
│   ├── pred_ori_nr3d.pt
│   └── pred_ori_scanrefer.pt
└── relation_features/
    ├── nr3d_features_per_scene_pred_label.pth
    └── scanrefer_features_per_scene.pth
```

ScanRefer writes new scene caches to `data/scene_cache/scanrefer/`. Its optional legacy `referit3d/scan_data/scan_data.pth`, the ReferIt3D point clouds, and the Nr3D feature pickle must come from trusted sources.

The launchers run `full` by default. Set `SAMPLE_START` and `SAMPLE_END` to evaluate a zero-based, half-open range of JSONL records. Feature construction covers the scenes in the input JSONL. The other ablations are `symbolic`, `images`, and `topdown`.

Results and top-down images are saved under `outputs/evaluation/<dataset>/<timestamp>_<ablation>/`. In `results.json`, compare the evaluation count with the requested range and check how many samples received a VLM prediction. Prediction uses the parsed utterance and the available candidate images. Ground truth is used when scoring Nr3D object IDs and ScanRefer box IoU. Metrics from earlier releases that used target information during prediction should be recomputed for comparison.
