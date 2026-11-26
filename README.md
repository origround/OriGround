<div align="center">

<h1>OriGround: Orientation-Aware Neuro-Symbolic Zero-Shot 3D Visual Grounding</h1>

<p>Haochen Li, Jiaxin Shi, Ruonan Liu, Luo Liufu</p>
<p>Shanghai Jiao Tong University &middot; Findings of EMNLP 2026</p>

<p><a href="https://origround.github.io/"><img src="https://img.shields.io/badge/PROJECT%20WEBSITE-2563eb?style=for-the-badge" alt="Project website"></a> <a href="https://origround.github.io/origround-paper.pdf"><img src="https://img.shields.io/badge/PAPER-dc2626?style=for-the-badge" alt="Paper"></a> <a href="docs/REPRODUCTION.md"><img src="https://img.shields.io/badge/REPRODUCTION-eab308?style=for-the-badge" alt="Reproduction"></a></p>

</div>

---

## Overview

Zero-shot 3D visual grounding requires compositional spatial reasoning while correctly interpreting viewpoint-dependent expressions. OriGround addresses this challenge with an orientation-aware neuro-symbolic framework that parses language into executable spatial relations, estimates object orientations, and grounds the target through symbolic reasoning over 3D scenes. Object-centric views and a compact top-down representation provide complementary visual evidence for final disambiguation, enabling the method to handle both view-independent and view-dependent descriptions without task-specific training.

<p align="center">
  <img src="assets/figures/origround-pipeline.png" alt="OriGround pipeline overview" width="100%">
</p>

## Data Preparation

The data we used should be organized like below:

```text
data/
├── referit3d/
│   ├── annotations/
│   └── scan_data/
├── symbolic_exp/
│   ├── nr3d/nr3d_test.csv
│   ├── scanrefer/ScanRefer_filtered_val.json
│   ├── nr3d_view.jsonl
│   └── scanrefer_view.jsonl
├── orientations/
│   ├── pred_ori_nr3d.pt  # included
│   ├── pred_ori_scanrefer.pt  # generate before ScanRefer full evaluation
│   └── orient_anything/demo_ckpts/rotmod_realrotaug_best.pt  # orientation estimation
├── relation_features/
│   ├── nr3d_features_per_scene_pred_label.pth
│   └── scanrefer_features_per_scene.pth
├── nr3d_object_features.pkl
├── nr3d_masks/
├── scanrefer_masks/
├── seg/
└── scannet/extracted/<scene_id>/
    ├── <scene_id>.txt
    ├── color/<frame_id>.jpg
    └── pose/<frame_id>.txt
```

The CSV and JSON files are the original dataset annotations. The checkout includes symbolic programs for both datasets, Nr3D object features and Nr3D orientations.

- ReferIt3D processed data: [download](https://www.dropbox.com/s/n0m5bpfvea1fg7w/referit3d.tar.gz?dl=0)
- Nr3D annotations: [ReferIt3D](https://github.com/referit3d/referit3d) · [download](https://drive.google.com/file/d/1qswKclq4BlnHSGMSgzLmUu8iqdUXD8ZC/view?usp=sharing)
- ScanRefer annotations: [instructions](https://github.com/daveredrum/ScanRefer#dataset)
- Nr3D 2D ground-truth masks: [download](https://drive.google.com/file/d/1Z0pRv_UV7P_aNHsYHVkUz-lLaMCU2C9i/view?usp=sharing)
- ScanRefer 2D predicted masks: [download](https://drive.google.com/file/d/1v4nqJSOFVh7MAmyDo92Xze01U00yr1bB/view?usp=drive_link)
- `seg/` — 3D segmentation predictions for ScanRefer evaluation: [download](https://drive.google.com/file/d/1VRW_ew9Hwmsg-DRf22l_MHgFVB0UU1K0/view?usp=drive_link)
- ScanNet RGB frames, poses, and scene metadata: export from the official [ScanNet data](https://github.com/ScanNet/ScanNet)
- Orient Anything V2 weights for orientation estimation: [checkpoint](https://huggingface.co/Viglong/OriAnyV2_ckpt/blob/main/demo_ckpts/rotmod_realrotaug_best.pt).
- CLIP text encoder: [openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16)

## Reproduction

Create the environment and install OriGround:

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

Set `OPENAI_API_KEY` in `.env`. `OPENAI_BASE_URL` and `ORIGROUND_VLM_MODEL` select an OpenAI-compatible endpoint and model; the example uses DashScope's `qwen3-vl-plus`.

For full ScanRefer evaluation, first complete the viewpoint fields in the released JSONL and estimate object orientations. See the [reproduction guide](docs/REPRODUCTION.md#3-generate-intermediate-data). Then run the dataset launchers:

```bash
scripts/run_nr3d.sh all
scripts/run_scanrefer.sh all
```

The launchers build the spatial relation features and evaluate the selected dataset. Symbolic parsing, orientation estimation, data paths, API settings, ablations, sample ranges, and generated artifacts are documented in the [reproduction guide](docs/REPRODUCTION.md).

## Acknowledgement

We gratefully acknowledge the authors of the following projects, whose released code, data, and ideas helped make this work possible:

- [LaSP](https://github.com/InternRobotics/LaSP)
- [ZSVG3D](https://github.com/CurryYuan/ZSVG3D)
- [ReferIt3D](https://github.com/referit3d/referit3d)
- [Vil3DRef](https://github.com/cshizhe/vil3dref)

## Citation

```bibtex
@inproceedings{li2026origround,
  title     = {OriGround: Orientation-Aware Neuro-Symbolic Zero-Shot 3D Visual Grounding},
  author    = {Li, Haochen and Shi, Jiaxin and Liu, Ruonan and Luo, Liufu},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026}
}
```
