# Architecture

OriGround uses one shared pipeline for Nr3D and ScanRefer, with dataset-specific loading and evaluation kept at the boundaries.

## Repository layout

```text
OriGround/
├── origround/
│   ├── data/adapters.py       Nr3D objects and ScanRefer proposals
│   ├── parse/language.py      language-to-symbolic parsing
│   ├── ori/estimate.py        object orientation estimation
│   ├── spatial_relations/     scene-relation feature construction
│   ├── eval/                  symbolic execution and dataset evaluation entry points
│   └── utils/                 masks, geometry, rendering, and VLM helpers
├── assets/
│   ├── figures/
│   └── prompts/               parser and VLM prompt templates
├── scripts/
│   ├── run_nr3d.sh
│   ├── run_scanrefer.sh
│   └── run_dataset.sh        shared launcher
├── data/                      inputs and reusable intermediate data
├── outputs/evaluation/        generated metrics and top-down renderings
├── docs/
│   ├── ARCHITECTURE.md
│   └── REPRODUCTION.md
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Execution flow

```text
annotations ──► symbolic JSONL
masks + ScanNet RGB, poses and alignment ──► orientation PT
scene data + symbolic + orientation ──► relation-feature PTH
relation features + visual evidence ──► prediction and metrics
```

Both launchers accept `features`, `eval` or `all`. The last runs feature construction and evaluation in sequence.
