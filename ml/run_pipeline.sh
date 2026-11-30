#!/usr/bin/env bash
# Full model pipeline: data -> BirdNET teacher pass -> distillation -> int8 export -> library -> evaluation.
set -euo pipefail
cd "$(dirname "$0")"
PY=../.venv/bin/python
$PY fetch_data.py                                 # 105 species (HSN,SSW,POW), ~3.6 GB
$PY prepare.py                                    # BirdNET embeddings for every 3 s window
$PY train_student.py --epochs 30 --per-epoch 12000 --threads 8 --width 1.0  # distillation (~50 min CPU)
$PY export.py                                     # ONNX + int8 -> app/public/models/sanctuary.onnx
$PY build_library.py                              # reference library, range priors, demo clips
$PY evaluate.py                                   # metrics -> artifacts/eval.md, calibrates threshold
