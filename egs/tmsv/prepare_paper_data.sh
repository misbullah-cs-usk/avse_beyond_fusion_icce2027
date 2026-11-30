#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_ROOT="${DATA_ROOT:-/path/to/TMSV_SE/TMHINT}"
OUT_DIR="${OUT_DIR:-data_paper}"
TRAIN_NOISE_POLICY="${TRAIN_NOISE_POLICY:-all}"

"$PYTHON_BIN" local/prepare_tmsv_paper_data.py \
  --data-root "$DATA_ROOT" \
  --out-dir "$OUT_DIR" \
  --train-noise-policy "$TRAIN_NOISE_POLICY" \
  "$@"
