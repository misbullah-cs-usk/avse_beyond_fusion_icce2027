#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
LIST_DIR="${LIST_DIR:-/path/to/TMSV_SE/TMHINT_list}"
DATA_ROOT="${DATA_ROOT:-/path/to/TMSV_SE/TMHINT}"
OUT_DIR="${OUT_DIR:-data}"

"$PYTHON_BIN" local/prepare_tmsv_data.py \
  --list-dir "$LIST_DIR" \
  --data-root "$DATA_ROOT" \
  --out-dir "$OUT_DIR" \
  "$@"
