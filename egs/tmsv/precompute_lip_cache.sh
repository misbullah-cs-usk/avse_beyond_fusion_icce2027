#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
PRECOMPUTE_PY="../../tools/precompute_lip_crops.py"
WORKERS="${WORKERS:-8}"
LIMIT="${LIMIT:-}"
OVERWRITE="${OVERWRITE:-0}"

run_split() {
  local split="$1"
  local csv_path="data/${split}.csv"
  local out_dir="lip_cache/${split}"
  local args=(
    "$PRECOMPUTE_PY"
    --csv "$csv_path"
    --output-dir "$out_dir"
    --workers "$WORKERS"
  )
  if [[ -n "$LIMIT" ]]; then
    args+=(--limit "$LIMIT")
  fi
  if [[ "$OVERWRITE" == "1" ]]; then
    args+=(--overwrite)
  fi

  echo
  echo ">>> Precomputing ${split} lip cache"
  "$PYTHON_BIN" "${args[@]}"
}

run_split train
run_split dev
run_split test

echo
echo "TMSV lip cache finished."
