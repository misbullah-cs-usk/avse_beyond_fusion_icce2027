#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DNSMOS_PY="../../tools/evaluate_dnsmos.py"
DOWNLOAD_SCRIPT="../../tools/download_dnsmos_model.sh"
DNSMOS_MODEL="${DNSMOS_MODEL:-../../pretrained/dnsmos/sig_bak_ovr.onnx}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-exp_conference_stages}"
DNSMOS_WORKERS="${DNSMOS_WORKERS:-4}"
DNSMOS_CHUNKSIZE="${DNSMOS_CHUNKSIZE:-8}"
RUN_STAGE_1="${RUN_STAGE_1:-1}"
RUN_STAGE_2="${RUN_STAGE_2:-1}"
RUN_REFERENCES="${RUN_REFERENCES:-1}"
FORCE_DNSMOS="${FORCE_DNSMOS:-0}"
AUTO_DOWNLOAD="${AUTO_DOWNLOAD:-1}"
MAX_SAMPLES="${MAX_SAMPLES:-}"

CRN_AUDIO_ONLY_EVAL="${CRN_AUDIO_ONLY_EVAL:-exp_journal_v2_best/stft_crn_audio_only_full_journal_v2/eval_full_test}"
MAMBA_AUDIO_ONLY_EVAL="${MAMBA_AUDIO_ONLY_EVAL:-exp_journal_v2_best/stft_mamba_audio_only_full_journal_v2/eval_full_test}"
OFFICIAL_BASELINE_EVAL="${OFFICIAL_BASELINE_EVAL:-exp/official_avse3_baseline_pretrained/eval_test_full}"

if ! "$PYTHON_BIN" -c "import onnxruntime" >/dev/null 2>&1; then
  echo "onnxruntime is not installed in $PYTHON_BIN" >&2
  echo "Install it with: $PYTHON_BIN -m pip install 'onnxruntime>=1.16,<2'" >&2
  exit 1
fi

if [[ ! -s "$DNSMOS_MODEL" ]]; then
  if [[ "$AUTO_DOWNLOAD" == "1" ]]; then
    "$DOWNLOAD_SCRIPT" "$DNSMOS_MODEL"
  else
    echo "Missing DNSMOS model: $DNSMOS_MODEL" >&2
    echo "Run: $DOWNLOAD_SCRIPT '$DNSMOS_MODEL'" >&2
    exit 1
  fi
fi

common_args=(
  --model "$DNSMOS_MODEL"
  --workers "$DNSMOS_WORKERS"
  --chunksize "$DNSMOS_CHUNKSIZE"
)
if [[ "$FORCE_DNSMOS" == "1" ]]; then
  common_args+=(--force)
fi
if [[ -n "$MAX_SAMPLES" ]]; then
  common_args+=(--max-samples "$MAX_SAMPLES")
fi

patterns=()
if [[ "$RUN_STAGE_1" == "1" ]]; then
  patterns+=("$EXPERIMENT_ROOT"/stage1_fusion_seed*/stft_*/eval_full_test)
fi
if [[ "$RUN_STAGE_2" == "1" ]]; then
  patterns+=("$EXPERIMENT_ROOT"/stage2_loss_seed*/stft_*/eval_full_test)
fi

eval_dirs=()
for pattern in "${patterns[@]}"; do
  for eval_dir in $pattern; do
    [[ -d "$eval_dir" ]] || continue
    [[ -f "$eval_dir/enhanced_manifest.csv" ]] || continue
    eval_dirs+=("$eval_dir")
  done
done

if [[ "${#eval_dirs[@]}" -eq 0 && "$RUN_REFERENCES" != "1" ]]; then
  echo "No completed conference evaluation directories found under $EXPERIMENT_ROOT" >&2
  exit 1
fi

echo "DNSMOS P.835 conference evaluation"
echo "Experiment root: $EXPERIMENT_ROOT"
echo "Model: $DNSMOS_MODEL"
echo "Workers: $DNSMOS_WORKERS"
echo "Evaluation directories: ${#eval_dirs[@]}"
echo "Evaluate external references: $RUN_REFERENCES"

for eval_dir in "${eval_dirs[@]}"; do
  output_dir="$eval_dir/dnsmos"
  metrics="$output_dir/dnsmos_metrics.json"
  if [[ "$FORCE_DNSMOS" != "1" && -f "$metrics" ]]; then
    echo ">>> Skip: $metrics already exists"
    continue
  fi
  echo
  echo ">>> DNSMOS: $eval_dir"
  "$PYTHON_BIN" "$DNSMOS_PY" \
    --manifest "$eval_dir/enhanced_manifest.csv" \
    --output-dir "$output_dir" \
    "${common_args[@]}"
done

run_reference_manifest() {
  local label="$1"
  local eval_dir="$2"
  local manifest="$eval_dir/enhanced_manifest.csv"
  local output_dir="$eval_dir/dnsmos"
  local metrics="$output_dir/dnsmos_metrics.json"
  if [[ ! -f "$manifest" ]]; then
    echo "Missing $label manifest: $manifest" >&2
    return 1
  fi
  if [[ "$FORCE_DNSMOS" != "1" && -f "$metrics" ]]; then
    echo ">>> Skip $label: $metrics already exists"
    return 0
  fi
  echo
  echo ">>> DNSMOS reference: $label"
  "$PYTHON_BIN" "$DNSMOS_PY" \
    --manifest "$manifest" \
    --output-dir "$output_dir" \
    "${common_args[@]}"
}

run_reference_directory() {
  local label="$1"
  local eval_dir="$2"
  local audio_dir="$eval_dir/enhanced_wavs"
  local output_dir="$eval_dir/dnsmos"
  local metrics="$output_dir/dnsmos_metrics.json"
  if [[ ! -d "$audio_dir" ]]; then
    echo "Missing $label enhanced WAV directory: $audio_dir" >&2
    return 1
  fi
  if [[ "$FORCE_DNSMOS" != "1" && -f "$metrics" ]]; then
    echo ">>> Skip $label: $metrics already exists"
    return 0
  fi
  echo
  echo ">>> DNSMOS reference: $label"
  "$PYTHON_BIN" "$DNSMOS_PY" \
    --audio-dir "$audio_dir" \
    --output-dir "$output_dir" \
    "${common_args[@]}"
}

if [[ "$RUN_REFERENCES" == "1" ]]; then
  run_reference_manifest "CRN audio-only" "$CRN_AUDIO_ONLY_EVAL"
  run_reference_manifest "Mamba audio-only" "$MAMBA_AUDIO_ONLY_EVAL"
  run_reference_directory "official AVSE3 baseline" "$OFFICIAL_BASELINE_EVAL"
fi

echo
echo "DNSMOS conference evaluation finished."
