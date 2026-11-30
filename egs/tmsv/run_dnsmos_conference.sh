#!/usr/bin/env bash
set -euo pipefail

# Run DNSMOS P.835 for completed TMSV conference-stage evaluations.

cd "$(dirname "$0")"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DNSMOS_PY="../../tools/evaluate_dnsmos.py"
DNSMOS_MODEL="${DNSMOS_MODEL:-../../pretrained/dnsmos/sig_bak_ovr.onnx}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-exp_conference_stages}"
DNSMOS_WORKERS="${DNSMOS_WORKERS:-4}"
DNSMOS_CHUNKSIZE="${DNSMOS_CHUNKSIZE:-8}"
RUN_STAGE_0="${RUN_STAGE_0:-0}"
RUN_STAGE_1="${RUN_STAGE_1:-1}"
RUN_STAGE_2="${RUN_STAGE_2:-1}"
RUN_STAGE_2_MSE="${RUN_STAGE_2_MSE:-0}"
RUN_STAGE_4="${RUN_STAGE_4:-0}"
FORCE_DNSMOS="${FORCE_DNSMOS:-0}"
MAX_SAMPLES="${MAX_SAMPLES:-}"

if ! "$PYTHON_BIN" -c "import onnxruntime" >/dev/null 2>&1; then
  echo "onnxruntime is not installed in $PYTHON_BIN" >&2
  echo "Install it with: $PYTHON_BIN -m pip install 'onnxruntime>=1.16,<2'" >&2
  exit 1
fi

if [[ ! -s "$DNSMOS_MODEL" ]]; then
  echo "Missing DNSMOS model: $DNSMOS_MODEL" >&2
  echo "Expected the non-personalized DNSMOS P.835 ONNX model." >&2
  exit 1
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
if [[ "$RUN_STAGE_0" == "1" ]]; then
  patterns+=("$EXPERIMENT_ROOT"/stage0_baselines_seed*/stft_*/eval_full_test)
fi
if [[ "$RUN_STAGE_1" == "1" ]]; then
  patterns+=("$EXPERIMENT_ROOT"/stage1_fusion_seed*/stft_*/eval_full_test)
fi
if [[ "$RUN_STAGE_2" == "1" ]]; then
  patterns+=("$EXPERIMENT_ROOT"/stage2_loss_seed*/stft_*/eval_full_test)
fi
if [[ "$RUN_STAGE_2_MSE" == "1" ]]; then
  patterns+=("$EXPERIMENT_ROOT"/stage2_mse_seed*/stft_*/eval_full_test)
fi
if [[ "$RUN_STAGE_4" == "1" ]]; then
  patterns+=("$EXPERIMENT_ROOT"/stage4_critic_seed*/stft_*/eval_full_test)
fi

eval_dirs=()
for pattern in "${patterns[@]}"; do
  for eval_dir in $pattern; do
    [[ -d "$eval_dir" ]] || continue
    [[ -f "$eval_dir/enhanced_manifest.csv" ]] || continue
    eval_dirs+=("$eval_dir")
  done
done

if [[ "${#eval_dirs[@]}" -eq 0 ]]; then
  echo "No completed TMSV evaluation directories found under $EXPERIMENT_ROOT" >&2
  exit 1
fi

echo "TMSV DNSMOS P.835 evaluation"
echo "Experiment root: $EXPERIMENT_ROOT"
echo "Model: $DNSMOS_MODEL"
echo "Workers: $DNSMOS_WORKERS"
echo "Evaluation directories: ${#eval_dirs[@]}"
echo "Run Stage 0: $RUN_STAGE_0"
echo "Run Stage 1: $RUN_STAGE_1"
echo "Run Stage 2: $RUN_STAGE_2"
echo "Run Stage 2 MSE: $RUN_STAGE_2_MSE"
echo "Run Stage 4: $RUN_STAGE_4"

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

echo
echo "TMSV DNSMOS evaluation finished."
