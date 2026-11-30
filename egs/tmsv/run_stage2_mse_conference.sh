#!/usr/bin/env bash
set -euo pipefail

# TMSV Stage 2 comparison baseline using the common AVSE waveform MSE loss.
# This keeps the same adaptive-gated CRN/Mamba setup as the current Stage 2
# experiment, but stores results in a separate directory.

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-GPU-8071de9e-a954-9331-5885-7a5094045111}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TRAIN_PY="../../train.py"
EVAL_PY="../../src/evaluate.py"

TRAIN_CSV="${TRAIN_CSV:-data/train.csv}"
DEV_CSV="${DEV_CSV:-data/dev.csv}"
TEST_CSV="${TEST_CSV:-data/test.csv}"

TRAIN_LIP_CACHE="${TRAIN_LIP_CACHE:-lip_cache/train}"
DEV_LIP_CACHE="${DEV_LIP_CACHE:-lip_cache/dev}"
TEST_LIP_CACHE="${TEST_LIP_CACHE:-lip_cache/test}"
PRETRAINED_RESNET="${PRETRAINED_RESNET:-../../pretrained/video/frcnn_128_512.backbone.pth.tar}"

GLOBAL_SEED="${GLOBAL_SEED:-42}"
RUNS_DIR="${RUNS_DIR:-exp_conference_stages/stage2_mse_seed${GLOBAL_SEED}}"
TRAIN_FRACTION="${TRAIN_FRACTION:-1.0}"
DEV_FRACTION="${DEV_FRACTION:-1.0}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
PATIENCE="${PATIENCE:-12}"
MIN_DELTA="${MIN_DELTA:-1e-6}"
SUBSET_SEED="${SUBSET_SEED:-42}"

RUN_CRN="${RUN_CRN:-1}"
RUN_MAMBA="${RUN_MAMBA:-1}"
EVAL_ONLY="${EVAL_ONLY:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"
METRIC_WORKERS="${METRIC_WORKERS:-8}"
INFERENCE_CHUNK_BATCH_SIZE="${INFERENCE_CHUNK_BATCH_SIZE:-8}"
REUSE_ENHANCED="${REUSE_ENHANCED:-0}"

COMMON_TRAIN_ARGS=(
  --train-csv "$TRAIN_CSV"
  --dev-csv "$DEV_CSV"
  --train-fraction "$TRAIN_FRACTION"
  --dev-fraction "$DEV_FRACTION"
  --subset-seed "$SUBSET_SEED"
  --global-seed "$GLOBAL_SEED"
  --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE"
  --learning-rate "$LEARNING_RATE"
  --patience "$PATIENCE"
  --min-delta "$MIN_DELTA"
  --lr-scheduler-type reduce_on_plateau
  --lr-scheduler-monitor dev_loss
  --lr-scheduler-factor 0.5
  --lr-scheduler-patience 3
  --lr-scheduler-threshold 1e-4
  --lr-scheduler-threshold-mode abs
  --lr-scheduler-cooldown 1
  --min-learning-rate 1e-6
  --loss-mode mse
)

MAMBA_ARGS=(
  --mamba-layers 4
  --mamba-state-dim 16
  --mamba-conv-kernel 4
  --mamba-expand 2
  --mamba-dropout 0.0
)

VISUAL_TRAIN_ARGS=(
  --visual-encoder-type pretrained_resnet
  --pretrained-visual-path "$PRETRAINED_RESNET"
  --lip-cache-dir "$TRAIN_LIP_CACHE"
  --dev-lip-cache-dir "$DEV_LIP_CACHE"
)

VISUAL_EVAL_ARGS=(
  --visual-encoder-type pretrained_resnet
  --pretrained-visual-path "$PRETRAINED_RESNET"
  --lip-cache-dir "$TEST_LIP_CACHE"
)

EVAL_PIPELINE_ARGS=(
  --metric-workers "$METRIC_WORKERS"
  --inference-chunk-batch-size "$INFERENCE_CHUNK_BATCH_SIZE"
)
if [[ "$REUSE_ENHANCED" == "1" ]]; then
  EVAL_PIPELINE_ARGS+=(--reuse-enhanced)
fi

run_cmd() {
  echo
  echo ">>> $*"
  "$@"
}

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "$path" ]]; then
    echo "Missing $label: $path" >&2
    return 1
  fi
}

train_eval() {
  local run_name="$1"
  local model_type="$2"
  shift 2

  local separator_seen=0
  local train_extra=()
  local eval_extra=()
  for argument in "$@"; do
    if [[ "$argument" == "::" ]]; then
      separator_seen=1
    elif [[ "$separator_seen" == "0" ]]; then
      train_extra+=("$argument")
    else
      eval_extra+=("$argument")
    fi
  done

  local checkpoint="$RUNS_DIR/$run_name/checkpoints/best.pt"
  local eval_dir="$RUNS_DIR/$run_name/eval_full_test"
  local metrics="$eval_dir/eval_metrics.json"

  if [[ ! -f "$checkpoint" ]]; then
    if [[ "$EVAL_ONLY" == "1" ]]; then
      echo ">>> Skip $run_name: checkpoint missing in evaluation-only mode"
      return 0
    fi
    run_cmd "$PYTHON_BIN" "$TRAIN_PY" \
      "${COMMON_TRAIN_ARGS[@]}" \
      --runs-dir "$RUNS_DIR" \
      --model-type "$model_type" \
      --fusion-type adaptive_gated \
      --run-name "$run_name" \
      "${train_extra[@]}"
  else
    echo ">>> Skip train: $checkpoint already exists"
  fi

  if [[ ! -f "$checkpoint" ]]; then
    echo "Checkpoint unavailable after training: $checkpoint" >&2
    return 1
  fi

  if [[ "$FORCE_EVAL" != "1" && -f "$metrics" ]]; then
    echo ">>> Skip eval: $metrics already exists"
    return 0
  fi

  run_cmd "$PYTHON_BIN" "$EVAL_PY" \
    --csv "$TEST_CSV" \
    --model-type "$model_type" \
    --fusion-type adaptive_gated \
    --checkpoint "$checkpoint" \
    --eval-dir "$eval_dir" \
    "${EVAL_PIPELINE_ARGS[@]}" \
    "${eval_extra[@]}"
}

echo "TMSV Stage 2 MSE comparison"
echo "Runs directory: $RUNS_DIR"
echo "Train CSV: $TRAIN_CSV"
echo "Dev CSV: $DEV_CSV"
echo "Test CSV: $TEST_CSV"
echo "Run CRN: $RUN_CRN"
echo "Run Mamba: $RUN_MAMBA"
echo "Batch size: $BATCH_SIZE"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

require_file "$TRAIN_CSV" "TMSV train CSV"
require_file "$DEV_CSV" "TMSV dev CSV"
require_file "$TEST_CSV" "TMSV test CSV"
require_file "$PRETRAINED_RESNET" "pretrained ResNet visual frontend"
mkdir -p "$RUNS_DIR"

if [[ "$RUN_CRN" == "1" ]]; then
  train_eval stft_crn_adaptive_gated_mse_tmsv_s2 stft_crn \
    "${VISUAL_TRAIN_ARGS[@]}" :: "${VISUAL_EVAL_ARGS[@]}"
fi

if [[ "$RUN_MAMBA" == "1" ]]; then
  train_eval stft_mamba_adaptive_gated_mse_tmsv_s2 stft_mamba \
    "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" :: \
    "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"
fi

echo
echo "TMSV Stage 2 MSE comparison finished."
