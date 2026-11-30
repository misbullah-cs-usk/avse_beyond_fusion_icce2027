#!/usr/bin/env bash
set -euo pipefail

# Generate critic-award/reward labels for AVSE3 using the current best model.
#
# Default model:
#   exp_journal/stft_mamba_gated_pretrained_resnet_journal/checkpoints/best.pt
#
# Default splits:
#   train dev test
#
# Recommended use:
#   - train labels: train/distill critic
#   - dev labels: validate/select critic
#   - test labels: analysis only, not critic training
#
# Quick smoke test without loading Qwen:
#   CRITIC_NAME=dummy_omni_teacher LIMIT=5 bash generate_label.sh
#
# Real Qwen labeling uses the toolkit-local model by default:
#   ../../llm-models/Qwen2.5-Omni-3B

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-GPU-8071de9e-a954-9331-5885-7a5094045111}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
EVAL_PY="../../evaluate.py"
LABEL_PY="../../tools/generate_critic_labels.py"

RUN_NAME="${RUN_NAME:-stft_mamba_gated_pretrained_resnet_journal}"
MODEL_TYPE="${MODEL_TYPE:-stft_mamba}"
FUSION_TYPE="${FUSION_TYPE:-gated}"
VISUAL_ENCODER_TYPE="${VISUAL_ENCODER_TYPE:-pretrained_resnet}"

TRAIN_CSV="${TRAIN_CSV:-data/train.csv}"
DEV_CSV="${DEV_CSV:-data/dev.csv}"
TEST_CSV="${TEST_CSV:-data/test.csv}"

TRAIN_LIP_CACHE_DIR="${TRAIN_LIP_CACHE_DIR:-lip_cache/train}"
DEV_LIP_CACHE_DIR="${DEV_LIP_CACHE_DIR:-lip_cache/dev}"
TEST_LIP_CACHE_DIR="${TEST_LIP_CACHE_DIR:-lip_cache/test}"

PRETRAINED_VISUAL_PATH="${PRETRAINED_VISUAL_PATH:-../../pretrained/video/frcnn_128_512.backbone.pth.tar}"
CHECKPOINT="${CHECKPOINT:-exp_journal/${RUN_NAME}/checkpoints/best.pt}"

OUT_ROOT="${OUT_ROOT:-exp_journal/critic_labels/${RUN_NAME}}"
SPLITS="${SPLITS:-train dev test}"

CRITIC_NAME="${CRITIC_NAME:-qwen2_5_omni_3b}"
MODEL_PATH="${MODEL_PATH:-../../llm-models/Qwen2.5-Omni-3B}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
VIDEO_SAMPLE_FPS="${VIDEO_SAMPLE_FPS:-2.0}"
MAX_VIDEO_FRAMES="${MAX_VIDEO_FRAMES:-16}"
LIMIT="${LIMIT:-}"
RESUME_LABELS="${RESUME_LABELS:-1}"
OVERWRITE_LABELS="${OVERWRITE_LABELS:-0}"
MAX_LABEL_ERRORS="${MAX_LABEL_ERRORS:-1000}"

MAMBA_ARGS=(
  --mamba-layers 4
  --mamba-state-dim 16
  --mamba-conv-kernel 4
  --mamba-expand 2
  --mamba-dropout 0.0
)

csv_for_split() {
  case "$1" in
    train) echo "$TRAIN_CSV" ;;
    dev) echo "$DEV_CSV" ;;
    test) echo "$TEST_CSV" ;;
    *)
      echo "Unknown split: $1" >&2
      exit 1
      ;;
  esac
}

lip_cache_for_split() {
  case "$1" in
    train) echo "$TRAIN_LIP_CACHE_DIR" ;;
    dev) echo "$DEV_LIP_CACHE_DIR" ;;
    test) echo "$TEST_LIP_CACHE_DIR" ;;
    *)
      echo "Unknown split: $1" >&2
      exit 1
      ;;
  esac
}

require_inputs() {
  if [[ ! -f "$CHECKPOINT" ]]; then
    echo "Missing checkpoint: ${CHECKPOINT}" >&2
    exit 1
  fi

  if [[ "$FUSION_TYPE" != "audio_only" && ! -f "$PRETRAINED_VISUAL_PATH" ]]; then
    echo "Missing pretrained visual frontend: ${PRETRAINED_VISUAL_PATH}" >&2
    exit 1
  fi

  if [[ "$CRITIC_NAME" == "qwen2_5_omni_3b" || "$CRITIC_NAME" == "qwen" || "$CRITIC_NAME" == "qwen_omni" ]]; then
    if [[ ! -d "$MODEL_PATH" ]]; then
      echo "Missing Qwen Omni model directory: ${MODEL_PATH}" >&2
      echo "Set MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-3B, or smoke-test with:" >&2
      echo "  CRITIC_NAME=dummy_omni_teacher LIMIT=5 bash generate_label.sh" >&2
      exit 1
    fi
  fi
}

build_critic_csv() {
  local split_csv="$1"
  local enhanced_dir="$2"
  local critic_csv="$3"

  "$PYTHON_BIN" - "$split_csv" "$enhanced_dir" "$critic_csv" <<'PY'
import csv
import sys
from pathlib import Path

split_csv = Path(sys.argv[1])
enhanced_dir = Path(sys.argv[2])
critic_csv = Path(sys.argv[3])

with split_csv.open(newline="") as handle:
    rows = list(csv.DictReader(handle))

critic_csv.parent.mkdir(parents=True, exist_ok=True)
with critic_csv.open("w", newline="") as handle:
    fieldnames = ["clean_path", "noisy_path", "enhanced_path", "video_path"]
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    missing = []
    for index, row in enumerate(rows):
        enhanced_path = enhanced_dir / f"enhanced_{index:05d}.wav"
        if not enhanced_path.exists():
            missing.append(str(enhanced_path))
        writer.writerow({
            "clean_path": row["clean_path"],
            "noisy_path": row["noisy_path"],
            "enhanced_path": str(enhanced_path),
            "video_path": row.get("video_path", ""),
        })

if missing:
    preview = "\n".join(missing[:10])
    raise SystemExit(f"Missing {len(missing)} enhanced WAV files. First missing files:\n{preview}")

print(f"Wrote {len(rows)} rows to {critic_csv}")
PY
}

generate_for_split() {
  local split="$1"
  local split_csv
  local effective_csv
  local lip_cache_dir
  local split_root
  local enhanced_dir
  local eval_dir
  local critic_csv
  local output_jsonl
  local error_jsonl
  local expected_count
  local current_count

  split_csv="$(csv_for_split "$split")"
  lip_cache_dir="$(lip_cache_for_split "$split")"
  split_root="${OUT_ROOT}/${split}"
  enhanced_dir="${split_root}/enhanced_wavs"
  eval_dir="${split_root}/eval_with_saved_audio"
  critic_csv="${split_root}/critic_input.csv"
  output_jsonl="${split_root}/critic_labels.jsonl"
  error_jsonl="${split_root}/critic_label_errors.jsonl"

  effective_csv="$split_csv"
  if [[ -n "$LIMIT" ]]; then
    effective_csv="${split_root}/input_limit_${LIMIT}.csv"
    "$PYTHON_BIN" - "$split_csv" "$effective_csv" "$LIMIT" <<'PY'
import csv
import sys
from pathlib import Path

source = Path(sys.argv[1])
destination = Path(sys.argv[2])
limit = int(sys.argv[3])
if limit <= 0:
    raise SystemExit('LIMIT must be a positive integer')

with source.open(newline='') as handle:
    reader = csv.DictReader(handle)
    rows = []
    for index, row in enumerate(reader):
        if index >= limit:
            break
        rows.append(row)

destination.parent.mkdir(parents=True, exist_ok=True)
with destination.open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=reader.fieldnames)
    writer.writeheader()
    writer.writerows(rows)
print(f'Wrote deterministic subset: {len(rows)} rows -> {destination}')
PY
  fi

  if [[ ! -f "$effective_csv" ]]; then
    echo "Missing ${split} CSV: ${split_csv}" >&2
    exit 1
  fi

  mkdir -p "$split_root" "$enhanced_dir" "$eval_dir"

  expected_count="$(($(wc -l < "$effective_csv") - 1))"
  current_count="$(find "$enhanced_dir" -maxdepth 1 -type f -name 'enhanced_*.wav' | wc -l)"

  echo
  echo "============================================================"
  echo "Split: ${split}"
  echo "Source CSV: ${split_csv}"
  echo "Effective CSV: ${effective_csv}"
  echo "Lip cache: ${lip_cache_dir}"
  echo "Expected samples: ${expected_count}"
  echo "Enhanced WAV directory: ${enhanced_dir}"
  echo "Critic input CSV: ${critic_csv}"
  echo "Output JSONL: ${output_jsonl}"
  echo "Error JSONL: ${error_jsonl}"

  if [[ "$current_count" -lt "$expected_count" ]]; then
    echo
    echo "Step 1/3 (${split}): generating enhanced WAVs"
    "$PYTHON_BIN" "$EVAL_PY" \
      --csv "$effective_csv" \
      --model-type "$MODEL_TYPE" \
      --fusion-type "$FUSION_TYPE" \
      --visual-encoder-type "$VISUAL_ENCODER_TYPE" \
      --pretrained-visual-path "$PRETRAINED_VISUAL_PATH" \
      --lip-cache-dir "$lip_cache_dir" \
      --checkpoint "$CHECKPOINT" \
      --save-dir "$enhanced_dir" \
      --eval-dir "$eval_dir" \
      --reuse-enhanced \
      --skip-metrics \
      "${MAMBA_ARGS[@]}"
  else
    echo
    echo "Step 1/3 (${split}): enhanced WAVs already exist (${current_count}/${expected_count}); skipping evaluation"
  fi

  echo
  echo "Step 2/3 (${split}): building critic input CSV"
  build_critic_csv "$effective_csv" "$enhanced_dir" "$critic_csv"

  echo
  echo "Step 3/3 (${split}): generating critic labels"
  local label_args=(
    --csv "$critic_csv"
    --output-jsonl "$output_jsonl"
    --error-jsonl "$error_jsonl"
    --max-errors "$MAX_LABEL_ERRORS"
    --critic-name "$CRITIC_NAME"
    --model-path "$MODEL_PATH"
    --max-new-tokens "$MAX_NEW_TOKENS"
    --video-sample-fps "$VIDEO_SAMPLE_FPS"
    --max-video-frames "$MAX_VIDEO_FRAMES"
  )

  if [[ -n "$LIMIT" ]]; then
    label_args+=(--limit "$LIMIT")
  fi

  if [[ "$OVERWRITE_LABELS" == "1" ]]; then
    label_args+=(--overwrite)
  elif [[ "$RESUME_LABELS" != "1" ]]; then
    label_args+=(--no-resume)
  fi

  "$PYTHON_BIN" "$LABEL_PY" "${label_args[@]}"
}

echo "AVSE3 critic label generation"
echo "Working directory: $(pwd)"
echo "Python: ${PYTHON_BIN}"
echo "Run name: ${RUN_NAME}"
echo "Checkpoint: ${CHECKPOINT}"
echo "Splits: ${SPLITS}"
echo "Output root: ${OUT_ROOT}"
echo "Critic: ${CRITIC_NAME}"
echo "Resume labels: ${RESUME_LABELS}"
echo "Overwrite labels: ${OVERWRITE_LABELS}"
echo "Max label errors: ${MAX_LABEL_ERRORS}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"

require_inputs

for split in $SPLITS; do
  generate_for_split "$split"
done

echo
echo "Done."
echo "Critic label root: ${OUT_ROOT}"
