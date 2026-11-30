#!/usr/bin/env bash
set -euo pipefail

# Focused full-data journal experiment suite.
#
# Goal:
#   1. Re-train the best current families on the full AVSE3 train/dev data.
#   2. Compare only the strongest backbones: STFT CRN and STFT Mamba.
#   3. Compare only the most promising AV fusions: concat and gated.
#   4. Add publication-oriented Q-Former and Omni-critic ablations.
#
# Run from anywhere:
#   bash egs/avse3/run_exp_ready_for_journal_v2_best.sh

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-GPU-8071de9e-a954-9331-5885-7a5094045111}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TRAIN_PY="../../train.py"
EVAL_PY="../../src/evaluate.py"
NOISY_EVAL_PY="../../tools/evaluate_noisy_baseline.py"
CRITIC_TRAIN_PY="../../tools/train_distilled_critic.py"

TRAIN_CSV="${TRAIN_CSV:-data/train.csv}"
DEV_CSV="${DEV_CSV:-data/dev.csv}"
TEST_CSV="${TEST_CSV:-data/test.csv}"

TRAIN_LIP_CACHE="${TRAIN_LIP_CACHE:-lip_cache/train}"
DEV_LIP_CACHE="${DEV_LIP_CACHE:-lip_cache/dev}"
TEST_LIP_CACHE="${TEST_LIP_CACHE:-lip_cache/test}"

RUNS_DIR="${RUNS_DIR:-exp_journal_v2_best}"
TRAIN_FRACTION="${TRAIN_FRACTION:-1.0}"
DEV_FRACTION="${DEV_FRACTION:-1.0}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
PATIENCE="${PATIENCE:-12}"
MIN_DELTA="${MIN_DELTA:-1e-4}"
SUBSET_SEED="${SUBSET_SEED:-42}"
FORCE_EVAL="${FORCE_EVAL:-0}"
EVAL_ONLY="${EVAL_ONLY:-0}"
METRIC_WORKERS="${METRIC_WORKERS:-8}"
REUSE_ENHANCED="${REUSE_ENHANCED:-1}"
INFERENCE_CHUNK_BATCH_SIZE="${INFERENCE_CHUNK_BATCH_SIZE:-8}"

EVAL_PIPELINE_ARGS=(
  --metric-workers "$METRIC_WORKERS"
  --inference-chunk-batch-size "$INFERENCE_CHUNK_BATCH_SIZE"
)
if [[ "$REUSE_ENHANCED" == "1" ]]; then
  EVAL_PIPELINE_ARGS+=(--reuse-enhanced)
fi

PRETRAINED_RESNET="${PRETRAINED_RESNET:-../../pretrained/video/frcnn_128_512.backbone.pth.tar}"
WAVLM_CKPT="${WAVLM_CKPT:-../../pretrained/wavlm/WavLM-Large.pt}"
CRITIC_LABELS_JSONL="${CRITIC_LABELS_JSONL:-exp_journal/critic_labels/stft_mamba_gated_pretrained_resnet_journal/train/critic_labels.jsonl}"
CRITIC_CKPT="${CRITIC_CKPT:-../../pretrained/critics/distilled_critic.pt}"
TRAIN_CRITIC_IF_MISSING="${TRAIN_CRITIC_IF_MISSING:-1}"

RUN_NOISY="${RUN_NOISY:-0}"
RUN_CORE="${RUN_CORE:-0}"
RUN_WAVLM_BEST="${RUN_WAVLM_BEST:-0}"
RUN_QFORMER="${RUN_QFORMER:-1}"
RUN_CRITIC="${RUN_CRITIC:-1}"
RUN_CRITIC_RANKING="${RUN_CRITIC_RANKING:-1}"

COMMON_TRAIN_ARGS=(
  --train-csv "$TRAIN_CSV"
  --dev-csv "$DEV_CSV"
  --train-fraction "$TRAIN_FRACTION"
  --dev-fraction "$DEV_FRACTION"
  --subset-seed "$SUBSET_SEED"
  --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE"
  --learning-rate "$LEARNING_RATE"
  --patience "$PATIENCE"
  --min-delta "$MIN_DELTA"
  --runs-dir "$RUNS_DIR"
  --lr-scheduler-type reduce_on_plateau
  --lr-scheduler-monitor dev_loss
  --lr-scheduler-factor 0.5
  --lr-scheduler-patience 3
  --lr-scheduler-threshold 1e-4
  --lr-scheduler-threshold-mode abs
  --lr-scheduler-cooldown 1
  --min-learning-rate 1e-6
)

MAMBA_ARGS=(
  --mamba-layers 4
  --mamba-state-dim 16
  --mamba-conv-kernel 4
  --mamba-expand 2
  --mamba-dropout 0.0
)

PRETRAINED_VISUAL_ARGS=(
  --visual-encoder-type pretrained_resnet
  --pretrained-visual-path "$PRETRAINED_RESNET"
)

LIP_TRAIN_ARGS=(
  --lip-cache-dir "$TRAIN_LIP_CACHE"
  --dev-lip-cache-dir "$DEV_LIP_CACHE"
)

LIP_EVAL_ARGS=(
  --lip-cache-dir "$TEST_LIP_CACHE"
)

QFORMER_DYNAMIC_TRAIN_ARGS=(
  --use-qformer
  --qformer-type dynamic
  --qformer-max-tokens 12
  --qformer-budgets 1,2,4,8,12
  --qformer-controller-type trainable
  --use-token-cost-loss
  --token-cost-weight 0.01
)

QFORMER_DYNAMIC_EVAL_ARGS=(
  --use-qformer
  --qformer-type dynamic
  --qformer-max-tokens 12
  --qformer-budgets 1,2,4,8,12
  --qformer-controller-type trainable
)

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
  local fusion_type="$3"
  shift 3

  local separator_seen=0
  local train_extra=()
  local eval_extra=()
  for arg in "$@"; do
    if [[ "$arg" == "::" ]]; then
      separator_seen=1
      continue
    fi
    if [[ "$separator_seen" == "0" ]]; then
      train_extra+=("$arg")
    else
      eval_extra+=("$arg")
    fi
  done

  local checkpoint="$RUNS_DIR/$run_name/checkpoints/best.pt"
  local eval_dir="$RUNS_DIR/$run_name/eval_full_test"
  local eval_metrics="$eval_dir/eval_metrics.json"

  if [[ ! -f "$checkpoint" ]]; then
    if [[ "$EVAL_ONLY" == "1" ]]; then
      echo
      echo ">>> Skip in evaluation-only mode: no checkpoint at $checkpoint"
      return 0
    else
      run_cmd "$PYTHON_BIN" "$TRAIN_PY" \
        "${COMMON_TRAIN_ARGS[@]}" \
        --model-type "$model_type" \
        --fusion-type "$fusion_type" \
        --run-name "$run_name" \
        "${train_extra[@]}"
    fi
  else
    echo
    echo ">>> Skip train: $checkpoint already exists"
  fi

  if [[ -f "$checkpoint" ]]; then
    if [[ "$FORCE_EVAL" != "1" && -f "$eval_metrics" ]]; then
      echo
      echo ">>> Skip eval: $eval_metrics already exists"
    else
      run_cmd "$PYTHON_BIN" "$EVAL_PY" \
        --csv "$TEST_CSV" \
        --model-type "$model_type" \
        --fusion-type "$fusion_type" \
        --checkpoint "$checkpoint" \
        --eval-dir "$eval_dir" \
        "${EVAL_PIPELINE_ARGS[@]}" \
        "${eval_extra[@]}"
    fi
  else
    echo "No checkpoint found for $run_name after training; evaluation skipped." >&2
    return 1
  fi
}

prepare_critic_checkpoint() {
  if [[ "$RUN_CRITIC" != "1" && "$RUN_CRITIC_RANKING" != "1" ]]; then
    return 0
  fi
  if [[ -f "$CRITIC_CKPT" ]]; then
    echo
    echo ">>> Critic checkpoint found: $CRITIC_CKPT"
    return 0
  fi
  if [[ "$EVAL_ONLY" == "1" ]]; then
    echo
    echo ">>> Skip critic experiments in evaluation-only mode: missing $CRITIC_CKPT"
    return 1
  fi
  if [[ "$TRAIN_CRITIC_IF_MISSING" != "1" ]]; then
    echo
    echo ">>> Skip critic experiments: missing $CRITIC_CKPT"
    echo ">>> Set TRAIN_CRITIC_IF_MISSING=1 or CRITIC_CKPT=/path/to/distilled_critic.pt"
    return 1
  fi
  require_file "$CRITIC_LABELS_JSONL" "critic labels JSONL"
  run_cmd "$PYTHON_BIN" "$CRITIC_TRAIN_PY" \
    --labels-jsonl "$CRITIC_LABELS_JSONL" \
    --output-checkpoint "$CRITIC_CKPT" \
    --batch-size 32 \
    --epochs 20 \
    --learning-rate 1e-3
}

echo "AVSE3 journal v2 best experiment suite"
echo "Working directory: $(pwd)"
echo "Python: $PYTHON_BIN"
echo "Runs directory: $RUNS_DIR"
echo "Train fraction: $TRAIN_FRACTION"
echo "Dev fraction: $DEV_FRACTION"
echo "Epochs: $EPOCHS"
echo "Force eval: $FORCE_EVAL"
echo "Evaluation only: $EVAL_ONLY"
echo "Metric workers: $METRIC_WORKERS"
echo "Inference chunk batch size: $INFERENCE_CHUNK_BATCH_SIZE"
echo "Reuse enhanced audio: $REUSE_ENHANCED"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "WavLM checkpoint: $WAVLM_CKPT"
echo "Critic labels: $CRITIC_LABELS_JSONL"
echo "Critic checkpoint: $CRITIC_CKPT"

mkdir -p "$RUNS_DIR"
require_file "$PRETRAINED_RESNET" "pretrained ResNet visual frontend"

if [[ "$RUN_NOISY" == "1" ]]; then
  noisy_eval_metrics="$RUNS_DIR/noisy_mixture_test/eval_full_test/eval_metrics.json"
  if [[ "$FORCE_EVAL" != "1" && -f "$noisy_eval_metrics" ]]; then
    echo
    echo ">>> Skip noisy eval: $noisy_eval_metrics already exists"
  else
    run_cmd "$PYTHON_BIN" "$NOISY_EVAL_PY" \
      --test-csv "$TEST_CSV" \
      --output-dir "$RUNS_DIR/noisy_mixture_test/eval_full_test"
  fi
fi

if [[ "$RUN_CORE" == "1" ]]; then
  echo
  echo "========== Phase 1: Full-data CRN/Mamba core comparison =========="

  train_eval stft_crn_audio_only_full_journal_v2 stft_crn audio_only ::

  train_eval stft_mamba_audio_only_full_journal_v2 stft_mamba audio_only \
    "${MAMBA_ARGS[@]}" :: \
    "${MAMBA_ARGS[@]}"

  train_eval stft_crn_concat_pretrained_resnet_full_journal_v2 stft_crn concat \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  train_eval stft_crn_gated_pretrained_resnet_full_journal_v2 stft_crn gated \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  train_eval stft_crn_adaptive_gated_pretrained_resnet_full_journal_v2 stft_crn gated \
    "${PRETRAINED_VISUAL_ARGS[@]}" --use-adaptive-modality-gate "${LIP_TRAIN_ARGS[@]}" :: \
    "${PRETRAINED_VISUAL_ARGS[@]}" --use-adaptive-modality-gate "${LIP_EVAL_ARGS[@]}"

  train_eval stft_mamba_concat_pretrained_resnet_full_journal_v2 stft_mamba concat \
    "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
    "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  train_eval stft_mamba_gated_pretrained_resnet_full_journal_v2 stft_mamba gated \
    "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
    "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"
fi

if [[ "$RUN_WAVLM_BEST" == "1" ]]; then
  echo
  echo "========== Phase 2: WavLM/UW-SO on strongest gated AV settings =========="
  if [[ -f "$WAVLM_CKPT" ]]; then
    train_eval stft_crn_gated_pretrained_resnet_wavlm_full_journal_v2 stft_crn gated \
      "${PRETRAINED_VISUAL_ARGS[@]}" --use-wavlm-loss --wavlm-model-size large --wavlm-checkpoint-path "$WAVLM_CKPT" --wavlm-loss-weight 0.05 "${LIP_TRAIN_ARGS[@]}" :: \
      "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

    train_eval stft_crn_gated_pretrained_resnet_wavlm_uw_so_full_journal_v2 stft_crn gated \
      "${PRETRAINED_VISUAL_ARGS[@]}" --use-wavlm-loss --wavlm-model-size large --wavlm-checkpoint-path "$WAVLM_CKPT" --wavlm-loss-weight 0.05 --use-uw-so-loss --uw-so-temperature 2.0 "${LIP_TRAIN_ARGS[@]}" :: \
      "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

    train_eval stft_mamba_gated_pretrained_resnet_wavlm_full_journal_v2 stft_mamba gated \
      "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" --use-wavlm-loss --wavlm-model-size large --wavlm-checkpoint-path "$WAVLM_CKPT" --wavlm-loss-weight 0.05 "${LIP_TRAIN_ARGS[@]}" :: \
      "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

    train_eval stft_mamba_gated_pretrained_resnet_wavlm_uw_so_full_journal_v2 stft_mamba gated \
      "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" --use-wavlm-loss --wavlm-model-size large --wavlm-checkpoint-path "$WAVLM_CKPT" --wavlm-loss-weight 0.05 --use-uw-so-loss --uw-so-temperature 2.0 "${LIP_TRAIN_ARGS[@]}" :: \
      "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"
  else
    echo "Skip WavLM best-loss runs; missing $WAVLM_CKPT"
  fi
fi

if [[ "$RUN_QFORMER" == "1" ]]; then
  echo
  echo "========== Phase 3: Q-Former on strongest concat/gated settings =========="

  train_eval stft_crn_concat_pretrained_resnet_qformer_dynamic_full_journal_v2 stft_crn concat \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${QFORMER_DYNAMIC_TRAIN_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${QFORMER_DYNAMIC_EVAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  train_eval stft_crn_gated_pretrained_resnet_qformer_dynamic_full_journal_v2 stft_crn gated \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${QFORMER_DYNAMIC_TRAIN_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${QFORMER_DYNAMIC_EVAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  train_eval stft_mamba_concat_pretrained_resnet_qformer_dynamic_full_journal_v2 stft_mamba concat \
    "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${QFORMER_DYNAMIC_TRAIN_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
    "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${QFORMER_DYNAMIC_EVAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  train_eval stft_mamba_gated_pretrained_resnet_qformer_dynamic_full_journal_v2 stft_mamba gated \
    "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${QFORMER_DYNAMIC_TRAIN_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
    "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${QFORMER_DYNAMIC_EVAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"
fi

if [[ "$RUN_CRITIC" == "1" || "$RUN_CRITIC_RANKING" == "1" ]]; then
  echo
  echo "========== Phase 4: Omni-critic distilled reward/ranking ablations =========="
  if prepare_critic_checkpoint; then
    if [[ "$RUN_CRITIC" == "1" ]]; then
      train_eval stft_crn_gated_pretrained_resnet_critic_full_journal_v2 stft_crn gated \
        "${PRETRAINED_VISUAL_ARGS[@]}" --use-critic-reward-loss --critic-checkpoint-path "$CRITIC_CKPT" --critic-reward-weight 0.05 "${LIP_TRAIN_ARGS[@]}" :: \
        "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

      train_eval stft_mamba_gated_pretrained_resnet_critic_full_journal_v2 stft_mamba gated \
        "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" --use-critic-reward-loss --critic-checkpoint-path "$CRITIC_CKPT" --critic-reward-weight 0.05 "${LIP_TRAIN_ARGS[@]}" :: \
        "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"
    fi

    if [[ "$RUN_CRITIC_RANKING" == "1" ]]; then
      train_eval stft_crn_gated_pretrained_resnet_critic_ranking_full_journal_v2 stft_crn gated \
        "${PRETRAINED_VISUAL_ARGS[@]}" --use-critic-reward-loss --critic-checkpoint-path "$CRITIC_CKPT" --critic-reward-weight 0.05 --use-ranking-loss --ranking-weight 0.02 --ranking-margin 0.1 "${LIP_TRAIN_ARGS[@]}" :: \
        "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

      train_eval stft_mamba_gated_pretrained_resnet_critic_ranking_full_journal_v2 stft_mamba gated \
        "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" --use-critic-reward-loss --critic-checkpoint-path "$CRITIC_CKPT" --critic-reward-weight 0.05 --use-ranking-loss --ranking-weight 0.02 --ranking-margin 0.1 "${LIP_TRAIN_ARGS[@]}" :: \
        "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"
    fi
  fi
fi

echo
echo "Selected v2 best experiments finished."
echo "Collect metrics from: $RUNS_DIR/*/eval_full_test/eval_metrics.json"
