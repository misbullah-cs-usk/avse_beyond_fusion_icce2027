#!/usr/bin/env bash
set -euo pipefail

# Corrected publication experiments. This script is intentionally separate from
# v2 so a running v2 process keeps its legacy fusion, Q-Former, and critic paths.
# Run this only after v2 has finished:
#   bash run_exp_ready_for_journal_v3_corrected.sh

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-GPU-8071de9e-a954-9331-5885-7a5094045111}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TRAIN_PY="../../train.py"
EVAL_PY="../../evaluate.py"
CRITIC_TRAIN_PY="../../tools/train_distilled_critic.py"

TRAIN_CSV="${TRAIN_CSV:-data/train.csv}"
DEV_CSV="${DEV_CSV:-data/dev.csv}"
TEST_CSV="${TEST_CSV:-data/test.csv}"
TRAIN_LIP_CACHE="${TRAIN_LIP_CACHE:-lip_cache/train}"
DEV_LIP_CACHE="${DEV_LIP_CACHE:-lip_cache/dev}"
TEST_LIP_CACHE="${TEST_LIP_CACHE:-lip_cache/test}"

RUNS_DIR="${RUNS_DIR:-exp_journal_v3_corrected}"
TRAIN_FRACTION="${TRAIN_FRACTION:-1.0}"
DEV_FRACTION="${DEV_FRACTION:-1.0}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"
FORCE_EVAL="${FORCE_EVAL:-0}"

PRETRAINED_RESNET="${PRETRAINED_RESNET:-../../pretrained/video/frcnn_128_512.backbone.pth.tar}"
WAVLM_CKPT="${WAVLM_CKPT:-../../pretrained/wavlm/WavLM-Large.pt}"
TRAIN_CRITIC_LABELS="${TRAIN_CRITIC_LABELS:-exp_journal/critic_labels/stft_mamba_gated_pretrained_resnet_journal/train/critic_labels.jsonl}"
DEV_CRITIC_LABELS="${DEV_CRITIC_LABELS:-exp_journal/critic_labels/stft_mamba_gated_pretrained_resnet_journal/dev/critic_labels.jsonl}"
MULTIMODAL_CRITIC_CKPT="${MULTIMODAL_CRITIC_CKPT:-../../pretrained/critics/multimodal_distilled_critic.pt}"

RUN_FUSION_ABLATIONS="${RUN_FUSION_ABLATIONS:-1}"
RUN_QFORMER_ABLATIONS="${RUN_QFORMER_ABLATIONS:-1}"
RUN_CRITIC_ABLATIONS="${RUN_CRITIC_ABLATIONS:-1}"
RUN_COMPLETE_METHOD="${RUN_COMPLETE_METHOD:-1}"

COMMON_TRAIN_ARGS=(
  --train-csv "$TRAIN_CSV"
  --dev-csv "$DEV_CSV"
  --train-fraction "$TRAIN_FRACTION"
  --dev-fraction "$DEV_FRACTION"
  --subset-seed 42
  --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE"
  --learning-rate 1e-4
  --patience 12
  --min-delta 1e-4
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

QFORMER_FIXED_ARGS=(
  --use-qformer
  --qformer-type fixed
  --qformer-fixed-token-count 4
)

QFORMER_DYNAMIC_ARGS=(
  --use-qformer
  --qformer-type dynamic
  --qformer-max-tokens 12
  --qformer-budgets 1,2,4,8,12
  --qformer-controller-type trainable
  --qformer-differentiable
  --qformer-gumbel-temperature 1.0
)

QFORMER_DYNAMIC_TRAIN_ARGS=(
  "${QFORMER_DYNAMIC_ARGS[@]}"
  --use-token-cost-loss
  --token-cost-weight 0.01
)

run_cmd() {
  echo
  echo ">>> $*"
  "$@"
}

require_file() {
  if [[ ! -f "$1" ]]; then
    echo "Missing $2: $1" >&2
    return 1
  fi
}

train_eval() {
  local run_name="$1"
  local model_type="$2"
  local fusion_type="$3"
  shift 3
  local train_extra=()
  local eval_extra=()
  local after_separator=0
  for argument in "$@"; do
    if [[ "$argument" == "::" ]]; then
      after_separator=1
    elif [[ "$after_separator" == "0" ]]; then
      train_extra+=("$argument")
    else
      eval_extra+=("$argument")
    fi
  done

  local checkpoint="$RUNS_DIR/$run_name/checkpoints/best.pt"
  local eval_dir="$RUNS_DIR/$run_name/eval_full_test"
  if [[ ! -f "$checkpoint" ]]; then
    run_cmd "$PYTHON_BIN" "$TRAIN_PY" \
      "${COMMON_TRAIN_ARGS[@]}" \
      --model-type "$model_type" \
      --fusion-type "$fusion_type" \
      --run-name "$run_name" \
      "${train_extra[@]}"
  else
    echo ">>> Skip train: $checkpoint already exists"
  fi

  if [[ "$FORCE_EVAL" == "1" || ! -f "$eval_dir/eval_metrics.json" ]]; then
    run_cmd "$PYTHON_BIN" "$EVAL_PY" \
      --csv "$TEST_CSV" \
      --model-type "$model_type" \
      --fusion-type "$fusion_type" \
      --checkpoint "$checkpoint" \
      --eval-dir "$eval_dir" \
      "${eval_extra[@]}"
  else
    echo ">>> Skip eval: $eval_dir/eval_metrics.json already exists"
  fi
}

train_multimodal_critic() {
  if [[ -f "$MULTIMODAL_CRITIC_CKPT" ]]; then
    echo ">>> Skip critic distillation: $MULTIMODAL_CRITIC_CKPT already exists"
    return
  fi
  require_file "$TRAIN_CRITIC_LABELS" "training critic labels"
  require_file "$DEV_CRITIC_LABELS" "development critic labels"
  run_cmd "$PYTHON_BIN" "$CRITIC_TRAIN_PY" \
    --labels-jsonl "$TRAIN_CRITIC_LABELS" \
    --dev-labels-jsonl "$DEV_CRITIC_LABELS" \
    --output-checkpoint "$MULTIMODAL_CRITIC_CKPT" \
    --critic-type multimodal \
    --lip-cache-dir "$TRAIN_LIP_CACHE" \
    --dev-lip-cache-dir "$DEV_LIP_CACHE" \
    --pretrained-visual-path "$PRETRAINED_RESNET" \
    --num-video-frames 75 \
    --batch-size 8 \
    --epochs 20 \
    --learning-rate 1e-4
}

require_file "$PRETRAINED_RESNET" "pretrained visual frontend"
mkdir -p "$RUNS_DIR"

if [[ "$RUN_FUSION_ABLATIONS" == "1" ]]; then
  echo "========== Phase 1: corrected fusion ablations =========="
  train_eval stft_crn_true_concat_full_journal_v3 stft_crn true_concat \
    "${VISUAL_TRAIN_ARGS[@]}" :: "${VISUAL_EVAL_ARGS[@]}"
  train_eval stft_crn_static_gated_full_journal_v3 stft_crn static_gated \
    "${VISUAL_TRAIN_ARGS[@]}" :: "${VISUAL_EVAL_ARGS[@]}"
  train_eval stft_crn_adaptive_gated_full_journal_v3 stft_crn adaptive_gated \
    "${VISUAL_TRAIN_ARGS[@]}" :: "${VISUAL_EVAL_ARGS[@]}"
  train_eval stft_mamba_true_concat_full_journal_v3 stft_mamba true_concat \
    "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" :: "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"
  train_eval stft_mamba_static_gated_full_journal_v3 stft_mamba static_gated \
    "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" :: "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"
  train_eval stft_mamba_adaptive_gated_full_journal_v3 stft_mamba adaptive_gated \
    "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" :: "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"
fi

if [[ "$RUN_QFORMER_ABLATIONS" == "1" ]]; then
  echo "========== Phase 2: fixed versus differentiable dynamic Q-Former =========="
  train_eval stft_crn_adaptive_gated_qformer_fixed4_full_journal_v3 stft_crn adaptive_gated \
    "${VISUAL_TRAIN_ARGS[@]}" "${QFORMER_FIXED_ARGS[@]}" :: \
    "${VISUAL_EVAL_ARGS[@]}" "${QFORMER_FIXED_ARGS[@]}"
  train_eval stft_crn_adaptive_gated_qformer_dynamic_full_journal_v3 stft_crn adaptive_gated \
    "${VISUAL_TRAIN_ARGS[@]}" "${QFORMER_DYNAMIC_TRAIN_ARGS[@]}" :: \
    "${VISUAL_EVAL_ARGS[@]}" "${QFORMER_DYNAMIC_ARGS[@]}"
  train_eval stft_mamba_adaptive_gated_qformer_fixed4_full_journal_v3 stft_mamba adaptive_gated \
    "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" "${QFORMER_FIXED_ARGS[@]}" :: \
    "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}" "${QFORMER_FIXED_ARGS[@]}"
  train_eval stft_mamba_adaptive_gated_qformer_dynamic_full_journal_v3 stft_mamba adaptive_gated \
    "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" "${QFORMER_DYNAMIC_TRAIN_ARGS[@]}" :: \
    "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}" "${QFORMER_DYNAMIC_ARGS[@]}"
fi

if [[ "$RUN_CRITIC_ABLATIONS" == "1" || "$RUN_COMPLETE_METHOD" == "1" ]]; then
  echo "========== Distill multimodal critic =========="
  train_multimodal_critic
fi

if [[ "$RUN_CRITIC_ABLATIONS" == "1" ]]; then
  echo "========== Phase 3: multimodal critic ablations =========="
  train_eval stft_crn_adaptive_gated_multimodal_critic_full_journal_v3 stft_crn adaptive_gated \
    "${VISUAL_TRAIN_ARGS[@]}" --use-critic-reward-loss --critic-type multimodal \
    --critic-checkpoint-path "$MULTIMODAL_CRITIC_CKPT" --critic-reward-weight 0.05 :: \
    "${VISUAL_EVAL_ARGS[@]}"
  train_eval stft_mamba_adaptive_gated_multimodal_critic_full_journal_v3 stft_mamba adaptive_gated \
    "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" --use-critic-reward-loss --critic-type multimodal \
    --critic-checkpoint-path "$MULTIMODAL_CRITIC_CKPT" --critic-reward-weight 0.05 :: \
    "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"
  train_eval stft_crn_adaptive_gated_multimodal_critic_ranking_full_journal_v3 stft_crn adaptive_gated \
    "${VISUAL_TRAIN_ARGS[@]}" --use-critic-reward-loss --critic-type multimodal \
    --critic-checkpoint-path "$MULTIMODAL_CRITIC_CKPT" --critic-reward-weight 0.05 \
    --use-ranking-loss --ranking-weight 0.02 --ranking-margin 0.1 :: \
    "${VISUAL_EVAL_ARGS[@]}"
  train_eval stft_mamba_adaptive_gated_multimodal_critic_ranking_full_journal_v3 stft_mamba adaptive_gated \
    "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" --use-critic-reward-loss --critic-type multimodal \
    --critic-checkpoint-path "$MULTIMODAL_CRITIC_CKPT" --critic-reward-weight 0.05 \
    --use-ranking-loss --ranking-weight 0.02 --ranking-margin 0.1 :: \
    "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"
fi

if [[ "$RUN_COMPLETE_METHOD" == "1" ]]; then
  echo "========== Phase 4: complete corrected method =========="
  require_file "$WAVLM_CKPT" "WavLM checkpoint"
  train_eval stft_crn_adatoken_omnicritic_complete_full_journal_v3 stft_crn adaptive_gated \
    "${VISUAL_TRAIN_ARGS[@]}" "${QFORMER_DYNAMIC_TRAIN_ARGS[@]}" \
    --use-wavlm-loss --wavlm-model-size large --wavlm-checkpoint-path "$WAVLM_CKPT" --wavlm-loss-weight 0.05 \
    --use-uw-so-loss --uw-so-temperature 2.0 \
    --use-critic-reward-loss --critic-type multimodal --critic-checkpoint-path "$MULTIMODAL_CRITIC_CKPT" \
    --critic-reward-weight 0.05 --use-ranking-loss --ranking-weight 0.02 --ranking-margin 0.1 :: \
    "${VISUAL_EVAL_ARGS[@]}" "${QFORMER_DYNAMIC_ARGS[@]}"
  train_eval stft_mamba_adatoken_omnicritic_complete_full_journal_v3 stft_mamba adaptive_gated \
    "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" "${QFORMER_DYNAMIC_TRAIN_ARGS[@]}" \
    --use-wavlm-loss --wavlm-model-size large --wavlm-checkpoint-path "$WAVLM_CKPT" --wavlm-loss-weight 0.05 \
    --use-uw-so-loss --uw-so-temperature 2.0 \
    --use-critic-reward-loss --critic-type multimodal --critic-checkpoint-path "$MULTIMODAL_CRITIC_CKPT" \
    --critic-reward-weight 0.05 --use-ranking-loss --ranking-weight 0.02 --ranking-margin 0.1 :: \
    "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}" "${QFORMER_DYNAMIC_ARGS[@]}"
fi

echo "Corrected v3 experiments finished. Results: $RUNS_DIR"
