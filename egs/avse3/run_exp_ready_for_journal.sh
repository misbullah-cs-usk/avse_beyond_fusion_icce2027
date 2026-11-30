#!/usr/bin/env bash
set -euo pipefail

# Journal-ready AVSE3 experiment suite.
#
# Run from anywhere:
#   bash egs/avse3/run_exp_ready_for_journal.sh
#
# Design principle:
#   1. Establish mixture and audio-only baselines.
#   2. Compare strong audio backbones under the same loss and split.
#   3. Isolate the value/risk of visual information.
#   4. Test the proposed modality-balancing strategy.
#   5. Add perceptual/critic/Q-Former objectives as controlled ablations.
#   6. Re-run the most important systems with extra seeds for journal statistics.

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-GPU-8071de9e-a954-9331-5885-7a5094045111}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TRAIN_PY="../../train.py"
EVAL_PY="../../evaluate.py"
NOISY_EVAL_PY="../../tools/evaluate_noisy_baseline.py"

TRAIN_CSV="data/train.csv"
DEV_CSV="data/dev.csv"
TEST_CSV="data/test.csv"

TRAIN_LIP_CACHE="lip_cache/train"
DEV_LIP_CACHE="lip_cache/dev"
TEST_LIP_CACHE="lip_cache/test"

RUNS_DIR="${RUNS_DIR:-exp_journal}"
TRAIN_FRACTION="${TRAIN_FRACTION:-0.5}"
DEV_FRACTION="${DEV_FRACTION:-0.5}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
PATIENCE="${PATIENCE:-12}"
MIN_DELTA="${MIN_DELTA:-1e-4}"
SUBSET_SEED="${SUBSET_SEED:-42}"
FORCE_EVAL="${FORCE_EVAL:-0}"

PRETRAINED_RESNET="../../pretrained/video/frcnn_128_512.backbone.pth.tar"
OFFICIAL_VISUAL_FRONTEND="../../pretrained/video/visual_frontend_avse3.pt"
WAVLM_CKPT="../../pretrained/wavlm/WavLM-Large.pt"
AVHUBERT_CKPT="../../pretrained/avhubert/base_lrs3_iter5.pt"
CRITIC_CKPT="../../pretrained/critics/distilled_critic.pt"

RUN_BASELINES="${RUN_BASELINES:-0}"
RUN_AUDIO_BACKBONES="${RUN_AUDIO_BACKBONES:-0}"
RUN_AV_FUSION="${RUN_AV_FUSION:-0}"
RUN_MODALITY_BALANCING="${RUN_MODALITY_BALANCING:-0}"
RUN_LOSS_ABLATIONS="${RUN_LOSS_ABLATIONS:-1}"
RUN_QFORMER="${RUN_QFORMER:-0}"
RUN_CRITIC="${RUN_CRITIC:-0}"
RUN_REPLICATES="${RUN_REPLICATES:-0}"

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

require_file() {
  local path="$1"
  local label="$2"
  if [[ ! -f "$path" ]]; then
    echo "Missing $label: $path" >&2
    return 1
  fi
}

run_cmd() {
  echo
  echo ">>> $*"
  "$@"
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
    run_cmd "$PYTHON_BIN" "$TRAIN_PY" \
      "${COMMON_TRAIN_ARGS[@]}" \
      --model-type "$model_type" \
      --fusion-type "$fusion_type" \
      --run-name "$run_name" \
      "${train_extra[@]}"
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
        "${eval_extra[@]}"
    fi
  else
    echo "No checkpoint found for $run_name after training; evaluation skipped." >&2
    return 1
  fi
}

train_eval_seed() {
  local base_name="$1"
  local seed="$2"
  shift 2
  local old_seed="$SUBSET_SEED"
  SUBSET_SEED="$seed"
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
  train_eval "${base_name}_seed${seed}" "$@"
  SUBSET_SEED="$old_seed"
}

echo "Journal experiment suite"
echo "Working directory: $(pwd)"
echo "Python: $PYTHON_BIN"
echo "Runs directory: $RUNS_DIR"
echo "Train fraction: $TRAIN_FRACTION"
echo "Dev fraction: $DEV_FRACTION"
echo "Epochs: $EPOCHS"
echo "Force eval: $FORCE_EVAL"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

mkdir -p "$RUNS_DIR"

if [[ "$RUN_BASELINES" == "1" ]]; then
  echo
  echo "========== Phase 0: Input and challenge baselines =========="
  noisy_eval_metrics="$RUNS_DIR/noisy_mixture_test/eval_full_test/eval_metrics.json"
  if [[ "$FORCE_EVAL" != "1" && -f "$noisy_eval_metrics" ]]; then
    echo
    echo ">>> Skip noisy eval: $noisy_eval_metrics already exists"
  else
    run_cmd "$PYTHON_BIN" "$NOISY_EVAL_PY" \
      --test-csv "$TEST_CSV" \
      --output-dir "$RUNS_DIR/noisy_mixture_test/eval_full_test"
  fi

  echo
  echo "Official AVSE3 Keras .h5 baseline is intentionally not auto-run here."
  echo "The current toolkit evaluator is PyTorch-based; report the official result separately or add a Keras evaluator."
fi

if [[ "$RUN_AUDIO_BACKBONES" == "1" ]]; then
  echo
  echo "========== Phase 1: Audio-only backbone comparison =========="
  train_eval stft_crn_audio_only_journal stft_crn audio_only ::
  train_eval stft_mamba_audio_only_journal stft_mamba audio_only "${MAMBA_ARGS[@]}" :: "${MAMBA_ARGS[@]}"
  train_eval fullsubnet_audio_only_journal fullsubnet audio_only ::
  train_eval waveform_dprnn_audio_only_journal waveform_dprnn audio_only ::
  train_eval waveform_tcn_audio_only_journal waveform_tcn audio_only ::
  train_eval stft_unet_audio_only_journal stft_unet audio_only ::
  train_eval avse_baseline_audio_only_journal avse_baseline audio_only ::
fi

if [[ "$RUN_AV_FUSION" == "1" ]]; then
  echo
  echo "========== Phase 2: Visual frontend and fusion ablations =========="
  require_file "$PRETRAINED_RESNET" "pretrained ResNet visual frontend"

  #train_eval stft_crn_concat_pretrained_resnet_journal stft_crn concat \
  #  "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
  #  "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  #train_eval stft_crn_film_pretrained_resnet_journal stft_crn film \
  #  "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
  #  "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  #train_eval stft_crn_cross_attention_pretrained_resnet_journal stft_crn cross_attention \
  #  "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
  #  "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  #train_eval stft_crn_gated_pretrained_resnet_journal stft_crn gated \
  #  "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
  #  "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  #train_eval stft_mamba_film_pretrained_resnet_journal stft_mamba film \
  #  "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
  #  "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  #train_eval stft_mamba_gated_pretrained_resnet_journal stft_mamba gated \
  #  "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
  #  "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  train_eval fullsubnet_film_pretrained_resnet_journal fullsubnet film \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  train_eval fullsubnet_cross_attention_pretrained_resnet_journal fullsubnet cross_attention \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  if [[ -f "$OFFICIAL_VISUAL_FRONTEND" ]]; then
    train_eval avse_baseline_concat_official_frontend_journal avse_baseline concat \
      --pretrained-visual-path "$OFFICIAL_VISUAL_FRONTEND" "${LIP_TRAIN_ARGS[@]}" :: \
      --pretrained-visual-path "$OFFICIAL_VISUAL_FRONTEND" "${LIP_EVAL_ARGS[@]}"
  else
    echo "Skip trainable AVSE baseline AV run; missing $OFFICIAL_VISUAL_FRONTEND"
  fi
fi

if [[ "$RUN_MODALITY_BALANCING" == "1" ]]; then
  echo
  echo "========== Phase 3: Proposed modality balancing ablations =========="
  require_file "$PRETRAINED_RESNET" "pretrained ResNet visual frontend"

  train_eval stft_crn_film_pretrained_resnet_vdrop03_journal stft_crn film \
    "${PRETRAINED_VISUAL_ARGS[@]}" --visual-dropout 0.3 "${LIP_TRAIN_ARGS[@]}" :: \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  train_eval stft_crn_gated_pretrained_resnet_adaptive_gate_journal stft_crn gated \
    "${PRETRAINED_VISUAL_ARGS[@]}" --use-adaptive-modality-gate "${LIP_TRAIN_ARGS[@]}" :: \
    "${PRETRAINED_VISUAL_ARGS[@]}" --use-adaptive-modality-gate "${LIP_EVAL_ARGS[@]}"

  train_eval stft_crn_film_pretrained_resnet_modality_aux_journal stft_crn film \
    "${PRETRAINED_VISUAL_ARGS[@]}" --use-modality-aux-losses --audio-aux-loss-weight 0.2 --visual-aux-loss-weight 0.1 "${LIP_TRAIN_ARGS[@]}" :: \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  train_eval stft_crn_film_pretrained_resnet_modality_uw_so_journal stft_crn film \
    "${PRETRAINED_VISUAL_ARGS[@]}" --use-modality-aux-losses --use-modality-uw-so --modality-uw-so-temperature 2.0 --audio-aux-loss-weight 0.2 --visual-aux-loss-weight 0.1 "${LIP_TRAIN_ARGS[@]}" :: \
    "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

  train_eval stft_crn_gated_pretrained_resnet_vdrop_aux_moduwso_journal stft_crn gated \
    "${PRETRAINED_VISUAL_ARGS[@]}" --visual-dropout 0.3 --use-adaptive-modality-gate --use-modality-aux-losses --use-modality-uw-so --modality-uw-so-temperature 2.0 --audio-aux-loss-weight 0.2 --visual-aux-loss-weight 0.1 "${LIP_TRAIN_ARGS[@]}" :: \
    "${PRETRAINED_VISUAL_ARGS[@]}" --use-adaptive-modality-gate "${LIP_EVAL_ARGS[@]}"

  train_eval stft_mamba_gated_pretrained_resnet_vdrop_aux_moduwso_journal stft_mamba gated \
    "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" --visual-dropout 0.3 --use-adaptive-modality-gate --use-modality-aux-losses --use-modality-uw-so --modality-uw-so-temperature 2.0 --audio-aux-loss-weight 0.2 --visual-aux-loss-weight 0.1 "${LIP_TRAIN_ARGS[@]}" :: \
    "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" --use-adaptive-modality-gate "${LIP_EVAL_ARGS[@]}"
fi

if [[ "$RUN_LOSS_ABLATIONS" == "1" ]]; then
  echo
  echo "========== Phase 4: Objective and perceptual loss ablations =========="

  train_eval stft_crn_audio_only_uw_so_journal stft_crn audio_only \
    --use-uw-so-loss --uw-so-temperature 2.0 ::

  train_eval stft_mamba_audio_only_uw_so_journal stft_mamba audio_only \
    "${MAMBA_ARGS[@]}" --use-uw-so-loss --uw-so-temperature 2.0 :: \
    "${MAMBA_ARGS[@]}"

  if [[ -f "$WAVLM_CKPT" ]]; then
    train_eval stft_crn_audio_only_wavlm_journal stft_crn audio_only \
      --use-wavlm-loss --wavlm-model-size large --wavlm-checkpoint-path "$WAVLM_CKPT" --wavlm-loss-weight 0.05 ::

    train_eval stft_crn_audio_only_wavlm_uw_so_journal stft_crn audio_only \
      --use-wavlm-loss --wavlm-model-size large --wavlm-checkpoint-path "$WAVLM_CKPT" --wavlm-loss-weight 0.05 --use-uw-so-loss --uw-so-temperature 2.0 ::
  else
    echo "Skip WavLM loss ablations; missing $WAVLM_CKPT"
  fi

  if [[ -f "$AVHUBERT_CKPT" ]]; then
    train_eval stft_crn_audio_only_avhubert_audio_journal stft_crn audio_only \
      --use-avhubert-loss --avhubert-loss-mode audio --avhubert-distance cosine --avhubert-checkpoint-path "$AVHUBERT_CKPT" --avhubert-loss-weight 0.01 ::

    train_eval stft_crn_audio_only_avhubert_audio_uw_so_journal stft_crn audio_only \
      --use-avhubert-loss --avhubert-loss-mode audio --avhubert-distance cosine --avhubert-checkpoint-path "$AVHUBERT_CKPT" --avhubert-loss-weight 0.01 --use-uw-so-loss --uw-so-temperature 2.0 ::

    train_eval stft_crn_film_pretrained_resnet_avhubert_video_gated_journal stft_crn film \
      "${PRETRAINED_VISUAL_ARGS[@]}" --use-avhubert-loss --avhubert-loss-mode video_gated --avhubert-distance cosine --avhubert-checkpoint-path "$AVHUBERT_CKPT" --avhubert-loss-weight 0.01 "${LIP_TRAIN_ARGS[@]}" :: \
      "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"
  else
    echo "Skip AVHuBERT loss ablations; missing $AVHUBERT_CKPT"
  fi
fi

if [[ "$RUN_QFORMER" == "1" ]]; then
  echo
  echo "========== Phase 5: Q-Former visual-token bottleneck ablations =========="
  require_file "$PRETRAINED_RESNET" "pretrained ResNet visual frontend"

  train_eval stft_crn_film_pretrained_resnet_qformer_fixed4_journal stft_crn film \
    "${PRETRAINED_VISUAL_ARGS[@]}" --use-qformer --qformer-type fixed --qformer-fixed-token-count 4 "${LIP_TRAIN_ARGS[@]}" :: \
    "${PRETRAINED_VISUAL_ARGS[@]}" --use-qformer --qformer-type fixed --qformer-fixed-token-count 4 "${LIP_EVAL_ARGS[@]}"

  train_eval stft_crn_film_pretrained_resnet_qformer_dynamic_journal stft_crn film \
    "${PRETRAINED_VISUAL_ARGS[@]}" --use-qformer --qformer-type dynamic --qformer-max-tokens 12 --qformer-budgets 1,2,4,8,12 --qformer-controller-type trainable --use-token-cost-loss --token-cost-weight 0.01 "${LIP_TRAIN_ARGS[@]}" :: \
    "${PRETRAINED_VISUAL_ARGS[@]}" --use-qformer --qformer-type dynamic --qformer-max-tokens 12 --qformer-budgets 1,2,4,8,12 --qformer-controller-type trainable "${LIP_EVAL_ARGS[@]}"

  train_eval stft_mamba_film_pretrained_resnet_qformer_dynamic_journal stft_mamba film \
    "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" --use-qformer --qformer-type dynamic --qformer-max-tokens 12 --qformer-budgets 1,2,4,8,12 --qformer-controller-type trainable --use-token-cost-loss --token-cost-weight 0.01 "${LIP_TRAIN_ARGS[@]}" :: \
    "${MAMBA_ARGS[@]}" "${PRETRAINED_VISUAL_ARGS[@]}" --use-qformer --qformer-type dynamic --qformer-max-tokens 12 --qformer-budgets 1,2,4,8,12 --qformer-controller-type trainable "${LIP_EVAL_ARGS[@]}"
fi

if [[ "$RUN_CRITIC" == "1" ]]; then
  echo
  echo "========== Phase 6: Critic reward/ranking ablations =========="
  if [[ -f "$CRITIC_CKPT" ]]; then
    train_eval stft_crn_film_pretrained_resnet_critic_reward_journal stft_crn film \
      "${PRETRAINED_VISUAL_ARGS[@]}" --use-critic-reward-loss --critic-checkpoint-path "$CRITIC_CKPT" --critic-reward-weight 0.05 "${LIP_TRAIN_ARGS[@]}" :: \
      "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"

    train_eval stft_crn_film_pretrained_resnet_critic_reward_ranking_journal stft_crn film \
      "${PRETRAINED_VISUAL_ARGS[@]}" --use-critic-reward-loss --critic-checkpoint-path "$CRITIC_CKPT" --critic-reward-weight 0.05 --use-ranking-loss --ranking-weight 0.02 --ranking-margin 0.1 "${LIP_TRAIN_ARGS[@]}" :: \
      "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"
  else
    echo "Skip critic ablations; missing $CRITIC_CKPT"
  fi
fi

if [[ "$RUN_REPLICATES" == "1" ]]; then
  echo
  echo "========== Phase 7: Extra seeds for statistical reporting =========="
  require_file "$PRETRAINED_RESNET" "pretrained ResNet visual frontend"

  for seed in 43 44; do
    train_eval_seed stft_crn_audio_only_journal "$seed" stft_crn audio_only ::
    train_eval_seed stft_mamba_audio_only_journal "$seed" stft_mamba audio_only "${MAMBA_ARGS[@]}" :: "${MAMBA_ARGS[@]}"
    train_eval_seed stft_crn_film_pretrained_resnet_journal "$seed" stft_crn film \
      "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_TRAIN_ARGS[@]}" :: \
      "${PRETRAINED_VISUAL_ARGS[@]}" "${LIP_EVAL_ARGS[@]}"
    train_eval_seed stft_crn_gated_pretrained_resnet_vdrop_aux_moduwso_journal "$seed" stft_crn gated \
      "${PRETRAINED_VISUAL_ARGS[@]}" --visual-dropout 0.3 --use-adaptive-modality-gate --use-modality-aux-losses --use-modality-uw-so --modality-uw-so-temperature 2.0 --audio-aux-loss-weight 0.2 --visual-aux-loss-weight 0.1 "${LIP_TRAIN_ARGS[@]}" :: \
      "${PRETRAINED_VISUAL_ARGS[@]}" --use-adaptive-modality-gate "${LIP_EVAL_ARGS[@]}"
  done
fi

echo
echo "All selected journal experiments finished."
echo "Collect metrics from: $RUNS_DIR/*/eval_full_test/eval_metrics.json"
