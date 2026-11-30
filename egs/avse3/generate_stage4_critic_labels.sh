#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

GLOBAL_SEED="${GLOBAL_SEED:-42}"
STAGE_2_RUNS_DIR="${STAGE_2_RUNS_DIR:-exp_conference_stages/stage2_loss_seed${GLOBAL_SEED}}"
STAGE_4_RUNS_DIR="${STAGE_4_RUNS_DIR:-exp_conference_stages/stage4_critic_seed${GLOBAL_SEED}}"
Q1_RUN="${Q1_RUN:-$STAGE_2_RUNS_DIR/stft_mamba_adaptive_gated_l4_wavlm_uw_so_conference_s2}"

RUN_NAME=stft_mamba_adaptive_gated_l4_wavlm_uw_so_conference_s2 \
MODEL_TYPE=stft_mamba \
FUSION_TYPE=adaptive_gated \
CHECKPOINT="$Q1_RUN/checkpoints/best.pt" \
OUT_ROOT="$STAGE_4_RUNS_DIR/critic_labels_q1_full" \
SPLITS="${SPLITS:-train dev}" \
CRITIC_NAME="${CRITIC_NAME:-qwen2_5_omni_3b}" \
MODEL_PATH="${MODEL_PATH:-../../llm-models/Qwen2.5-Omni-3B}" \
./generate_label.sh
