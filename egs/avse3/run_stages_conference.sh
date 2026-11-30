#!/usr/bin/env bash
set -euo pipefail

# Staged conference experiments. Stage 2 uses the adaptive-gated fusion
# selected from Stage 1; Stages 3-4 use the primary Mamba L4 configuration.

cd "$(dirname "$0")"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-GPU-8071de9e-a954-9331-5885-7a5094045111}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
TRAIN_PY="../../train.py"
EVAL_PY="../../src/evaluate.py"
DNSMOS_PY="../../tools/evaluate_dnsmos.py"
BENCHMARK_PY="../../tools/benchmark_avse_inference.py"
CRITIC_TRAIN_PY="../../tools/train_distilled_critic.py"
CRITIC_EVAL_PY="../../tools/evaluate_distilled_critic.py"

TRAIN_CSV="${TRAIN_CSV:-data/train.csv}"
DEV_CSV="${DEV_CSV:-data/dev.csv}"
TEST_CSV="${TEST_CSV:-data/test.csv}"

TRAIN_LIP_CACHE="${TRAIN_LIP_CACHE:-lip_cache/train}"
DEV_LIP_CACHE="${DEV_LIP_CACHE:-lip_cache/dev}"
TEST_LIP_CACHE="${TEST_LIP_CACHE:-lip_cache/test}"
PRETRAINED_RESNET="${PRETRAINED_RESNET:-../../pretrained/video/frcnn_128_512.backbone.pth.tar}"
WAVLM_CKPT="${WAVLM_CKPT:-../../pretrained/wavlm/WavLM-Large.pt}"
DNSMOS_MODEL="${DNSMOS_MODEL:-../../pretrained/dnsmos/sig_bak_ovr.onnx}"

GLOBAL_SEED="${GLOBAL_SEED:-42}"
STAGE_1_RUNS_DIR="${STAGE_1_RUNS_DIR:-${RUNS_DIR:-exp_conference_stages/stage1_fusion_seed${GLOBAL_SEED}}}"
STAGE_2_RUNS_DIR="${STAGE_2_RUNS_DIR:-exp_conference_stages/stage2_loss_seed${GLOBAL_SEED}}"
STAGE_2_MSE_RUNS_DIR="${STAGE_2_MSE_RUNS_DIR:-exp_conference_stages/stage2_mse_seed${GLOBAL_SEED}}"
STAGE_3_RUNS_DIR="${STAGE_3_RUNS_DIR:-exp_conference_stages/stage3_tokens_seed${GLOBAL_SEED}}"
STAGE_4_RUNS_DIR="${STAGE_4_RUNS_DIR:-exp_conference_stages/stage4_critic_seed${GLOBAL_SEED}}"
ACTIVE_RUNS_DIR="$STAGE_1_RUNS_DIR"
TRAIN_FRACTION="${TRAIN_FRACTION:-1.0}"
DEV_FRACTION="${DEV_FRACTION:-1.0}"
EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-16}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
PATIENCE="${PATIENCE:-12}"
MIN_DELTA="${MIN_DELTA:-1e-4}"
SUBSET_SEED="${SUBSET_SEED:-42}"

RUN_STAGE_1="${RUN_STAGE_1:-0}"
RUN_STAGE_2="${RUN_STAGE_2:-1}"
RUN_STAGE_2_MSE="${RUN_STAGE_2_MSE:-0}"
RUN_STAGE_3="${RUN_STAGE_3:-0}"
RUN_STAGE_4="${RUN_STAGE_4:-0}"
RUN_CRN="${RUN_CRN:-1}"
RUN_MAMBA="${RUN_MAMBA:-1}"
EVAL_ONLY="${EVAL_ONLY:-0}"
FORCE_EVAL="${FORCE_EVAL:-0}"
METRIC_WORKERS="${METRIC_WORKERS:-8}"
INFERENCE_CHUNK_BATCH_SIZE="${INFERENCE_CHUNK_BATCH_SIZE:-8}"
REUSE_ENHANCED="${REUSE_ENHANCED:-0}"
TOKEN_COST_WEIGHT="${TOKEN_COST_WEIGHT:-0.01}"
DNSMOS_WORKERS="${DNSMOS_WORKERS:-8}"
BENCHMARK_SAMPLES="${BENCHMARK_SAMPLES:-100}"
BENCHMARK_WARMUP="${BENCHMARK_WARMUP:-5}"
CRITIC_LABEL_ROOT="${CRITIC_LABEL_ROOT:-$STAGE_4_RUNS_DIR/critic_labels_q1_full}"
CRITIC_TRAIN_LABELS="${CRITIC_TRAIN_LABELS:-$CRITIC_LABEL_ROOT/train/critic_labels.jsonl}"
CRITIC_DEV_LABELS="${CRITIC_DEV_LABELS:-$CRITIC_LABEL_ROOT/dev/critic_labels.jsonl}"
MULTIMODAL_CRITIC_CKPT="${MULTIMODAL_CRITIC_CKPT:-$STAGE_4_RUNS_DIR/critic/multimodal_distilled_critic.pt}"
CRITIC_VALIDATION_DIR="${CRITIC_VALIDATION_DIR:-$STAGE_4_RUNS_DIR/critic/validation}"
CRITIC_BATCH_SIZE="${CRITIC_BATCH_SIZE:-8}"
CRITIC_EPOCHS="${CRITIC_EPOCHS:-20}"
CRITIC_LEARNING_RATE="${CRITIC_LEARNING_RATE:-1e-4}"
CRITIC_REWARD_WEIGHT="${CRITIC_REWARD_WEIGHT:-0.05}"
RANKING_WEIGHT="${RANKING_WEIGHT:-0.02}"
RANKING_MARGIN="${RANKING_MARGIN:-0.1}"
MIN_CRITIC_MACRO_PEARSON="${MIN_CRITIC_MACRO_PEARSON:-0.2}"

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
)

MAMBA_ARGS=(
  --mamba-layers 4
  --mamba-state-dim 16
  --mamba-conv-kernel 4
  --mamba-expand 2
  --mamba-dropout 0.0
)

WAVLM_ARGS=(
  --use-wavlm-loss
  --wavlm-model-size large
  --wavlm-checkpoint-path "$WAVLM_CKPT"
  --wavlm-loss-weight 0.05
)

UW_SO_ARGS=(
  --use-uw-so-loss
  --uw-so-temperature 2.0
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
  --token-cost-weight "$TOKEN_COST_WEIGHT"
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
  local fusion_type="$3"
  shift 3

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

  local checkpoint="$ACTIVE_RUNS_DIR/$run_name/checkpoints/best.pt"
  local eval_dir="$ACTIVE_RUNS_DIR/$run_name/eval_full_test"
  local metrics="$eval_dir/eval_metrics.json"

  if [[ ! -f "$checkpoint" ]]; then
    if [[ "$EVAL_ONLY" == "1" ]]; then
      echo ">>> Skip $run_name: checkpoint missing in evaluation-only mode"
      return 0
    fi
    run_cmd "$PYTHON_BIN" "$TRAIN_PY" \
      "${COMMON_TRAIN_ARGS[@]}" \
      --runs-dir "$ACTIVE_RUNS_DIR" \
      --model-type "$model_type" \
      --fusion-type "$fusion_type" \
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
    --fusion-type "$fusion_type" \
    --checkpoint "$checkpoint" \
    --eval-dir "$eval_dir" \
    "${EVAL_PIPELINE_ARGS[@]}" \
    "${eval_extra[@]}"
}

run_dnsmos_for_eval() {
  local eval_dir="$1"
  local metrics="$eval_dir/dnsmos/dnsmos_metrics.json"
  if [[ -f "$metrics" ]]; then
    echo ">>> Skip DNSMOS: $metrics already exists"
    return 0
  fi
  require_file "$eval_dir/enhanced_manifest.csv" "enhanced-audio manifest"
  require_file "$DNSMOS_MODEL" "DNSMOS P.835 model"
  run_cmd "$PYTHON_BIN" "$DNSMOS_PY" \
    --manifest "$eval_dir/enhanced_manifest.csv" \
    --model "$DNSMOS_MODEL" \
    --output-dir "$eval_dir/dnsmos" \
    --workers "$DNSMOS_WORKERS"
}

run_benchmark() {
  local checkpoint="$1"
  local eval_dir="$2"
  local model_type="$3"
  shift 3
  local metrics="$eval_dir/benchmark/benchmark_metrics.json"
  if [[ -f "$metrics" ]]; then
    echo ">>> Skip benchmark: $metrics already exists"
    return 0
  fi
  require_file "$checkpoint" "benchmark checkpoint"
  run_cmd "$PYTHON_BIN" "$BENCHMARK_PY" \
    --csv "$TEST_CSV" \
    --checkpoint "$checkpoint" \
    --output-dir "$eval_dir/benchmark" \
    --model-type "$model_type" \
    --fusion-type adaptive_gated \
    --visual-encoder-type pretrained_resnet \
    --pretrained-visual-path "$PRETRAINED_RESNET" \
    --lip-cache-dir "$TEST_LIP_CACHE" \
    --samples "$BENCHMARK_SAMPLES" \
    --warmup "$BENCHMARK_WARMUP" \
    --inference-chunk-batch-size 1 \
    "$@"
}

prepare_multimodal_critic() {
  local validation_metrics="$CRITIC_VALIDATION_DIR/critic_validation_metrics.json"
  if [[ ! -f "$CRITIC_TRAIN_LABELS" || ! -f "$CRITIC_DEV_LABELS" ]]; then
    echo "Missing aligned Stage 4 critic labels." >&2
    echo "Generate them first with: ./generate_stage4_critic_labels.sh" >&2
    echo "Training labels: $CRITIC_TRAIN_LABELS" >&2
    echo "Development labels: $CRITIC_DEV_LABELS" >&2
    return 1
  fi

  if [[ ! -f "$MULTIMODAL_CRITIC_CKPT" ]]; then
    if [[ "$EVAL_ONLY" == "1" ]]; then
      echo "Missing multimodal critic checkpoint in evaluation-only mode: $MULTIMODAL_CRITIC_CKPT" >&2
      return 1
    fi
    run_cmd "$PYTHON_BIN" "$CRITIC_TRAIN_PY" \
      --labels-jsonl "$CRITIC_TRAIN_LABELS" \
      --dev-labels-jsonl "$CRITIC_DEV_LABELS" \
      --output-checkpoint "$MULTIMODAL_CRITIC_CKPT" \
      --critic-type multimodal \
      --lip-cache-dir "$TRAIN_LIP_CACHE" \
      --dev-lip-cache-dir "$DEV_LIP_CACHE" \
      --pretrained-visual-path "$PRETRAINED_RESNET" \
      --num-video-frames 75 \
      --batch-size "$CRITIC_BATCH_SIZE" \
      --epochs "$CRITIC_EPOCHS" \
      --learning-rate "$CRITIC_LEARNING_RATE" \
      --global-seed "$GLOBAL_SEED" \
      --epoch-log "$STAGE_4_RUNS_DIR/critic/epoch_log.csv"
  else
    echo ">>> Skip critic distillation: $MULTIMODAL_CRITIC_CKPT already exists"
  fi

  require_file "$MULTIMODAL_CRITIC_CKPT" "multimodal critic checkpoint"
  if [[ ! -f "$validation_metrics" ]] || ! "$PYTHON_BIN" -c \
    'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("passed") else 1)' \
    "$validation_metrics"; then
    if [[ -f "$validation_metrics" ]]; then
      echo ">>> Existing critic validation failed; recalculating after label/checkpoint updates"
    fi
    run_cmd "$PYTHON_BIN" "$CRITIC_EVAL_PY" \
      --labels-jsonl "$CRITIC_DEV_LABELS" \
      --checkpoint "$MULTIMODAL_CRITIC_CKPT" \
      --output-dir "$CRITIC_VALIDATION_DIR" \
      --critic-type multimodal \
      --lip-cache-dir "$DEV_LIP_CACHE" \
      --batch-size "$CRITIC_BATCH_SIZE" \
      --minimum-samples 1000 \
      --minimum-macro-pearson "$MIN_CRITIC_MACRO_PEARSON"
  else
    echo ">>> Passing critic validation report found: $validation_metrics"
  fi
  require_file "$validation_metrics" "critic validation metrics"
  if ! "$PYTHON_BIN" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["passed"] else 1)' "$validation_metrics"; then
    echo "Critic validation did not pass: $validation_metrics" >&2
    return 1
  fi
}

run_stage2_mse() {
  run_cmd env \
    CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" \
    PYTHON_BIN="$PYTHON_BIN" \
    TRAIN_CSV="$TRAIN_CSV" \
    DEV_CSV="$DEV_CSV" \
    TEST_CSV="$TEST_CSV" \
    TRAIN_LIP_CACHE="$TRAIN_LIP_CACHE" \
    DEV_LIP_CACHE="$DEV_LIP_CACHE" \
    TEST_LIP_CACHE="$TEST_LIP_CACHE" \
    PRETRAINED_RESNET="$PRETRAINED_RESNET" \
    GLOBAL_SEED="$GLOBAL_SEED" \
    RUNS_DIR="$STAGE_2_MSE_RUNS_DIR" \
    TRAIN_FRACTION="$TRAIN_FRACTION" \
    DEV_FRACTION="$DEV_FRACTION" \
    EPOCHS="$EPOCHS" \
    BATCH_SIZE="$BATCH_SIZE" \
    LEARNING_RATE="$LEARNING_RATE" \
    PATIENCE="$PATIENCE" \
    SUBSET_SEED="$SUBSET_SEED" \
    RUN_CRN="$RUN_CRN" \
    RUN_MAMBA="$RUN_MAMBA" \
    EVAL_ONLY="$EVAL_ONLY" \
    FORCE_EVAL="$FORCE_EVAL" \
    METRIC_WORKERS="$METRIC_WORKERS" \
    INFERENCE_CHUNK_BATCH_SIZE="$INFERENCE_CHUNK_BATCH_SIZE" \
    REUSE_ENHANCED="$REUSE_ENHANCED" \
    bash ./run_stage2_mse_conference.sh
}

echo "Conference staged experiments"
echo "Implemented stages: Stage 1 corrected fusion; Stage 2 loss factorial; Stage 3 visual tokens; Stage 4 multimodal critic"
echo "Run Stage 1: $RUN_STAGE_1"
echo "Run Stage 2: $RUN_STAGE_2"
echo "Run Stage 2 MSE: $RUN_STAGE_2_MSE"
echo "Run Stage 3: $RUN_STAGE_3"
echo "Run Stage 4: $RUN_STAGE_4"
echo "Stage 1 runs directory: $STAGE_1_RUNS_DIR"
echo "Stage 2 runs directory: $STAGE_2_RUNS_DIR"
echo "Stage 2 MSE runs directory: $STAGE_2_MSE_RUNS_DIR"
echo "Stage 3 runs directory: $STAGE_3_RUNS_DIR"
echo "Stage 4 runs directory: $STAGE_4_RUNS_DIR"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"
echo "Global seed: $GLOBAL_SEED"
echo "Evaluation only: $EVAL_ONLY"
echo "Metric workers: $METRIC_WORKERS"
echo "Inference chunk batch size: $INFERENCE_CHUNK_BATCH_SIZE"

require_file "$PRETRAINED_RESNET" "pretrained ResNet visual frontend"

if [[ "$RUN_STAGE_1" == "1" ]]; then
  ACTIVE_RUNS_DIR="$STAGE_1_RUNS_DIR"
  mkdir -p "$ACTIVE_RUNS_DIR"
  echo
  echo "========== Stage 1: Corrected fusion and backbone =========="

  if [[ "$RUN_CRN" == "1" ]]; then
    train_eval stft_crn_true_concat_conference_s1 stft_crn true_concat \
      "${VISUAL_TRAIN_ARGS[@]}" :: "${VISUAL_EVAL_ARGS[@]}"
    train_eval stft_crn_static_gated_conference_s1 stft_crn static_gated \
      "${VISUAL_TRAIN_ARGS[@]}" :: "${VISUAL_EVAL_ARGS[@]}"
    train_eval stft_crn_adaptive_gated_conference_s1 stft_crn adaptive_gated \
      "${VISUAL_TRAIN_ARGS[@]}" :: "${VISUAL_EVAL_ARGS[@]}"
  fi

  if [[ "$RUN_MAMBA" == "1" ]]; then
    train_eval stft_mamba_true_concat_conference_s1 stft_mamba true_concat \
      "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" :: \
      "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"
    train_eval stft_mamba_static_gated_conference_s1 stft_mamba static_gated \
      "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" :: \
      "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"
    train_eval stft_mamba_adaptive_gated_conference_s1 stft_mamba adaptive_gated \
      "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" :: \
      "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"
  fi
fi

if [[ "$RUN_STAGE_2" == "1" ]]; then
  ACTIVE_RUNS_DIR="$STAGE_2_RUNS_DIR"
  require_file "$WAVLM_CKPT" "WavLM-Large checkpoint"
  mkdir -p "$ACTIVE_RUNS_DIR"

  echo
  echo "========== Stage 2: Factorial WavLM and UW-SO ablation =========="
  echo "Selected fusion: adaptive_gated"
  echo "L1: SI-SDR + MR-STFT"
  echo "L2: SI-SDR + MR-STFT + WavLM"
  echo "L3: UW-SO(SI-SDR, MR-STFT)"
  echo "L4: UW-SO(SI-SDR, MR-STFT, WavLM)"

  if [[ "$RUN_CRN" == "1" ]]; then
    train_eval stft_crn_adaptive_gated_l1_base_conference_s2 stft_crn adaptive_gated \
      "${VISUAL_TRAIN_ARGS[@]}" :: "${VISUAL_EVAL_ARGS[@]}"
    train_eval stft_crn_adaptive_gated_l2_wavlm_conference_s2 stft_crn adaptive_gated \
      "${VISUAL_TRAIN_ARGS[@]}" "${WAVLM_ARGS[@]}" :: "${VISUAL_EVAL_ARGS[@]}"
    train_eval stft_crn_adaptive_gated_l3_uw_so_conference_s2 stft_crn adaptive_gated \
      "${VISUAL_TRAIN_ARGS[@]}" "${UW_SO_ARGS[@]}" :: "${VISUAL_EVAL_ARGS[@]}"
    train_eval stft_crn_adaptive_gated_l4_wavlm_uw_so_conference_s2 stft_crn adaptive_gated \
      "${VISUAL_TRAIN_ARGS[@]}" "${WAVLM_ARGS[@]}" "${UW_SO_ARGS[@]}" :: \
      "${VISUAL_EVAL_ARGS[@]}"
  fi

  if [[ "$RUN_MAMBA" == "1" ]]; then
    train_eval stft_mamba_adaptive_gated_l1_base_conference_s2 stft_mamba adaptive_gated \
      "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" :: \
      "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"
    train_eval stft_mamba_adaptive_gated_l2_wavlm_conference_s2 stft_mamba adaptive_gated \
      "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" "${WAVLM_ARGS[@]}" :: \
      "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"
    train_eval stft_mamba_adaptive_gated_l3_uw_so_conference_s2 stft_mamba adaptive_gated \
      "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" "${UW_SO_ARGS[@]}" :: \
      "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"
    train_eval stft_mamba_adaptive_gated_l4_wavlm_uw_so_conference_s2 stft_mamba adaptive_gated \
      "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" "${WAVLM_ARGS[@]}" "${UW_SO_ARGS[@]}" :: \
      "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"
  fi
fi

if [[ "$RUN_STAGE_2_MSE" == "1" ]]; then
  echo
  echo "========== Stage 2 MSE: Adaptive-gated waveform-MSE reference =========="
  run_stage2_mse
fi

if [[ "$RUN_STAGE_3" == "1" ]]; then
  ACTIVE_RUNS_DIR="$STAGE_3_RUNS_DIR"
  require_file "$WAVLM_CKPT" "WavLM-Large checkpoint"
  require_file "$DNSMOS_MODEL" "DNSMOS P.835 model"
  mkdir -p "$ACTIVE_RUNS_DIR"

  echo
  echo "========== Stage 3: Mamba visual-token efficiency =========="
  echo "Q1: existing Stage 2 Mamba L4 full-sequence reference"
  echo "Q2: fixed four-token Q-Former"
  echo "Q3: dynamic budgets {1,2,4,8,12}, token cost $TOKEN_COST_WEIGHT"

  q2_name="stft_mamba_adaptive_gated_l4_fixed4_conference_s3"
  q3_name="stft_mamba_adaptive_gated_l4_dynamic_conference_s3"

  train_eval "$q2_name" stft_mamba adaptive_gated \
    "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" "${WAVLM_ARGS[@]}" "${UW_SO_ARGS[@]}" \
    "${QFORMER_FIXED_ARGS[@]}" :: \
    "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}" "${QFORMER_FIXED_ARGS[@]}"
  train_eval "$q3_name" stft_mamba adaptive_gated \
    "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" "${WAVLM_ARGS[@]}" "${UW_SO_ARGS[@]}" \
    "${QFORMER_DYNAMIC_TRAIN_ARGS[@]}" :: \
    "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}" "${QFORMER_DYNAMIC_ARGS[@]}"

  q1_run="$STAGE_2_RUNS_DIR/stft_mamba_adaptive_gated_l4_wavlm_uw_so_conference_s2"
  q2_run="$STAGE_3_RUNS_DIR/$q2_name"
  q3_run="$STAGE_3_RUNS_DIR/$q3_name"

  run_dnsmos_for_eval "$q2_run/eval_full_test"
  run_dnsmos_for_eval "$q3_run/eval_full_test"

  run_benchmark "$q1_run/checkpoints/best.pt" "$q1_run/eval_full_test" stft_mamba \
    "${MAMBA_ARGS[@]}"
  run_benchmark "$q2_run/checkpoints/best.pt" "$q2_run/eval_full_test" stft_mamba \
    "${MAMBA_ARGS[@]}" "${QFORMER_FIXED_ARGS[@]}"
  run_benchmark "$q3_run/checkpoints/best.pt" "$q3_run/eval_full_test" stft_mamba \
    "${MAMBA_ARGS[@]}" "${QFORMER_DYNAMIC_ARGS[@]}"
fi

if [[ "$RUN_STAGE_4" == "1" ]]; then
  ACTIVE_RUNS_DIR="$STAGE_4_RUNS_DIR"
  require_file "$WAVLM_CKPT" "WavLM-Large checkpoint"
  require_file "$DNSMOS_MODEL" "DNSMOS P.835 model"
  mkdir -p "$ACTIVE_RUNS_DIR"

  echo
  echo "========== Stage 4: Corrected multimodal critic =========="
  echo "C1: existing Stage 2 Mamba L4 reference (no critic)"
  echo "C2: C1 objective + frozen multimodal critic reward"
  echo "C3: C2 objective + pairwise ranking against the noisy mixture"
  prepare_multimodal_critic

  c2_name="stft_mamba_adaptive_gated_l4_critic_reward_conference_s4"
  c3_name="stft_mamba_adaptive_gated_l4_critic_ranking_conference_s4"
  critic_common=(
    --use-critic-reward-loss
    --critic-type multimodal
    --critic-checkpoint-path "$MULTIMODAL_CRITIC_CKPT"
    --critic-reward-weight "$CRITIC_REWARD_WEIGHT"
  )

  train_eval "$c2_name" stft_mamba adaptive_gated \
    "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" "${WAVLM_ARGS[@]}" "${UW_SO_ARGS[@]}" \
    "${critic_common[@]}" :: \
    "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"
  train_eval "$c3_name" stft_mamba adaptive_gated \
    "${MAMBA_ARGS[@]}" "${VISUAL_TRAIN_ARGS[@]}" "${WAVLM_ARGS[@]}" "${UW_SO_ARGS[@]}" \
    "${critic_common[@]}" --use-ranking-loss --ranking-weight "$RANKING_WEIGHT" \
    --ranking-margin "$RANKING_MARGIN" :: \
    "${MAMBA_ARGS[@]}" "${VISUAL_EVAL_ARGS[@]}"

  c2_run="$STAGE_4_RUNS_DIR/$c2_name"
  c3_run="$STAGE_4_RUNS_DIR/$c3_name"
  run_dnsmos_for_eval "$c2_run/eval_full_test"
  run_dnsmos_for_eval "$c3_run/eval_full_test"
fi

echo
echo "Conference stage launcher finished."
echo "Update AVSE3_PROGRESS_CONFERENCE_STAGES.md after each completed stage."
