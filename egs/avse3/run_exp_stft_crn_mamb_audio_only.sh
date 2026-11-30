#!/usr/bin/env bash
set -euo pipefail

RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${RECIPE_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

PYTHON="${PYTHON:-python3}"

#echo "=== Train: STFT CRN Mamba audio-only ==="
#"${PYTHON}" train.py \
#  --model-type stft_mamba \
#  --fusion-type film \
#  --visual-encoder-type pretrained_resnet \
#  --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar \
#  --freeze-pretrained-visual \
#  --mamba-layers 4 \
#  --mamba-state-dim 16 \
#  --mamba-conv-kernel 4 \
#  --mamba-expand 2 \
#  --dev-csv metadata/avse3/dev_list_mono_avse3.csv \
#  --patience 12 \
#  --min-delta 1e-4 \
#  --run-name stft_crn_mamba_film
#
echo "=== Evaluate: STFT CRN Mamba audio-only ==="
"${PYTHON}" evaluate.py \
  --checkpoint egs/avse3/exp/stft_crn_mamba_audio_only/checkpoints/best.pt \
  --model-type stft_mamba \
  --fusion-type film \
  --eval-dir egs/avse3/exp/stft_crn_mamba_film/eval_test_full

echo "=== All experiments finished ==="
