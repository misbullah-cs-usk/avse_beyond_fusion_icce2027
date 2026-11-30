#!/usr/bin/env bash
set -euo pipefail

RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${RECIPE_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

PYTHON="${PYTHON:-python3}"

# Run comparison experiments on a fixed 20% train subset.
# Dev uses a fixed 50% subset, and test uses the full split. Lip-cache paths come from config.py.
#
# Reproducibility:
# - Every training command uses --train-fraction 0.2.
# - Every training command uses --dev-fraction 0.5.
# - Every training command uses --subset-seed 42.
# - Adaptive LR is enabled by config.py using ReduceLROnPlateau:
#   factor=0.5, patience=3, cooldown=1, min_lr=1e-6.
# - Run names are fixed and evaluation writes to fixed eval_test_full folders.
#
# Visual frontends:
# - Separable visual runs explicitly use --visual-encoder-type separable.
# - Pretrained visual runs use pretrained/video/frcnn_128_512.backbone.pth.tar.
# - avse_baseline uses its own official-style visual frontend architecture, so
#   --visual-encoder-type does not apply to that model.

echo "=== Readiness check ==="
"${PYTHON}" tools/readiness_check.py

echo "=== Train: STFT CRN audio-only ==="
"${PYTHON}" train.py --model-type stft_crn --fusion-type audio_only --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name stft_crn_audio_only_20pct

echo "=== Train: STFT CRN FiLM visual, separable frontend ==="
"${PYTHON}" train.py --model-type stft_crn --fusion-type film --visual-encoder-type separable --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name stft_crn_film_separable_20pct

echo "=== Train: STFT CRN FiLM visual, pretrained ResNet frontend ==="
"${PYTHON}" train.py --model-type stft_crn --fusion-type film --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --freeze-pretrained-visual --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name stft_crn_film_pretrained_resnet_20pct

echo "=== Train: STFT CRN cross-attention visual, separable frontend ==="
"${PYTHON}" train.py --model-type stft_crn --fusion-type cross_attention --visual-encoder-type separable --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name stft_crn_cross_attention_separable_20pct

echo "=== Train: STFT CRN cross-attention visual, pretrained ResNet frontend ==="
"${PYTHON}" train.py --model-type stft_crn --fusion-type cross_attention --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --freeze-pretrained-visual --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name stft_crn_cross_attention_pretrained_resnet_20pct

echo "=== Train: official AVSE3 baseline audio-only ==="
"${PYTHON}" train.py --model-type avse_baseline --fusion-type audio_only --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name avse_baseline_audio_only_20pct

echo "=== Train: official AVSE3 baseline visual concat ==="
"${PYTHON}" train.py --model-type avse_baseline --fusion-type concat --pretrained-visual-path pretrained/video/visual_frontend_avse3.pt --freeze-pretrained-visual --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name avse_baseline_concat_20pct

echo "=== Train: FullSubNet audio-only ==="
"${PYTHON}" train.py --model-type fullsubnet --fusion-type audio_only --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name fullsubnet_audio_only_20pct

echo "=== Train: FullSubNet FiLM visual, separable frontend ==="
"${PYTHON}" train.py --model-type fullsubnet --fusion-type film --visual-encoder-type separable --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name fullsubnet_film_separable_20pct

echo "=== Train: FullSubNet FiLM visual, pretrained ResNet frontend ==="
"${PYTHON}" train.py --model-type fullsubnet --fusion-type film --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --freeze-pretrained-visual --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name fullsubnet_film_pretrained_resnet_20pct

echo "=== Train: FullSubNet cross-attention visual, separable frontend ==="
"${PYTHON}" train.py --model-type fullsubnet --fusion-type cross_attention --visual-encoder-type separable --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name fullsubnet_cross_attention_separable_20pct

echo "=== Train: FullSubNet cross-attention visual, pretrained ResNet frontend ==="
"${PYTHON}" train.py --model-type fullsubnet --fusion-type cross_attention --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --freeze-pretrained-visual --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name fullsubnet_cross_attention_pretrained_resnet_20pct

echo "=== Train: waveform DPRNN audio-only ==="
"${PYTHON}" train.py --model-type waveform_dprnn --fusion-type audio_only --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name waveform_dprnn_audio_only_20pct

echo "=== Train: waveform DPRNN FiLM visual, separable frontend ==="
"${PYTHON}" train.py --model-type waveform_dprnn --fusion-type film --visual-encoder-type separable --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name waveform_dprnn_film_separable_20pct

echo "=== Train: waveform DPRNN FiLM visual, pretrained ResNet frontend ==="
"${PYTHON}" train.py --model-type waveform_dprnn --fusion-type film --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --freeze-pretrained-visual --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name waveform_dprnn_film_pretrained_resnet_20pct

echo "=== Train: lightweight waveform TCN audio-only ==="
"${PYTHON}" train.py --model-type waveform_tcn --fusion-type audio_only --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name waveform_tcn_audio_only_20pct

echo "=== Train: lightweight waveform TCN FiLM visual, separable frontend ==="
"${PYTHON}" train.py --model-type waveform_tcn --fusion-type film --visual-encoder-type separable --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name waveform_tcn_film_separable_20pct

echo "=== Train: lightweight waveform TCN FiLM visual, pretrained ResNet frontend ==="
"${PYTHON}" train.py --model-type waveform_tcn --fusion-type film --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --freeze-pretrained-visual --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name waveform_tcn_film_pretrained_resnet_20pct

echo "=== Train: legacy STFT U-Net audio-only ==="
"${PYTHON}" train.py --model-type stft_unet --fusion-type audio_only --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name stft_unet_audio_only_20pct

echo "=== Train: legacy STFT U-Net FiLM visual, separable frontend ==="
"${PYTHON}" train.py --model-type stft_unet --fusion-type film --visual-encoder-type separable --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name stft_unet_film_separable_20pct

echo "=== Train: legacy STFT U-Net FiLM visual, pretrained ResNet frontend ==="
"${PYTHON}" train.py --model-type stft_unet --fusion-type film --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --freeze-pretrained-visual --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name stft_unet_film_pretrained_resnet_20pct

echo "=== Train: legacy STFT U-Net cross-attention visual, separable frontend ==="
"${PYTHON}" train.py --model-type stft_unet --fusion-type cross_attention --visual-encoder-type separable --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name stft_unet_cross_attention_separable_20pct

echo "=== Train: legacy STFT U-Net cross-attention visual, pretrained ResNet frontend ==="
"${PYTHON}" train.py --model-type stft_unet --fusion-type cross_attention --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --freeze-pretrained-visual --train-fraction 0.2 --dev-fraction 0.5 --subset-seed 42 --dev-csv metadata/avse3/dev_list_mono_avse3.csv --patience 10 --min-delta 1e-4 --run-name stft_unet_cross_attention_pretrained_resnet_20pct

echo "=== Evaluate: STFT CRN audio-only ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/stft_crn_audio_only_20pct/checkpoints/best.pt --model-type stft_crn --fusion-type audio_only --eval-dir egs/avse3/exp/stft_crn_audio_only_20pct/eval_test_full

echo "=== Evaluate: STFT CRN FiLM visual, separable frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/stft_crn_film_separable_20pct/checkpoints/best.pt --model-type stft_crn --fusion-type film --visual-encoder-type separable --eval-dir egs/avse3/exp/stft_crn_film_separable_20pct/eval_test_full

echo "=== Evaluate: STFT CRN FiLM visual, pretrained ResNet frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/stft_crn_film_pretrained_resnet_20pct/checkpoints/best.pt --model-type stft_crn --fusion-type film --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --eval-dir egs/avse3/exp/stft_crn_film_pretrained_resnet_20pct/eval_test_full

echo "=== Evaluate: STFT CRN cross-attention visual, separable frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/stft_crn_cross_attention_separable_20pct/checkpoints/best.pt --model-type stft_crn --fusion-type cross_attention --visual-encoder-type separable --eval-dir egs/avse3/exp/stft_crn_cross_attention_separable_20pct/eval_test_full

echo "=== Evaluate: STFT CRN cross-attention visual, pretrained ResNet frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/stft_crn_cross_attention_pretrained_resnet_20pct/checkpoints/best.pt --model-type stft_crn --fusion-type cross_attention --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --eval-dir egs/avse3/exp/stft_crn_cross_attention_pretrained_resnet_20pct/eval_test_full

echo "=== Evaluate: official AVSE3 baseline audio-only ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/avse_baseline_audio_only_20pct/checkpoints/best.pt --model-type avse_baseline --fusion-type audio_only --eval-dir egs/avse3/exp/avse_baseline_audio_only_20pct/eval_test_full

echo "=== Evaluate: official AVSE3 baseline visual concat ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/avse_baseline_concat_20pct/checkpoints/best.pt --model-type avse_baseline --fusion-type concat --pretrained-visual-path pretrained/video/visual_frontend_avse3.pt --eval-dir egs/avse3/exp/avse_baseline_concat_20pct/eval_test_full

echo "=== Evaluate: FullSubNet audio-only ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/fullsubnet_audio_only_20pct/checkpoints/best.pt --model-type fullsubnet --fusion-type audio_only --eval-dir egs/avse3/exp/fullsubnet_audio_only_20pct/eval_test_full

echo "=== Evaluate: FullSubNet FiLM visual, separable frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/fullsubnet_film_separable_20pct/checkpoints/best.pt --model-type fullsubnet --fusion-type film --visual-encoder-type separable --eval-dir egs/avse3/exp/fullsubnet_film_separable_20pct/eval_test_full

echo "=== Evaluate: FullSubNet FiLM visual, pretrained ResNet frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/fullsubnet_film_pretrained_resnet_20pct/checkpoints/best.pt --model-type fullsubnet --fusion-type film --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --eval-dir egs/avse3/exp/fullsubnet_film_pretrained_resnet_20pct/eval_test_full

echo "=== Evaluate: FullSubNet cross-attention visual, separable frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/fullsubnet_cross_attention_separable_20pct/checkpoints/best.pt --model-type fullsubnet --fusion-type cross_attention --visual-encoder-type separable --eval-dir egs/avse3/exp/fullsubnet_cross_attention_separable_20pct/eval_test_full

echo "=== Evaluate: FullSubNet cross-attention visual, pretrained ResNet frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/fullsubnet_cross_attention_pretrained_resnet_20pct/checkpoints/best.pt --model-type fullsubnet --fusion-type cross_attention --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --eval-dir egs/avse3/exp/fullsubnet_cross_attention_pretrained_resnet_20pct/eval_test_full

echo "=== Evaluate: waveform DPRNN audio-only ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/waveform_dprnn_audio_only_20pct/checkpoints/best.pt --model-type waveform_dprnn --fusion-type audio_only --eval-dir egs/avse3/exp/waveform_dprnn_audio_only_20pct/eval_test_full

echo "=== Evaluate: waveform DPRNN FiLM visual, separable frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/waveform_dprnn_film_separable_20pct/checkpoints/best.pt --model-type waveform_dprnn --fusion-type film --visual-encoder-type separable --eval-dir egs/avse3/exp/waveform_dprnn_film_separable_20pct/eval_test_full

echo "=== Evaluate: waveform DPRNN FiLM visual, pretrained ResNet frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/waveform_dprnn_film_pretrained_resnet_20pct/checkpoints/best.pt --model-type waveform_dprnn --fusion-type film --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --eval-dir egs/avse3/exp/waveform_dprnn_film_pretrained_resnet_20pct/eval_test_full

echo "=== Evaluate: lightweight waveform TCN audio-only ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/waveform_tcn_audio_only_20pct/checkpoints/best.pt --model-type waveform_tcn --fusion-type audio_only --eval-dir egs/avse3/exp/waveform_tcn_audio_only_20pct/eval_test_full

echo "=== Evaluate: lightweight waveform TCN FiLM visual, separable frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/waveform_tcn_film_separable_20pct/checkpoints/best.pt --model-type waveform_tcn --fusion-type film --visual-encoder-type separable --eval-dir egs/avse3/exp/waveform_tcn_film_separable_20pct/eval_test_full

echo "=== Evaluate: lightweight waveform TCN FiLM visual, pretrained ResNet frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/waveform_tcn_film_pretrained_resnet_20pct/checkpoints/best.pt --model-type waveform_tcn --fusion-type film --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --eval-dir egs/avse3/exp/waveform_tcn_film_pretrained_resnet_20pct/eval_test_full

echo "=== Evaluate: legacy STFT U-Net audio-only ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/stft_unet_audio_only_20pct/checkpoints/best.pt --model-type stft_unet --fusion-type audio_only --eval-dir egs/avse3/exp/stft_unet_audio_only_20pct/eval_test_full

echo "=== Evaluate: legacy STFT U-Net FiLM visual, separable frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/stft_unet_film_separable_20pct/checkpoints/best.pt --model-type stft_unet --fusion-type film --visual-encoder-type separable --eval-dir egs/avse3/exp/stft_unet_film_separable_20pct/eval_test_full

echo "=== Evaluate: legacy STFT U-Net FiLM visual, pretrained ResNet frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/stft_unet_film_pretrained_resnet_20pct/checkpoints/best.pt --model-type stft_unet --fusion-type film --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --eval-dir egs/avse3/exp/stft_unet_film_pretrained_resnet_20pct/eval_test_full

echo "=== Evaluate: legacy STFT U-Net cross-attention visual, separable frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/stft_unet_cross_attention_separable_20pct/checkpoints/best.pt --model-type stft_unet --fusion-type cross_attention --visual-encoder-type separable --eval-dir egs/avse3/exp/stft_unet_cross_attention_separable_20pct/eval_test_full

echo "=== Evaluate: legacy STFT U-Net cross-attention visual, pretrained ResNet frontend ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/stft_unet_cross_attention_pretrained_resnet_20pct/checkpoints/best.pt --model-type stft_unet --fusion-type cross_attention --visual-encoder-type pretrained_resnet --pretrained-visual-path pretrained/video/frcnn_128_512.backbone.pth.tar --eval-dir egs/avse3/exp/stft_unet_cross_attention_pretrained_resnet_20pct/eval_test_full

echo "=== All experiments finished ==="
