#!/usr/bin/env bash
set -euo pipefail

RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${RECIPE_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

PYTHON="${PYTHON:-python3}"

#echo "=== Train: STFT CRN audio-only ==="
#"${PYTHON}" train.py --model-type stft_crn --fusion-type audio_only --run-name stft_crn_audio_only_modified_sisdr_mrstft
#
echo "=== Evaluate: STFT CRN audio-only ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/stft_crn_audio_only_modified_sisdr_mrstft/checkpoints/best.pt --model-type stft_crn --fusion-type audio_only --eval-dir egs/avse3/exp/stft_crn_audio_only_modified_sisdr_mrstft/eval_test_full

#echo "=== Train: STFT CRN audio-only with UW-SO ==="
#"${PYTHON}" train.py --model-type stft_crn --fusion-type audio_only --run-name stft_crn_audio_only_modified_sisdr_mrstft_with_uw_so --use-uw-so-loss  --uw-so-temperature 2.0
#
echo "=== Evaluate: STFT CRN audio-only with UW-SO ==="
"${PYTHON}" evaluate.py --checkpoint egs/avse3/exp/stft_crn_audio_only_modified_sisdr_mrstft_with_uw_so/checkpoints/best.pt --model-type stft_crn --fusion-type audio_only --eval-dir egs/avse3/exp/stft_crn_audio_only_modified_sisdr_mrstft_with_uw_so/eval_test_full

echo "=== All experiments finished ==="
