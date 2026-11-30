#!/usr/bin/env bash
set -euo pipefail

# Run only the TMSV audio-only CRN and Mamba reference baselines.
#
# This is a thin wrapper around run_baselines_conference.sh so the audio-only
# references are stored beside the noisy mixture baseline in:
#   exp_conference_stages/stage0_baselines_seed<GLOBAL_SEED>

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_NOISY=0
export RUN_CRN="${RUN_CRN:-1}"
export RUN_MAMBA="${RUN_MAMBA:-1}"

exec "$SCRIPT_DIR/run_baselines_conference.sh" "$@"
