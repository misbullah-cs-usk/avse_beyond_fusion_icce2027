#!/usr/bin/env bash
set -euo pipefail

# Run only the CRN branch of the AVSE3 Stage 2 MSE comparison.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_CRN=1
export RUN_MAMBA=0

exec "$SCRIPT_DIR/run_stage2_mse_conference.sh" "$@"
