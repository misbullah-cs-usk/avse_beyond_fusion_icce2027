#!/usr/bin/env bash
set -euo pipefail

# Run only the TMSV Mamba audio-only reference baseline.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_NOISY=0
export RUN_CRN=0
export RUN_MAMBA=1

exec "$SCRIPT_DIR/run_baselines_conference.sh" "$@"
