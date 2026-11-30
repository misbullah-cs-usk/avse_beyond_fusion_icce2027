#!/usr/bin/env bash
set -euo pipefail

# Run only the TMSV CRN audio-only reference baseline.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_NOISY=0
export RUN_CRN=1
export RUN_MAMBA=0

exec "$SCRIPT_DIR/run_baselines_conference.sh" "$@"
