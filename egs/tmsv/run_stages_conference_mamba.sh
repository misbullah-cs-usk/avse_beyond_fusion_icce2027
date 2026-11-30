#!/usr/bin/env bash
set -euo pipefail

# Run only the Mamba branch of the TMSV conference-stage experiment.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export RUN_CRN=0
export RUN_MAMBA=1

exec "$SCRIPT_DIR/run_stages_conference.sh" "$@"
