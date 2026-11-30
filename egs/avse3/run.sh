#!/usr/bin/env bash
set -euo pipefail

RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${RECIPE_DIR}/path.sh"

"${RECIPE_DIR}/run_all.sh"
