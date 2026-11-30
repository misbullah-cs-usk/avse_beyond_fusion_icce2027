#!/usr/bin/env bash

RECIPE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export AVSE_TOOLKIT_ROOT="$(cd "${RECIPE_DIR}/../.." && pwd)"
export PYTHON="${PYTHON:-python3}"
export PYTHONPATH="${AVSE_TOOLKIT_ROOT}/src:${PYTHONPATH:-}"
