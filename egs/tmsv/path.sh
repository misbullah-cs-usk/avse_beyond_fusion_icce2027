#!/usr/bin/env bash

export AVSE_TOOLKIT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="$AVSE_TOOLKIT_ROOT/src:${PYTHONPATH:-}"
