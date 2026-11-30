#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

RUN_STAGE_1=0 \
RUN_STAGE_2=0 \
RUN_STAGE_3=0 \
RUN_STAGE_4=1 \
RUN_CRN=0 \
RUN_MAMBA=1 \
./run_stages_conference.sh
