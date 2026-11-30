#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUTPUT="${1:-$REPO_ROOT/pretrained/dnsmos/sig_bak_ovr.onnx}"
URL="https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"

mkdir -p "$(dirname "$OUTPUT")"

if [[ -s "$OUTPUT" ]]; then
  echo "DNSMOS model already exists: $OUTPUT"
  exit 0
fi

temporary="${OUTPUT}.download"
trap 'rm -f "$temporary"' EXIT

echo "Downloading official Microsoft DNSMOS P.835 model"
echo "Source: $URL"
curl --fail --location --retry 3 --output "$temporary" "$URL"

if [[ ! -s "$temporary" ]]; then
  echo "Downloaded DNSMOS model is empty." >&2
  exit 1
fi

mv "$temporary" "$OUTPUT"
echo "Saved: $OUTPUT"
sha256sum "$OUTPUT"
