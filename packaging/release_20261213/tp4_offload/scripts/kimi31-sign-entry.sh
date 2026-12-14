#!/usr/bin/env bash
# Signs the prepared Kimi-K3.1-Pro E8 1.15bpw TP=4 Tiered RAM Offload Flare package ENTRY
# (development-signed) with the publisher key in KEYDIR (namespace brandonmusic) and verifies
# the signed copy with flare inspect against KEYDIR/publisher.json and a fresh trust store.
# Weight files are hard links on the same filesystem (/); no GPU is used.
#
# Usage: kimi31-sign-entry.sh ENTRY OUT KEYDIR OFFICIAL_SOURCE
set -euo pipefail
ENTRY=${1:?the development-signed package directory}
OUT=${2:?the signed package directory to write}
KEYDIR=${3:?the publisher key folder}
SOURCE=${4:?the published repository URL}

DEV_TREE=/media/brandonmusic/data/kimi31-e8-tp4-offload-20261213
VENV_PYTHON=/media/brandonmusic/data/tier3-pr177-venv/bin/python
CONF=$DEV_TREE/kimi31-tp4-offload.toml
DEV_PUB=$DEV_TREE/development-publisher.json
FLARE_BIN=/home/brandonmusic/.local/bin/flare

export HOME=/home/brandonmusic
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=
export PYTHONPATH="${DEV_TREE}/pyext:${DEV_TREE}/fi/flashinfer/experimental/b12x/_compat:${DEV_TREE}/fi:${DEV_TREE}/hr:${DEV_TREE}/hi"

[[ -d $ENTRY ]] || { echo "Prepared package missing: $ENTRY" >&2; exit 2; }
[[ -e $OUT ]] && { echo "Signed copy already exists: $OUT" >&2; exit 2; }
[[ -s $KEYDIR/signing-key.pem && -s $KEYDIR/publisher.json ]] || { echo "No publisher key in $KEYDIR" >&2; exit 2; }

PART="$OUT.attempt-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$(dirname "$OUT")"

echo "Signing $(basename "$ENTRY") with key in $(basename "$KEYDIR")"
"$VENV_PYTHON" -m hyperflare_recipes.cli sign "$ENTRY" --config "$CONF" --output "$PART" \
  --signing-key "$KEYDIR/signing-key.pem" \
  --namespace brandonmusic \
  --official-source "$SOURCE" \
  --development-publisher "$DEV_PUB"

echo "=== verifying signed copy against $(basename "$KEYDIR")/publisher.json (fresh trust store) ==="
TMP_TRUST=$(mktemp)
trap 'rm -f "$TMP_TRUST"' EXIT
printf 'trusted = []\n' > "$TMP_TRUST"

INSPECT=$("$FLARE_BIN" inspect "$PART/model.safetensors" \
  --publisher-keys "$KEYDIR/publisher.json" \
  --trust-store "$TMP_TRUST" 2>&1) || true
echo "$INSPECT" | grep -v -E '^\s*$' | tail -16
grep -q "brandonmusic (signatures verified)" <<< "$INSPECT" || {
  echo "VERIFICATION FAILED: keeping scratch copy at $PART" >&2
  exit 3
}

mv "$PART" "$OUT"
echo "SIGNED AND VERIFIED: $OUT"
