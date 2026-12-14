#!/bin/bash
# Production launcher for signed Kimi-K3.1-Pro-E8-1.15bpw on Flare v0.7.1 (internal port :8009).
# Public KLC port :8000 is fronted by klc-kimi-gateway.service (:8000 -> :8009).
set -euo pipefail

ulimit -n "$(ulimit -Hn)"

KIT="/home/brandonmusic/KLC_SANDBOXES/kimi31-klc-prod-kit"
FLARE_BIN="${FLARE_BIN:-/home/brandonmusic/.local/bin/flare}"
FLARE_PKG="${FLARE_PKG:-/media/brandonmusic/lawdawg/kimi31-flare-signed/gb202-tp5-202612090047/model.safetensors}"
PUBLISHER_KEYS="${PUBLISHER_KEYS:-/home/brandonmusic/.config/flare/signing/brandonmusic-20261121b/publisher.json}"
TRUST_STORE="${TRUST_STORE:-/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/bench_e8_tp5_1m/trust-brandonmusic.toml}"
PORT="${FLARE_PORT:-8009}"
ARGS_FILE="${FLARE_ARGS_FILE:-${KIT}/flare-kimi-prod.args}"

[[ -s "$FLARE_PKG" ]] || { echo "flare-kimi-prod-start: missing package $FLARE_PKG" >&2; exit 1; }
[[ -x "$FLARE_BIN" ]] || { echo "flare-kimi-prod-start: missing binary $FLARE_BIN" >&2; exit 1; }
[[ -s "$PUBLISHER_KEYS" ]] || { echo "flare-kimi-prod-start: missing publisher keys $PUBLISHER_KEYS" >&2; exit 1; }
[[ -s "$TRUST_STORE" ]] || { echo "flare-kimi-prod-start: missing trust store $TRUST_STORE" >&2; exit 1; }

if [[ "${FLARE_LAUNCH_TEST:-0}" != 1 ]]; then
  mkdir -p /run/lock/klc
  exec 9>/run/lock/klc/model-stack.lock
  flock -w 86400 9 || { echo "flare-kimi-prod-start: model-stack lease not acquired within 24 h" >&2; exit 1; }
fi

EXTRA=()
if [[ -f "$ARGS_FILE" ]]; then
  while read -r line; do
    [[ -z "$line" || "$line" == \#* ]] || EXTRA+=($line)
  done < "$ARGS_FILE"
fi

# shellcheck disable=SC2086
exec "$FLARE_BIN" run "$FLARE_PKG" \
  --gpus 0,1,2,3,4 \
  --host 127.0.0.1 \
  --port "$PORT" \
  --served-model-name Kimi-K3.1-Pro \
  --publisher-keys "$PUBLISHER_KEYS" \
  --trust-store "$TRUST_STORE" \
  "${EXTRA[@]}" ${FLARE_EXTRA_ARGS:-}
