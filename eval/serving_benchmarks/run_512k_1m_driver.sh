#!/usr/bin/env bash
set -euo pipefail

BASE="/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/bench_e8_tp5_1m"
PY="/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/.venv/bin/python"
URL="http://127.0.0.1:8012"

echo "[driver] $(date -Is) waiting for Kimi Flare server at ${URL}/health ..."
ready=0
for i in $(seq 1 180); do
  if curl -sf "${URL}/health" >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 2
done
if [ "${ready}" -ne 1 ]; then
  echo "[driver] ERROR: server did not become healthy within 360s"
  exit 1
fi
echo "[driver] $(date -Is) server is healthy! Checking /v1/models and KV capacity..."
curl -sf "${URL}/v1/models" && echo ""
curl -sf "${URL}/metrics" | grep -E "kv_cache|prefix_cache|max_seq|tokens_capacity|memory" | head -n 30 || true

echo ""
echo "=================================================================="
echo "[driver] $(date -Is) STARTING 512K NEEDLE-IN-A-HAYSTACK (524,288 tok, depths 5/25/50/75/95)"
echo "=================================================================="
"${PY}" -u "${BASE}/run_needle_longctx.py" \
  --base-url "${URL}" \
  --model "Kimi-K3.1-Pro" \
  --suite-tag "512K" \
  --target-tokens 524288 \
  --tol-tokens 8000 \
  --max-tokens 4096 \
  --depths "5,25,50,75,95" \
  --output-dir "${BASE}/needle_512k" \
  --summary-path "${BASE}/summary_512k.json" \
  --timeout 2400 || echo "[driver] 512K suite exited non-zero (continuing to 1M)"

echo ""
echo "=================================================================="
echo "[driver] $(date -Is) STARTING 1M NEEDLE-IN-A-HAYSTACK (1,032,192 tok, depths 5/25/50/75/95)"
echo "=================================================================="
"${PY}" -u "${BASE}/run_needle_longctx.py" \
  --base-url "${URL}" \
  --model "Kimi-K3.1-Pro" \
  --suite-tag "1M" \
  --target-tokens 1032192 \
  --tol-tokens 10000 \
  --max-tokens 4096 \
  --depths "5,25,50,75,95" \
  --output-dir "${BASE}/needle_1m" \
  --summary-path "${BASE}/summary_1m.json" \
  --timeout 3600 || echo "[driver] 1M suite exited non-zero"

echo ""
echo "[driver] $(date -Is) ALL LONG-CONTEXT NEEDLE SUITES COMPLETE."
