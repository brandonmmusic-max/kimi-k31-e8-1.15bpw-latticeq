#!/usr/bin/env bash
set -euo pipefail

BFCL_DRIVER_PID=2353259
BASE="/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/bench_e8_tp5_1m"
BENCH_DIR="/home/brandonmusic/KLC_SANDBOXES/llm-inference-bench-v0.9.2"
BENCH_PY="${BENCH_DIR}/.venv/bin/python"
OUT="${BASE}/prod_readiness"
PORT=8012
MODEL="Kimi-K3.1-Pro"

echo "[mmlu400] $(date -Is) waiting for run_post_needle_evals.sh (PID ${BFCL_DRIVER_PID}) to finish BFCL v4 ..."
while kill -0 "${BFCL_DRIVER_PID}" 2>/dev/null; do
  sleep 15
done
echo "[mmlu400] $(date -Is) BFCL driver PID ${BFCL_DRIVER_PID} exited; verifying server health at 127.0.0.1:${PORT} ..."
curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null
curl -sf "http://127.0.0.1:${PORT}/metrics" > "${OUT}/metrics-before-mmlu-pro-400.txt" || true

echo "=================================================================="
echo "[mmlu400] $(date -Is) STARTING MMLU-Pro (400 samples, C=8, temp=1.0, top_p=0.95)"
echo "=================================================================="
"${BENCH_PY}" -u "${BENCH_DIR}/llm_decode_bench.py" \
  --host 127.0.0.1 --port "${PORT}" \
  --model "${MODEL}" \
  --completion-stats \
  --test-profile mmlu-pro \
  --completion-stats-runs 400 \
  --completion-stats-concurrency 8 \
  --completion-stats-temperature 1.0 \
  --completion-stats-top-p 0.95 \
  --display-mode plain \
  --output "${OUT}/mmlu_pro_400_c8.json" \
  2>&1 | tee "${OUT}/mmlu_pro_400_c8.log"

curl -sf "http://127.0.0.1:${PORT}/metrics" > "${OUT}/metrics-after-mmlu-pro-400.txt" || true
echo "[mmlu400] $(date -Is) MMLU-Pro 400-SAMPLE RUN COMPLETE."
