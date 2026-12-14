#!/usr/bin/env bash
set -euo pipefail

BASE="/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/bench_e8_tp5_1m"
BENCH_DIR="/home/brandonmusic/KLC_SANDBOXES/llm-inference-bench-v0.9.2"
BENCH_PY="${BENCH_DIR}/.venv/bin/python"
BFCL_DIR="/home/brandonmusic/KLC_SANDBOXES/tml-varloop-20261120/tools/bfcl"
BFCL_PY="${BFCL_DIR}/.venv/bin/python"
AGENTIC_PY="/home/brandonmusic/KLC_SANDBOXES/tml-varloop-20261120/tools/repro/agentic_suite.py"
PROXY_PY="/home/brandonmusic/KLC_SANDBOXES/tml-varloop-20261120/scripts/lb-proxy.py"
KLC_PY="/home/brandonmusic/klc-env/bin/python"

PORT=8012
PROXY_PORT=8032
MODEL="Kimi-K3.1-Pro"
OUT="${BASE}/prod_readiness"
mkdir -p "${OUT}/bfcl"

snap_metrics() {
  curl -sf "http://127.0.0.1:${PORT}/metrics" > "${OUT}/metrics-$1.txt" || true
}

PROXY_PID=""
cleanup() {
  if [ -n "${PROXY_PID}" ]; then
    kill "${PROXY_PID}" 2>/dev/null || true
    wait "${PROXY_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "[eval] $(date -Is) verifying server health at 127.0.0.1:${PORT} ..."
curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null
snap_metrics "before-all"

echo ""
echo "=================================================================="
echo "[eval] $(date -Is) 1/4: MMLU-Pro (200 samples, C=8, temp=1.0, top_p=0.95)"
echo "=================================================================="
"${BENCH_PY}" -u "${BENCH_DIR}/llm_decode_bench.py" \
  --host 127.0.0.1 --port "${PORT}" \
  --model "${MODEL}" \
  --completion-stats \
  --test-profile mmlu-pro \
  --completion-stats-runs 200 \
  --completion-stats-concurrency 8 \
  --completion-stats-temperature 1.0 \
  --completion-stats-top-p 0.95 \
  --display-mode plain \
  --output "${OUT}/mmlu_pro_200_c8.json" \
  2>&1 | tee "${OUT}/mmlu_pro_200_c8.log"
snap_metrics "after-mmlu-pro"

echo ""
echo "=================================================================="
echo "[eval] $(date -Is) 2/4: GSM8K (200 samples, C=8, temp=1.0, top_p=0.95)"
echo "=================================================================="
"${BENCH_PY}" -u "${BENCH_DIR}/llm_decode_bench.py" \
  --host 127.0.0.1 --port "${PORT}" \
  --model "${MODEL}" \
  --completion-stats \
  --test-profile gsm8k \
  --completion-stats-runs 200 \
  --completion-stats-concurrency 8 \
  --completion-stats-temperature 1.0 \
  --completion-stats-top-p 0.95 \
  --display-mode plain \
  --output "${OUT}/gsm8k_200_c8.json" \
  2>&1 | tee "${OUT}/gsm8k_200_c8.log"
snap_metrics "after-gsm8k"

echo ""
echo "=================================================================="
echo "[eval] $(date -Is) 3/4: Agentic Multi-Turn & Tool-Call Regression Suite (3 trials, default sampling)"
echo "=================================================================="
"${KLC_PY}" -u "${AGENTIC_PY}" "${PORT}" \
  --trials 3 \
  --model "${MODEL}" \
  --out "${OUT}/agentic_suite.json" \
  2>&1 | tee "${OUT}/agentic_suite.log" || echo "[eval] WARNING: agentic_suite exited non-zero"
snap_metrics "after-agentic"

echo ""
echo "=================================================================="
echo "[eval] $(date -Is) 4/4: BFCL v4 (single_turn,multi_turn, temp=1.0, C=8 via proxy)"
echo "=================================================================="
LB_DROP_FIELDS=store LB_DEFAULT_MAX_TOKENS=32768 \
  "${KLC_PY}" -I "${PROXY_PY}" "${PROXY_PORT}" "http://127.0.0.1:${PORT}" \
  > "${OUT}/bfcl/proxy.log" 2>&1 &
PROXY_PID=$!

for i in $(seq 1 40); do
  if curl -sf "http://127.0.0.1:${PROXY_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

echo "[eval] preflight tool call through proxy ..."
curl -sf -m 180 "http://127.0.0.1:${PROXY_PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"'"${MODEL}"'","temperature":1.0,"store":false,"messages":[{"role":"user","content":"What is the weather in Paris in Celsius? Use the tool."}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city","unit"]}}}]}' \
  > "${OUT}/bfcl/preflight.json"
grep -q '"tool_calls"' "${OUT}/bfcl/preflight.json" && echo "[eval] BFCL proxy preflight OK (tool_calls present)" || echo "[eval] WARNING: BFCL preflight did not return tool_calls: $(head -c 300 "${OUT}/bfcl/preflight.json")"

(
  cd "${BFCL_DIR}"
  BFCL_PROJECT_ROOT="${OUT}/bfcl" \
  OPENAI_BASE_URL="http://127.0.0.1:${PROXY_PORT}/v1" \
  OPENAI_API_KEY=local \
  timeout 28800 "${BFCL_PY}" -u "${BASE}/run_bfcl_kimi31.py" generate \
    --model Kimi-K3.1-Pro-E8-1.15bpw-FC \
    --test-category single_turn,multi_turn \
    --temperature 1.0 \
    --num-threads 8 \
    2>&1 | tee "${OUT}/bfcl/generate.log"
)

echo "[eval] $(date -Is) BFCL generate complete; running BFCL evaluate ..."
(
  cd "${BFCL_DIR}"
  BFCL_PROJECT_ROOT="${OUT}/bfcl" \
  OPENAI_API_KEY=local \
  timeout 3600 "${BFCL_PY}" -u "${BASE}/run_bfcl_kimi31.py" evaluate \
    --model Kimi-K3.1-Pro-E8-1.15bpw-FC \
    --test-category single_turn,multi_turn \
    2>&1 | tee "${OUT}/bfcl/evaluate.log"
)
snap_metrics "after-bfcl"
echo "[eval] $(date -Is) ALL POST-NEEDLE PRODUCTION-READINESS SUITES COMPLETE."
