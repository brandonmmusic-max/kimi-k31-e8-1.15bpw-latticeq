#!/usr/bin/env bash
set -euo pipefail

export HOME=/home/brandonmusic
export XDG_RUNTIME_DIR=/run/user/1000
export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus

BASE="/media/brandonmusic/data/kimi31-e8-lil-main-20261213"
VENV_PYTHON="/media/brandonmusic/data/tier3-pr177-venv/bin/python"
KLC_PY="/home/brandonmusic/klc-env/bin/python"
FLARE_BIN="${BASE}/bin/flare-main"
CONF="${BASE}/kimi31-lil-main.toml"
PKG="$(cat "${BASE}/pkg_path.txt")"
PKG_DIR="$(dirname "${PKG}")"
PUB_PROFILE="${BASE}/development-publisher.json"
TRUST_FILE="${BASE}/trust-local-dev.toml"
AGENTIC_PY="/home/brandonmusic/KLC_SANDBOXES/tml-varloop-20261120/tools/repro/agentic_suite.py"
PROXY_PY="/home/brandonmusic/KLC_SANDBOXES/tml-varloop-20261120/scripts/lb-proxy.py"
BFCL_DIR="/home/brandonmusic/KLC_SANDBOXES/tml-varloop-20261120/tools/bfcl"
BFCL_PY="${BFCL_DIR}/.venv/bin/python"
BFCL_ENTRY="/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/bench_e8_tp5_1m/run_bfcl_kimi31.py"
OUT="${BASE}/gate/autotune-202612131435"
PORT=8012
PROXY_PORT=8032
MODEL="Kimi-K3.1-Pro"
BFCL_CATS="simple_python,multiple,parallel,parallel_multiple,irrelevance,live_simple,multi_turn_base"

mkdir -p "${OUT}/bfcl" /run/lock/klc
exec 9>/run/lock/klc/model-stack.lock
flock -n 9 || { echo "REFUSE: /run/lock/klc/model-stack.lock busy" >&2; exit 2; }

SERVER_PID=""
PROXY_PID=""
cleanup() {
  if [[ -n "${PROXY_PID}" ]] && kill -0 "${PROXY_PID}" 2>/dev/null; then
    kill "${PROXY_PID}" 2>/dev/null || true
    wait "${PROXY_PID}" 2>/dev/null || true
  fi
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "Stopping :${PORT} server (PID ${SERVER_PID})..."
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    for _ in $(seq 1 60); do
      kill -0 "${SERVER_PID}" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

FP=$("${VENV_PYTHON}" -c "import hashlib,json; d=json.load(open('${PUB_PROFILE}')); d=d[0] if isinstance(d,list) else d; print(hashlib.sha256(bytes(d['public_key'])).hexdigest())")
printf 'trusted = []\n' > "${TRUST_FILE}"

ulimit -n 65536
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_DEVICE_MAX_CONNECTIONS=32

echo "=== RELEASE GATE START $(date -Is) PKG=${PKG} ==="
nvidia-smi --query-gpu=index,name,power.limit,clocks.max.gr,clocks.max.mem,memory.used --format=csv,noheader

"${FLARE_BIN}" run "${PKG}" \
  --config "${CONF}" \
  --gpus 0,1,2,3,4 \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --served-model-name "${MODEL}" \
  --no-advertise \
  --memory-limit -1536M \
  --prefix-cache-memory 128G \
  --lossless-kv-compression cpu \
  --publisher-keys "${PUB_PROFILE}" \
  --dangerously-approve-key "${FP}" \
  --dangerously-accept-publisher local-development \
  --trust-store "${TRUST_FILE}" \
  > "${OUT}/serve-${PORT}.log" 2>&1 &
SERVER_PID=$!

READY=0
for i in $(seq 1 300); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "ERROR: :${PORT} server exited early!" >&2
    tail -n 60 "${OUT}/serve-${PORT}.log" >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "Server READY on :${PORT} after ${i}s"
    READY=1
    break
  fi
  sleep 1
done
(( READY == 1 )) || { echo "ERROR: server timed out" >&2; exit 1; }

echo "=== (1/3) Smoke Test (default sampling) ==="
curl -sf -m 180 "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 17 times 23? Give just the number.\"}],\"max_tokens\":512}" \
  > "${OUT}/smoke.json"
grep -q "391" "${OUT}/smoke.json" && echo "SMOKE PASS (391)" || { echo "SMOKE FAIL"; cat "${OUT}/smoke.json"; exit 1; }

echo "=== (2/3) Agentic Multi-Turn & Tool-Call Suite (3 trials, default sampling) ==="
FAIL=0
"${KLC_PY}" -u "${AGENTIC_PY}" "${PORT}" \
  --trials 3 \
  --model "${MODEL}" \
  --out "${OUT}/agentic_suite.json" \
  2>&1 | tee "${OUT}/agentic_suite.log" || FAIL=1

echo "=== (3/3) BFCL v4 Release-Gate Slice (${BFCL_CATS}, temp=1.0, C=8) ==="
LB_DROP_FIELDS=store LB_DEFAULT_MAX_TOKENS=32768 \
  "${KLC_PY}" -I "${PROXY_PY}" "${PROXY_PORT}" "http://127.0.0.1:${PORT}" \
  > "${OUT}/bfcl/proxy.log" 2>&1 &
PROXY_PID=$!
for _ in $(seq 1 40); do
  curl -sf "http://127.0.0.1:${PROXY_PORT}/health" >/dev/null 2>&1 && break
  sleep 0.5
done

curl -sf -m 180 "http://127.0.0.1:${PROXY_PORT}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d '{"model":"'"${MODEL}"'","temperature":1.0,"store":false,"messages":[{"role":"user","content":"What is the weather in Paris in Celsius? Use the tool."}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city","unit"]}}}]}' \
  > "${OUT}/bfcl/preflight.json"
grep -q '"tool_calls"' "${OUT}/bfcl/preflight.json" && echo "BFCL proxy preflight OK" || { echo "BFCL preflight WARN"; FAIL=1; }

(
  cd "${BFCL_DIR}"
  BFCL_PROJECT_ROOT="${OUT}/bfcl" \
  OPENAI_BASE_URL="http://127.0.0.1:${PROXY_PORT}/v1" \
  OPENAI_API_KEY=local \
  "${BFCL_PY}" -u "${BFCL_ENTRY}" generate \
    --model Kimi-K3.1-Pro-E8-1.15bpw-FC \
    --test-category "${BFCL_CATS}" \
    --temperature 1.0 \
    --num-threads 8 \
    2>&1 | tee "${OUT}/bfcl/generate.log"

  BFCL_PROJECT_ROOT="${OUT}/bfcl" \
  OPENAI_API_KEY=local \
  "${BFCL_PY}" -u "${BFCL_ENTRY}" evaluate \
    --model Kimi-K3.1-Pro-E8-1.15bpw-FC \
    --test-category "${BFCL_CATS}" \
    2>&1 | tee "${OUT}/bfcl/evaluate.log"
)

BFCL_ERRS=$(cat $(find "${OUT}/bfcl/result" -name "*_result.json" 2>/dev/null) /dev/null | grep -c "Error during inference" || true)
echo "BFCL inference errors: ${BFCL_ERRS}"
(( BFCL_ERRS == 0 )) || FAIL=1

HTTP500=$(grep -E -c 'HTTP/1\.[01]" 500|status=500|code=server_error|panic|abort|segfault|SIGSEGV|SIGABRT|CUDA error|cudaError|illegal memory|device-side assert' "${OUT}/serve-${PORT}.log" "${OUT}/bfcl/proxy.log" 2>/dev/null | awk -F: '{s+=$2} END{print s+0}')
echo "Server/proxy fatal or 500 errors: ${HTTP500}"
(( HTTP500 == 0 )) || FAIL=1

curl -sf "http://127.0.0.1:${PORT}/metrics" > "${OUT}/metrics-after-gate.txt" || true

if (( FAIL == 0 )); then
  echo "PASS" > "${OUT}/VERDICT"
  echo "=== RELEASE GATE VERDICT: PASS ($(date -Is)) ==="
else
  echo "FAIL" > "${OUT}/VERDICT"
  echo "=== RELEASE GATE VERDICT: FAIL ($(date -Is)) ==="
  exit 1
fi
