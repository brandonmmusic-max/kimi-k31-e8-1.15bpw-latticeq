#!/usr/bin/env bash
set -euo pipefail

export HOME=/home/brandonmusic
export XDG_RUNTIME_DIR=/run/user/1000
export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus

BASE="/media/brandonmusic/data/kimi31-e8-lil-main-20261213"
VENV_PYTHON="/media/brandonmusic/data/tier3-pr177-venv/bin/python"
FLARE_BIN="${BASE}/bin/flare-main"
BENCH="/home/brandonmusic/KLC_SANDBOXES/llm-inference-bench-v0.9.2/llm_decode_bench.py"
TETRIS="/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/bench_e8_tp5_stage2/run_tetris_no_think.py"
CONF="${BASE}/kimi31-lil-main.toml"
PKG="$(cat "${BASE}/pkg_path.txt")"
PKG_DIR="$(dirname "${PKG}")"

if [[ -f "${PKG_DIR}/runner/development-publisher.json" ]]; then
  PUB_PROFILE="${PKG_DIR}/runner/development-publisher.json"
elif [[ -f "${BASE}/development-publisher.json" ]]; then
  PUB_PROFILE="${BASE}/development-publisher.json"
else
  PUB_PROFILE="/home/brandonmusic/.config/flare/development-publisher.json"
fi
TRUST_FILE="${BASE}/trust-local-dev.toml"
PORT=8012

mkdir -p "${BASE}/bench" /run/lock/klc
exec 9>/run/lock/klc/model-stack.lock
flock -n 9 || { echo "REFUSE: /run/lock/klc/model-stack.lock busy" >&2; exit 2; }

SERVER_PID=""
stop_server() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "Stopping :${PORT} server (PID ${SERVER_PID})..."
    kill -TERM "${SERVER_PID}" 2>/dev/null || true
    for _ in $(seq 1 60); do
      kill -0 "${SERVER_PID}" 2>/dev/null || break
      sleep 1
    done
    kill -KILL "${SERVER_PID}" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap stop_server EXIT

FP=$("${VENV_PYTHON}" -c "import hashlib,json; d=json.load(open('${PUB_PROFILE}')); d=d[0] if isinstance(d,list) else d; print(hashlib.sha256(bytes(d['public_key'])).hexdigest())")
echo "PKG=${PKG}"
echo "PUB_PROFILE=${PUB_PROFILE}"
echo "PUB_FP=${FP}"

cat > "${TRUST_FILE}" <<'EOF'
trusted = []
EOF

ulimit -n 65536
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_DEVICE_MAX_CONNECTIONS=32

echo "=== GPU Power & Memory Before Boot ==="
nvidia-smi --query-gpu=index,name,power.limit,memory.used,memory.total --format=csv,noheader

echo "=== Booting Kimi-K3.1-Pro E8 TP=5 (upstream main) on 127.0.0.1:${PORT} ==="
"${FLARE_BIN}" run "${PKG}" \
  --config "${CONF}" \
  --gpus 0,1,2,3,4 \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --served-model-name Kimi-K3.1-Pro \
  --no-advertise \
  --memory-limit -1536M \
  --prefix-cache-memory 128G \
  --lossless-kv-compression cpu \
  --publisher-keys "${PUB_PROFILE}" \
  --dangerously-approve-key "${FP}" \
  --dangerously-accept-publisher local-development \
  --trust-store "${TRUST_FILE}" \
  > "${BASE}/bench/serve-${PORT}.log" 2>&1 &
SERVER_PID=$!

READY=0
for i in $(seq 1 300); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "ERROR: :${PORT} server exited early!" >&2
    tail -n 60 "${BASE}/bench/serve-${PORT}.log" >&2
    exit 1
  fi
  if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "Server READY on :${PORT} after ${i}s"
    READY=1
    break
  fi
  sleep 1
done
(( READY == 1 )) || { echo "ERROR: server timed out waiting for /v1/models" >&2; tail -n 60 "${BASE}/bench/serve-${PORT}.log" >&2; exit 1; }

echo "=== Boot Summary from serve-${PORT}.log ==="
cat "${BASE}/bench/serve-${PORT}.log"
echo "=== GPU Memory After Boot ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,power.limit --format=csv,noheader

echo "=== (1) Quick Sanity Test (default sampling) ==="
"${VENV_PYTHON}" - <<PY
import json, urllib.request
req = urllib.request.Request(
    "http://127.0.0.1:${PORT}/v1/chat/completions",
    data=json.dumps({
        "model": "Kimi-K3.1-Pro",
        "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
        "max_tokens": 512,
    }).encode(),
    headers={"Content-Type": "application/json"},
)
d = json.loads(urllib.request.urlopen(req, timeout=60).read())
msg = d["choices"][0]["message"]
print("SANITY:", repr(msg.get("content")), "usage=", d.get("usage"))
assert "391" in (msg.get("content") or ""), f"Unexpected sanity response: {msg}"
PY

curl -sf "http://127.0.0.1:${PORT}/metrics" > "${BASE}/bench/metrics-before-decode.txt"

echo "=== (2) Sustained Decode C=1,2,4,8 at ctx=0 (--duration 30, --no-resume) ==="
"${VENV_PYTHON}" "${BENCH}" --host 127.0.0.1 --port "${PORT}" --model Kimi-K3.1-Pro \
  --skip-prefill --concurrency 1,2,4,8 --contexts 0 --duration 30 --max-tokens 8192 --no-resume \
  --output "${BASE}/bench/step1_decode_c1_c8.json" 2>&1 | tee "${BASE}/bench/step1_decode_c1_c8.log"

curl -sf "http://127.0.0.1:${PORT}/metrics" > "${BASE}/bench/metrics-after-decode.txt"

echo "=== (3) Cold Prefill 8k,64k,128k (--prefill-only, --no-resume) ==="
"${VENV_PYTHON}" "${BENCH}" --host 127.0.0.1 --port "${PORT}" --model Kimi-K3.1-Pro \
  --prefill-only --prefill-contexts 8k,64k,128k --no-resume \
  --output "${BASE}/bench/step1_prefill_8k_128k.json" 2>&1 | tee "${BASE}/bench/step1_prefill_8k_128k.log"

curl -sf "http://127.0.0.1:${PORT}/metrics" > "${BASE}/bench/metrics-after-prefill.txt"

echo "=== (4) 5x Single-File HTML Tetris (thinking OFF, default sampling) ==="
"${VENV_PYTHON}" "${TETRIS}" \
  --base-url "http://127.0.0.1:${PORT}" \
  --model Kimi-K3.1-Pro \
  --runs 5 \
  --out-dir "${BASE}/bench" 2>&1 | tee "${BASE}/bench/step2_tetris_no_think.log"

curl -sf "http://127.0.0.1:${PORT}/metrics" > "${BASE}/bench/metrics-after-tetris.txt"

echo "=== (5) Server Log Audit ==="
if grep -E -i 'panic|abort|segfault|SIGSEGV|SIGABRT|CUDA error|cudaError|illegal memory|device-side assert' "${BASE}/bench/serve-${PORT}.log"; then
  echo "ERROR: Fatal error detected in serve-${PORT}.log!" >&2
  exit 1
else
  echo "LOG AUDIT PASS: ZERO panics, aborts, segfaults, or CUDA errors."
fi

stop_server
echo "KIMI31_LIL_MAIN_BENCH_COMPLETE"
