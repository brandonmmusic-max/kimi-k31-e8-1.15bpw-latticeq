#!/usr/bin/env bash
set -euo pipefail

export XDG_RUNTIME_DIR=/run/user/$(id -u)
export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus

WORK="/home/brandonmusic/KLC_SANDBOXES/klcbench-kimi31-20261212"
OUT="${WORK}/out"
RUNS_DIR="${WORK}/klc_runs"
mkdir -p "${OUT}" "${RUNS_DIR}"

BFCL_ROOT="/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/bench_e8_tp5_1m/prod_readiness/bfcl"
LT_FILE="${BFCL_ROOT}/result/Kimi-K3.1-Pro-E8-1.15bpw-FC/multi_turn/BFCL_v4_multi_turn_long_context_result.json"
BFCL_DIR="/home/brandonmusic/KLC_SANDBOXES/tml-varloop-20261120/tools/bfcl"
BFCL_PY="${BFCL_DIR}/.venv/bin/python"
BFCL_SCRIPT="/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/bench_e8_tp5_1m/run_bfcl_kimi31.py"

KLC_APP="/home/brandonmusic/KLC_SANDBOXES/klc-ui-sandbox-20260428-000408/source_snapshot/kentucky_legal_counsel_local"
KLC_PY="/home/brandonmusic/klc-env/bin/python"
KLCBENCH="/home/brandonmusic/KLC_SANDBOXES/klcbench"
PROMPT_FILE="${KLCBENCH}/prompt/lemaster_prompt.txt"
DROPIN="${HOME}/.config/systemd/user/klc-backend.service.d/90-bench.conf"

PROXY_PORT=18962
PROXY_PID=""
DROPIN_WRITTEN=0

cleanup() {
  if [ "${DROPIN_WRITTEN}" -eq 1 ] && [ -f "${DROPIN}" ]; then
    echo "[lemaster] $(date -Is) restoring klc-backend.service (removing temporary 90-bench.conf) ..."
    rm -f "${DROPIN}"
    systemctl --user daemon-reload || true
    systemctl --user restart klc-backend.service || true
    DROPIN_WRITTEN=0
  fi
  if [ -n "${PROXY_PID}" ]; then
    kill "${PROXY_PID}" 2>/dev/null || true
    wait "${PROXY_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "[lemaster] $(date -Is) Step 1: waiting for BFCL multi_turn_long_context to reach 200/200 ..."
while true; do
  n=0
  if [ -f "${LT_FILE}" ]; then
    n=$(wc -l < "${LT_FILE}")
  fi
  if [ "${n}" -ge 200 ]; then
    echo "[lemaster] $(date -Is) multi_turn_long_context reached ${n}/200!"
    break
  fi
  echo "[lemaster] $(date -Is) multi_turn_long_context=${n}/200 (checking again in 20s)"
  sleep 20
done

echo "[lemaster] $(date -Is) Step 2: pausing BFCL before miss_func/miss_param and scoring all 4,041 completed cases ..."
# Wait 3s for any flush, then stop BFCL generate + its proxy cleanly (using [r] pattern so we never self-match)
sleep 3
pkill -TERM -f "[r]un_bfcl_kimi31.py generate" 2>/dev/null || true
pkill -TERM -f "[r]un_post_needle_evals.sh" 2>/dev/null || true
pkill -TERM -f "[l]b-proxy.py 8032" 2>/dev/null || true
sleep 5
pkill -KILL -f "[r]un_bfcl_kimi31.py generate" 2>/dev/null || true
pkill -KILL -f "[l]b-proxy.py 8032" 2>/dev/null || true

(
  cd "${BFCL_DIR}"
  BFCL_PROJECT_ROOT="${BFCL_ROOT}" OPENAI_API_KEY=local \
    "${BFCL_PY}" -u "${BFCL_SCRIPT}" evaluate \
      --model Kimi-K3.1-Pro-E8-1.15bpw-FC \
      --test-category single_turn,multi_turn_base,multi_turn_long_context \
      2>&1 | tee "${BFCL_ROOT}/evaluate_4041.log"
)
echo "[lemaster] $(date -Is) BFCL 4,041-case CSV:"
cat "${BFCL_ROOT}/score/data_overall.csv" || true

echo ""
echo "[lemaster] $(date -Is) Step 3: starting sampling-strip proxy :${PROXY_PORT} -> :8012 and running preflight ..."
"${KLC_PY}" -u "${WORK}/kimi_klc_proxy.py" "${PROXY_PORT}" "http://127.0.0.1:8012" > "${WORK}/klc_proxy.log" 2>&1 &
PROXY_PID=$!
for i in $(seq 1 40); do
  if curl -sf "http://127.0.0.1:${PROXY_PORT}/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done
# Verify sampling strip with temperature=0.2 (which Flare fixed-1.0 core would reject without proxy)
curl -sf -m 60 "http://127.0.0.1:${PROXY_PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"Kimi-K3.1-Pro","temperature":0.2,"top_p":0.8,"max_tokens":16,"messages":[{"role":"user","content":"Reply OK."}]}' \
  > "${WORK}/proxy_preflight.json"
echo "[lemaster] proxy preflight OK: $(head -c 240 "${WORK}/proxy_preflight.json")"

echo ""
echo "=================================================================="
echo "[lemaster] $(date -Is) Step 4: Kimi through full KLC pipeline ONLY ('kimi31_klc')"
echo "=================================================================="
mkdir -p "$(dirname "${DROPIN}")"
cat > "${DROPIN}" <<EOF
# Temporary, written by the Kimi-K3.1-Pro LeMaster benchmark. Deleted on exit.
[Service]
ExecStartPre=
Environment=COMPOSER_BASE_URL=http://127.0.0.1:${PROXY_PORT}/v1
Environment=COMPOSER_MODEL=Kimi-K3.1-Pro
Environment=BACKEND_PROFILE=glm-5.3
Environment=LLM_BASE_URL=http://127.0.0.1:${PROXY_PORT}/v1
Environment=LLM_MODEL_NAME=Kimi-K3.1-Pro
Environment=LOCAL_LLM_URL=http://127.0.0.1:${PROXY_PORT}/v1
Environment=LOCAL_LLM_MODEL=Kimi-K3.1-Pro
Environment=COMPOSER_TIMEOUT=5400
EOF
DROPIN_WRITTEN=1
systemctl --user daemon-reload
systemctl --user restart klc-backend.service

echo "[lemaster] waiting for klc-backend.service :8810/health (neo4j_connected=true) ..."
ready=0
for i in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:8810/health" | grep -q '"neo4j_connected":true'; then
    ready=1
    break
  fi
  sleep 5
done
if [ "${ready}" -ne 1 ]; then
  echo "[lemaster] ERROR: klc-backend.service did not become healthy!"
  exit 1
fi
echo "[lemaster] $(date -Is) klc-backend.service is healthy and pointed at Kimi via :${PROXY_PORT}!"

T0=$(date +%s)
JWT_SECRET_VAL=$(cat "${HOME}/.config/klc/secrets/jwt-secret" | tr -d '\r\n')
(
  cd "${KLC_APP}"
  JWT_SECRET="${JWT_SECRET_VAL}" "${KLC_PY}" -u scripts/live_pipeline_grade.py \
    --scenario lemaster_kimi31 \
    --prompt-file "${PROMPT_FILE}" \
    --document-type appellate_brief \
    --base-url http://127.0.0.1:8810 \
    --timeout-s 5400 \
    --out-dir "${RUNS_DIR}" \
    2>&1 | tee "${WORK}/kimi31_klc.driver.log"
) || echo "[lemaster] WARNING: live_pipeline_grade exited non-zero (proceeding to collect brief)"

"${KLC_PY}" -u "${WORK}/collect_kimi31_klc.py" "${RUNS_DIR}" "${WORK}/kimi31_klc.driver.log" "${OUT}/kimi31_klc" "${T0}" \
  2>&1 | tee "${WORK}/collect_klc.log"

# Restore klc-backend immediately once KLC arm completes
echo "[lemaster] $(date -Is) restoring klc-backend.service back to production settings ..."
rm -f "${DROPIN}"
DROPIN_WRITTEN=0
systemctl --user daemon-reload
systemctl --user restart klc-backend.service

echo ""
echo "=================================================================="
echo "[lemaster] $(date -Is) Step 5: KLCBench Objective (Neo4j 205K KY corpus) + 3-pass GLM-5.4 Blind Judge + Report"
echo "=================================================================="
NEO4J_PW=$(cat "${HOME}/.config/klc/secrets/neo4j-password" | tr -d '\r\n')
ZAI_KEY=$("${KLC_PY}" -c 'import json; print(json.load(open("/home/brandonmusic/.openclaw/openclaw.json"))["models"]["providers"]["zai"]["apiKey"])')

if [ -s "${OUT}/kimi31_klc.md" ]; then
  NEO4J_URI="bolt://localhost:7687" NEO4J_USER="neo4j" NEO4J_PASSWORD="${NEO4J_PW}" \
    "${KLC_PY}" -u "${KLCBENCH}/harness/objective_score.py" \
      --brief "${OUT}/kimi31_klc.md" \
      --out "${OUT}/kimi31_klc.objective.json" \
      2>&1 | tee "${WORK}/kimi31_klc.objective.log"

  KLCBENCH_GRADER=openai \
  KLCBENCH_GRADER_BASE_URL="https://api.z.ai/api/coding/paas/v4" \
  KLCBENCH_GRADER_MODEL="glm-5.4" \
  KLCBENCH_GRADER_API_KEY="${ZAI_KEY}" \
    "${KLC_PY}" -u "${KLCBENCH}/harness/judge.py" \
      --briefs "${OUT}/kimi31_klc.md" \
      --repeats 3 \
      --out-dir "${OUT}/judged" \
      2>&1 | tee "${WORK}/judge_glm54.log"

  NEO4J_URI="bolt://localhost:7687" NEO4J_USER="neo4j" NEO4J_PASSWORD="${NEO4J_PW}" \
    "${KLC_PY}" -u "${KLCBENCH}/harness/report.py" \
      --out-dir "${OUT}" \
      2>&1 | tee "${WORK}/report.log"
else
  echo "[lemaster] ERROR: ${OUT}/kimi31_klc.md is missing or empty!"
fi

echo ""
echo "[lemaster] $(date -Is) FULL KLC-ONLY LEMASTER BENCHMARK COMPLETE."
cat "${OUT}/RESULTS.md" || true
