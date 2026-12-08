#!/usr/bin/env bash
# Turn-key Stage 2 + Stage 3 sparse teacher shard dump for Kimi-K3.1-Pro on 8x B300.
# Default (#177): stage2_w2_plus_s3 (50.12M Wave 2 -> teacher_shards_stage2_w2/ + 1,500-seq 10.69M Stage 3 -> teacher_shards_stage3/).
# Captures vocab top-128 + 24 DSA indexers (stride=4) + 92 routers (stride=8) + 16 AttnRes depth-routing probs (stride=8).
# Requires all 8x B300 GPUs to be completely free (0 MiB allocated) before starting.
set -euo pipefail

CONTAINER_NAME="corpus-kimi31-teacher"
IMAGE="lmsysorg/sglang:dev-kimi-k31-pro"
MODEL_DIR="/mnt/nvme/models/Kimi-K3.1-Pro"
CODE_DIR="/mnt/nvme/kimi31/code"
LOG_DIR="/mnt/nvme/kimi31/logs"
JIT_DIR="/mnt/nvme/kimi31/jit_cache"
PORT=30000
SPLIT="${1:-stage2_w2_plus_s3}"

# 1. Hard GPU-free guard: abort if ANY GPU has > 100 MiB allocated.
MAX_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk "BEGIN{m=0} {if(\$1>m) m=\$1} END{print m}")
if [ "${MAX_USED}" -gt 100 ]; then
  echo "[ABORT] B300 GPUs are NOT free (max memory.used=${MAX_USED} MiB). Wait for active GPU job to finish." >&2
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv >&2
  exit 1
fi
echo "[stage2-teacher] GPU guard passed: all 8 GPUs free (max=${MAX_USED} MiB)."

# 2. Verify required corpus file(s) exist before starting teacher server.
case "${SPLIT}" in
  stage2_w2|stage2_wave2|stage2_wave2_25m)
    REQ_FILES=(/mnt/nvme/kimi31/corpus/kimi31_stage2_wave2_nv.pt)
    ;;
  stage2_w3|stage2_wave3|stage3_1500)
    REQ_FILES=(/mnt/nvme/kimi31/corpus/kimi31_stage2_wave3_nv.pt)
    ;;
  stage2_both|stage2_w2_plus_s3)
    REQ_FILES=(/mnt/nvme/kimi31/corpus/kimi31_stage2_wave2_nv.pt /mnt/nvme/kimi31/corpus/kimi31_stage2_wave3_nv.pt)
    ;;
  *)
    echo "[ABORT] Unsupported split: ${SPLIT} (expected stage2_w2_plus_s3, stage2_wave2, stage3_1500, stage2_wave3, or stage2_both)" >&2
    exit 1
    ;;
esac
for f in "${REQ_FILES[@]}"; do
  if [ ! -f "$f" ]; then
    echo "[ABORT] Missing corpus file: $f" >&2
    exit 1
  fi
done

# 3. Clean up any leftover container with OUR exact name only.
sudo docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

# 4. Sequentially prewarm teacher safetensors into RAM page cache if not already hot.
echo "[stage2-teacher] Prewarming ${MODEL_DIR}/model-*.safetensors into RAM page cache (12 parallel sequential readers)..."
t0=$(date +%s)
ls "${MODEL_DIR}"/model-*.safetensors | xargs -P 12 -I{} dd if={} of=/dev/null bs=64M status=none
t1=$(date +%s)
echo "[stage2-teacher] Prewarm complete in $((t1 - t0))s."

# 5. Cleanup trap so our teacher container is always removed on exit/error.
cleanup() {
  echo "[stage2-teacher] Stopping and removing ${CONTAINER_NAME}..."
  sudo docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

# 6. Start hot SGLang TP=8 EP=8 FlashInfer MXFP4 teacher server with cached JIT + 8 hooks (incl. 16-site AttnRes).
mkdir -p "${LOG_DIR}" /mnt/nvme/kimi31/teacher_shards_stage2_w2 /mnt/nvme/kimi31/teacher_shards_stage2_w3 /mnt/nvme/kimi31/teacher_shards_stage3 /mnt/nvme/kimi31/gate_check/qad_stage2_smoke
rm -f "${LOG_DIR}/TARGET.json" "${LOG_DIR}/TARGET.json.tmp"

echo "[stage2-teacher] Starting ${CONTAINER_NAME} (TP=8, EP=8, flashinfer_mxfp4, port=${PORT}, split=${SPLIT})..."
sudo docker run -d --name "${CONTAINER_NAME}" \
  --gpus all --ipc=host --shm-size=64g --network=host \
  -e MODEL_DIR="${MODEL_DIR}" \
  -e CODE_DIR="${CODE_DIR}" \
  -e LOG_DIR="${LOG_DIR}" \
  -e PORT="${PORT}" \
  -e LOADER_CFG="{\"enable_multithread_load\": true, \"num_threads\": 8}" \
  -v /mnt/nvme:/mnt/nvme \
  -v "${JIT_DIR}/sglang:/root/.cache/sglang" \
  -v "${JIT_DIR}/flashinfer:/root/.cache/flashinfer" \
  -v "${JIT_DIR}/triton:/root/.triton" \
  -v "${JIT_DIR}/huggingface:/root/.cache/huggingface" \
  "${IMAGE}" \
  bash -lc '\''
    set -euo pipefail
    python3 "${CODE_DIR}/install_all_hooks.py"
    exec python3 -m sglang.launch_server \
      --model-path "${MODEL_DIR}" \
      --trust-remote-code \
      --tp-size 8 \
      --ep-size 8 \
      --host 127.0.0.1 \
      --port "${PORT}" \
      --mem-fraction-static 0.85 \
      --disable-radix-cache \
      --chunked-prefill-size -1 \
      --max-prefill-tokens 16384 \
      --disable-cuda-graph \
      --model-loader-extra-config "${LOADER_CFG}" \
      --skip-server-warmup \
      --watchdog-timeout 900 \
      > "${LOG_DIR}/teacher_stage2_server.log" 2>&1
  '\''

# 7. Mandatory 1-sequence pre-flight smoke gate verifying 24 DSA + 92 router + 16 AttnRes sites before full dump.
echo "[stage2-teacher] Running 1-sequence smoke gate (verifying 24 DSA + 92 routers + 16 AttnRes depth-routing sites)..."
sudo docker exec "${CONTAINER_NAME}" \
  python3 -u "${CODE_DIR}/drive_qad_sparse.py" \
    --port "${PORT}" \
    --smoke \
    --split "${SPLIT}" \
    --idx-stride 4 \
    --router-stride 8 \
    --attn-res-stride 8 \
  2>&1 | tee "${LOG_DIR}/qad_stage2_smoke.log"

# 8. Run QAD sparse teacher shard driver inside the container (uses container PyTorch, zero extra GPU touch).
echo "[stage2-teacher] Running drive_qad_sparse.py --split ${SPLIT} --idx-stride 4 --router-stride 8 --attn-res-stride 8 --max-inflight 8..."
sudo docker exec "${CONTAINER_NAME}" \
  python3 -u "${CODE_DIR}/drive_qad_sparse.py" \
    --port "${PORT}" \
    --split "${SPLIT}" \
    --idx-stride 4 \
    --router-stride 8 \
    --attn-res-stride 8 \
    --max-inflight 8 \
  2>&1 | tee "${LOG_DIR}/qad_stage2_dump.log"

# 9. Stop server and release GPUs cleanly (trap also runs on exit).
cleanup
trap - EXIT

sleep 3
echo "[stage2-teacher] Fixing ownership on teacher shard directories..."
sudo chown -R brandonmusic:brandonmusic \
  /mnt/nvme/kimi31/teacher_shards_stage2_w2 \
  /mnt/nvme/kimi31/teacher_shards_stage2_w3 \
  /mnt/nvme/kimi31/teacher_shards_stage3 \
  /mnt/nvme/kimi31/gate_check \
  "${LOG_DIR}"

echo "[stage2-teacher] Final GPU verification:"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
date -u +"%Y-%m-%dT%H:%M:%SZ STAGE2_${SPLIT}_DONE" > "${LOG_DIR}/QAD_STAGE2_DONE"
echo "[stage2-teacher] COMPLETE (${SPLIT})."
