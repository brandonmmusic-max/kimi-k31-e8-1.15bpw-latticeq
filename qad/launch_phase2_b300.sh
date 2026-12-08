#!/usr/bin/env bash
set -euo pipefail

# Turn-key Phase 2 launcher on 8x B300 (strictly named container: qec-trainer-kimi31-p2)
# Usage:
#   ./launch_phase2_b300.sh canary_ptq      # Post-PTQ 16x8K+16x2K FP64 baseline
#   ./launch_phase2_b300.sh stage1          # Global 93L warm alignment (15M tok) + sensitivity profile
#   ./launch_phase2_b300.sh stage2          # Bottom-up K=6 ParetoQ E8 Lattice-STE (canary-gated)
#   ./launch_phase2_b300.sh stage3          # Global 20M cooldown + MXFP4-CSF dense QAT + full 128x8K+512x2K eval
#   ./launch_phase2_b300.sh all             # Full Stage 1 -> Stage 2 -> Stage 3 -> Full FP64 Eval
#   ./launch_phase2_b300.sh eval_full       # Standalone full 128x8K + 512x2K FP64 eval on final artifact

MODE="${1:-all}"
OUT_DIR="${OUT_DIR:-/mnt/nvme/kimi31_sub2bit/qad_run}"
ENCODED_DIR="${ENCODED_DIR:-/mnt/nvme/kimi31_sub2bit/encoded_init}"
TEACHER_DIR="${TEACHER_DIR:-/mnt/nvme/kimi31/teacher_shards_wave1}"
SEALED_DIR="${SEALED_DIR:-/mnt/nvme/kimi31/sealed_teacher_logits}"
MODEL_DIR="${MODEL_DIR:-/mnt/nvme/models/Kimi-K3.1-Pro}"
CONTAINER_NAME="${CONTAINER_NAME:-qec-trainer-kimi31-p2}"

mkdir -p "${OUT_DIR}"

if [[ "${MODE}" == "canary_ptq" ]]; then
  CMD="torchrun --nproc_per_node=8 --master_port=29701 /mnt/nvme/kimi31_sub2bit/scripts/eval_kimi31_fp64_b300.py \
    --model-dir ${MODEL_DIR} \
    --encoded-dir ${ENCODED_DIR} \
    --sealed-dir ${SEALED_DIR} \
    --suite canary \
    --out-json ${OUT_DIR}/eval_canary_post_ptq.json"
  LOG="${OUT_DIR}/eval_canary_post_ptq.log"
elif [[ "${MODE}" == "eval_full" ]]; then
  EXTRA_DELTA=""
  if [[ -n "${DELTA_CKPT:-}" ]]; then
    EXTRA_DELTA="--delta-ckpt ${DELTA_CKPT}"
  fi
  EXTRA_MXFP4=""
  if [[ "${MXFP4_DENSE_STE:-0}" == "1" ]]; then
    EXTRA_MXFP4="--mxfp4-dense-ste"
  fi
  CMD="torchrun --nproc_per_node=8 --master_port=29702 /mnt/nvme/kimi31_sub2bit/scripts/eval_kimi31_fp64_b300.py \
    --model-dir ${MODEL_DIR} \
    --encoded-dir ${ENCODED_DIR} \
    ${EXTRA_DELTA} ${EXTRA_MXFP4} \
    --sealed-dir ${SEALED_DIR} \
    --suite full \
    --out-json ${OUT_JSON:-${OUT_DIR}/eval_full_128_512.json}"
  LOG="${OUT_DIR}/eval_full.log"
else
  EXTRA_ARGS="${EXTRA_ARGS:-}"
  CMD="torchrun --nproc_per_node=8 --master_port=29703 /mnt/nvme/kimi31_sub2bit/scripts/train_kimi31_e8_qad_b300.py \
    --stage ${MODE} \
    --model-dir ${MODEL_DIR} \
    --encoded-dir ${ENCODED_DIR} \
    --teacher-dir ${TEACHER_DIR} \
    --sealed-dir ${SEALED_DIR} \
    --out-dir ${OUT_DIR} \
    --domain-balance 50_50 \
    --eval-full-at-end \
    ${EXTRA_ARGS}"
  LOG="${OUT_DIR}/train_${MODE}.log"
fi

sudo docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true
sudo docker run -d --name "${CONTAINER_NAME}" \
  --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v /mnt/nvme:/mnt/nvme \
  -e PYTHONPATH=/mnt/nvme/kimi31_sub2bit/scripts \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e PYTHONUNBUFFERED=1 \
  --entrypoint bash \
  lmsysorg/sglang:dev-kimi-k31-pro \
  -lc "${CMD} 2>&1 | tee -a ${LOG}"

echo "Launched ${CONTAINER_NAME} (mode=${MODE}) -> log: ${LOG}"
