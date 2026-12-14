#!/usr/bin/env bash
set -euo pipefail

export HOME=/home/brandonmusic
export XDG_RUNTIME_DIR=/run/user/1000
export DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus

BASE="/media/brandonmusic/data/kimi31-e8-lil-main-20261213"
VENV_PYTHON="/media/brandonmusic/data/tier3-pr177-venv/bin/python"
CKPT="/media/brandonmusic/data/kimi31-e8-1.15bpw-snapshot"
CONF="${BASE}/kimi31-lil-main.toml"
KC="${BASE}/kc"
LOG="${BASE}/logs/export-kimi31-autotune.log"

mkdir -p "${BASE}/logs" "${BASE}/bench" "${BASE}/packages" "${BASE}/staging" "${KC}" /run/lock/klc

exec 9>/run/lock/klc/model-stack.lock
flock -n 9 || { echo "REFUSE: /run/lock/klc/model-stack.lock busy" >&2; exit 2; }

MAX_USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0,1,2,3,4 | sort -n | tail -n 1 | tr -dc '0-9')
if (( MAX_USED >= 2000 )); then
  echo "REFUSE: GPUs 0,1,2,3,4 not free (max ${MAX_USED} MiB)" >&2
  exit 2
fi

ulimit -n 65536
export TMPDIR="/tmp"
export PYTHONDONTWRITEBYTECODE=1
export CUDA_HOME=/usr/local/cuda-13.2
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset PYTORCH_CUDA_ALLOC_CONF
unset CUDA_DEVICE_MAX_CONNECTIONS
export KIMI_VRAM_DIAG=1
export KIMI_SHARD_GB202_AUTOTUNE=1
export FLARE_KERNEL_CACHE="${KC}"
export B12X_COMPILE_CACHE_DIR="${KC}/b12x"
export TRITON_CACHE_DIR="${KC}/triton"
export TORCHINDUCTOR_CACHE_DIR="${KC}/inductor"
export CUTE_DSL_CACHE_DIR="${KC}/cute_dsl"
export CUDA_CACHE_PATH="${KC}/cuda-jit"
unset B12X_SM120_CONSUMER_PDL
export FLARE_KIMI3_TP5_DMA_WIRE_MODE=i8_ring

export PYTHONPATH="${BASE}/pyext:${BASE}/hr:${BASE}/hi:${BASE}/fi/flashinfer/experimental:${BASE}/fi"

"${VENV_PYTHON}" -c "
import flare_heliopause, flashinfer, b12x, hyperflare_recipes, ignition
for m in (flare_heliopause, flashinfer, b12x, hyperflare_recipes, ignition):
    p = getattr(m, '__file__', str(m))
    assert '${BASE}' in p, f'Wrong import {m.__name__}: {p}'
    print(f'IMPORT OK: {m.__name__} -> {p}', flush=True)
"

echo "=== Kimi-K3.1-Pro E8 TP=5 upstream-main AUTOTUNE export START $(date -Is) ===" | tee "${LOG}"
nvidia-smi --query-gpu=index,name,power.limit,clocks.max.gr,clocks.max.mem,memory.used,memory.total --format=csv,noheader | tee -a "${LOG}"

cd /tmp
T0=$(date +%s)
"${VENV_PYTHON}" -u -m hyperflare_recipes.cli export \
  "${CKPT}" \
  --repo-id brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw \
  --config "${CONF}" \
  --gpus 0,1,2,3,4 \
  --max-concurrency 8 \
  --image-concurrency 4 \
  --prefill-chunk-size 3840 \
  --row-shard-prefill \
  --speculative-method dflash2 \
  --speculative-token-capacity 64 \
  --speculative-graph-budget 17 \
  --draft-body-quantization mxfp8 \
  --autotune-effort default \
  --verbose \
  2>&1 | tee -a "${LOG}"
ERC=${PIPESTATUS[0]}
ELAPSED=$(( $(date +%s) - T0 ))
echo "=== Kimi-K3.1-Pro E8 TP=5 upstream-main AUTOTUNE export END $(date -Is) RC=${ERC} ELAPSED=${ELAPSED}s ===" | tee -a "${LOG}"
(( ERC == 0 )) || exit "${ERC}"

ENTRY=$(grep -a -o 'Exported cache entry: .*' "${LOG}" | tail -n 1 | sed 's/Exported cache entry: //')
PKG="${ENTRY}"
[[ -d "${ENTRY}" ]] && PKG="${ENTRY}/model.safetensors"
echo "${PKG}" > "${BASE}/pkg_path.txt"
echo "KIMI31_LIL_MAIN_AUTOTUNE_PKG=${PKG}" | tee -a "${LOG}"
