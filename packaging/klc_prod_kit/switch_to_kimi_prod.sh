#!/usr/bin/env bash
# Cut over KLC production to signed Kimi-K3.1-Pro-E8-1.15bpw (Flare v0.7.1 + compatibility gateway).
# Usage:
#   ./switch_to_kimi_prod.sh --dry-run   # preview actions without touching live units
#   ./switch_to_kimi_prod.sh             # snapshot current DeepSeek prod config and switch to Kimi
set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus"

KIT="/home/brandonmusic/KLC_SANDBOXES/kimi31-klc-prod-kit"
SYS_DIR="/home/brandonmusic/.config/systemd/user"
BACKEND_DROPIN_DIR="${SYS_DIR}/klc-backend.service.d"
STAMP="$(date +%Y%m%dT%H%M%S)"
RB_DIR="${KIT}/rollback/${STAMP}"

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

echo "[switch-kimi] kit=${KIT} dry_run=${DRY_RUN} rollback_snapshot=${RB_DIR}"

# 1. Verify required artifacts exist before making any changes.
for f in \
  "${KIT}/flare-kimi-prod-start.sh" \
  "${KIT}/flare-kimi-prod.args" \
  "${KIT}/kimi_prod_gateway.py" \
  "${KIT}/systemd/klc-deepseek-prod.service.kimi" \
  "${KIT}/systemd/klc-kimi-gateway.service" \
  "${KIT}/systemd/klc-backend-40-kimi31.conf" \
  "/media/brandonmusic/lawdawg/kimi31-flare-signed/gb202-tp5-202612090047/model.safetensors" \
  "/home/brandonmusic/.local/bin/flare"; do
  [[ -e "$f" ]] || { echo "[switch-kimi] ERROR: missing required file: $f" >&2; exit 1; }
done

# 2. Snapshot current DeepSeek production unit and backend drop-ins for 1-command rollback.
run_cmd mkdir -p "${RB_DIR}"
if [[ -f "${SYS_DIR}/klc-deepseek-prod.service" ]]; then
  run_cmd cp -a "${SYS_DIR}/klc-deepseek-prod.service" "${RB_DIR}/klc-deepseek-prod.service.prev"
fi
if [[ -f "${BACKEND_DROPIN_DIR}/40-kimi31.conf" ]]; then
  run_cmd cp -a "${BACKEND_DROPIN_DIR}/40-kimi31.conf" "${RB_DIR}/40-kimi31.conf.prev"
fi
if [[ "$DRY_RUN" -eq 0 ]]; then
  ln -sfn "${RB_DIR}" "${KIT}/rollback/latest"
fi

# 3. Stop any active benchmark Flare server or previous model server + clear temporary owner hold.
run_cmd systemctl --user stop kimi31-1m-needle-server.service 2>/dev/null || true
run_cmd systemctl --user stop klc-paddleocr-gpu.service 2>/dev/null || true
run_cmd systemctl --user stop klc-deepseek-prod.service 2>/dev/null || true
run_cmd rm -f /run/user/1000/klc-deepseek-hold /run/user/1000/systemd/user.control/klc-deepseek-prod.service.d/90-owner-hold.conf

# 4. Install Kimi systemd units and backend profile drop-in.
run_cmd cp -a "${KIT}/systemd/klc-deepseek-prod.service.kimi" "${SYS_DIR}/klc-deepseek-prod.service"
run_cmd cp -a "${KIT}/systemd/klc-kimi-gateway.service" "${SYS_DIR}/klc-kimi-gateway.service"
run_cmd cp -a "${KIT}/systemd/klc-backend-40-kimi31.conf" "${BACKEND_DROPIN_DIR}/40-kimi31.conf"
run_cmd systemctl --user daemon-reload
run_cmd systemctl --user enable klc-kimi-gateway.service

# 5. Start Flare Kimi (:8009) + Compatibility Gateway (:8000) and wait for readiness.
run_cmd systemctl --user start klc-kimi-gateway.service
run_cmd systemctl --user start klc-deepseek-prod.service

if [[ "$DRY_RUN" -eq 0 ]]; then
  echo "[switch-kimi] waiting up to 180s for http://127.0.0.1:8000/v1/models (Kimi-K3.1-Pro + klc-v4.1-flash)..."
  ready=0
  for _ in $(seq 1 90); do
    if curl -sf http://127.0.0.1:8000/v1/models | grep -q '"Kimi-K3.1-Pro"'; then
      ready=1
      break
    fi
    sleep 2
  done
  if [[ "$ready" -ne 1 ]]; then
    echo "[switch-kimi] ERROR: Kimi did not become ready on :8000 within 180s; inspect journalctl --user -u klc-deepseek-prod.service" >&2
    exit 1
  fi
fi

# 6. Restart klc-backend.service (now using BACKEND_PROFILE=kimi-k3.1-pro) and PaddleOCR on GPU 3.
run_cmd systemctl --user restart klc-backend.service
run_cmd systemctl --user start klc-paddleocr-gpu.service

if [[ "$DRY_RUN" -eq 0 ]]; then
  echo "[switch-kimi] verifying klc-backend :8810/health..."
  curl -sf http://127.0.0.1:8810/health && echo ""
  echo "[switch-kimi] SUCCESS: KLC production is now serving Kimi-K3.1-Pro-E8-1.15bpw."
else
  echo "[switch-kimi] dry-run complete (no changes applied)."
fi
