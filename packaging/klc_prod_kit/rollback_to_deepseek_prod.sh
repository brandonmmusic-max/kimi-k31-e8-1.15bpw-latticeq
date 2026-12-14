#!/usr/bin/env bash
# Roll back KLC production from Kimi-K3.1-Pro to the saved DeepSeek-V4.1-Flash configuration.
# Usage:
#   ./rollback_to_deepseek_prod.sh --dry-run
#   ./rollback_to_deepseek_prod.sh [rollback_dir]
set -euo pipefail

DRY_RUN=0
ARG_DIR=""
for arg in "$@"; do
  if [[ "$arg" == "--dry-run" ]]; then
    DRY_RUN=1
  else
    ARG_DIR="$arg"
  fi
done

export XDG_RUNTIME_DIR="/run/user/$(id -u)"
export DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$(id -u)/bus"

KIT="/home/brandonmusic/KLC_SANDBOXES/kimi31-klc-prod-kit"
SYS_DIR="/home/brandonmusic/.config/systemd/user"
BACKEND_DROPIN_DIR="${SYS_DIR}/klc-backend.service.d"
RB_DIR="${ARG_DIR:-${KIT}/rollback/latest}"

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[dry-run] $*"
  else
    "$@"
  fi
}

[[ -f "${RB_DIR}/klc-deepseek-prod.service.prev" ]] || {
  echo "[rollback-deepseek] ERROR: snapshot missing: ${RB_DIR}/klc-deepseek-prod.service.prev" >&2
  exit 1
}

echo "[rollback-deepseek] restoring from ${RB_DIR} (dry_run=${DRY_RUN})"
run_cmd systemctl --user stop klc-paddleocr-gpu.service 2>/dev/null || true
run_cmd systemctl --user stop klc-deepseek-prod.service 2>/dev/null || true
run_cmd systemctl --user disable --now klc-kimi-gateway.service 2>/dev/null || true
run_cmd rm -f "${SYS_DIR}/klc-kimi-gateway.service" "${BACKEND_DROPIN_DIR}/40-kimi31.conf"
run_cmd cp -a "${RB_DIR}/klc-deepseek-prod.service.prev" "${SYS_DIR}/klc-deepseek-prod.service"
run_cmd systemctl --user daemon-reload
run_cmd systemctl --user start klc-deepseek-prod.service
run_cmd systemctl --user restart klc-backend.service
run_cmd systemctl --user start klc-paddleocr-gpu.service
echo "[rollback-deepseek] complete."
