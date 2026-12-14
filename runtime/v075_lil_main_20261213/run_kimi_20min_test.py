#!/usr/bin/env python3
"""20-minute hard-bounded TP=5 Kimi-K3.1-Pro E8 1.15bpw Forge Bot Fast-Tune trial.

Safety invariants:
1. ZERO writes to /media/brandonmusic/lawdawg/kimi31-* or /media/brandonmusic/data/kimi31-e8-1.15bpw-snapshot.
2. Uses isolated fi-fasttune via PYTHONPATH and isolated caches in /media/brandonmusic/data/kimi31-forge-trial.
3. Enforces a strict 1200s (20-minute) wall-clock deadline from export start.
4. Unconditionally restores klc-deepseek-prod.service (waiting for :8000/v1/models HTTP 200)
   and klc-paddleocr-gpu.service in finally:.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import select
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
import urllib.request

KIMI_TRIAL = Path("/media/brandonmusic/data/kimi31-forge-trial")
KIMI_VENV_BIN = Path("/media/brandonmusic/lawdawg/kimi31-tp5-e8-dev/.venv/bin")
CKPT_DIR = Path("/media/brandonmusic/data/kimi31-e8-1.15bpw-snapshot")
CONFIG_PATH = KIMI_TRIAL / "flare_kimi_trial.toml"
LOGS_DIR = KIMI_TRIAL / "logs"
DB_PATH = Path(
    "/home/brandonmusic/KLC_SANDBOXES/antigravity-20261120/home/.gemini/antigravity-cli"
    "/scratch/flare-fasttune/data/kernel_efficiency_db.json"
)
DEADLINE_S = 1200.0  # Strict 20-minute owner limit


def systemctl_user(*args: str, check: bool = False) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    uid = os.getuid()
    env["XDG_RUNTIME_DIR"] = f"/run/user/{uid}"
    env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path=/run/user/{uid}/bus"
    return subprocess.run(["systemctl", "--user", *args], env=env, capture_output=True, text=True, check=check)


def wait_gpus_clear(timeout_s: float = 45.0) -> list[int]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        mems = [int(x.strip()) for x in out.splitlines() if x.strip()]
        if mems and all(m < 1000 for m in mems):
            return mems
        time.sleep(1.0)
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return [int(x.strip()) for x in out.splitlines() if x.strip()]


def wait_prod_ready(timeout_s: float = 300.0) -> tuple[bool, float, str]:
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3.0) as resp:
                if resp.status == 200:
                    body = resp.read().decode("utf-8", errors="replace")
                    return True, round(time.monotonic() - t0, 2), body[:240]
        except Exception as exc:
            last_err = str(exc)
        time.sleep(2.0)
    return False, round(time.monotonic() - t0, 2), last_err


def parse_ledger(prep_dir: Path) -> dict:
    dbs = sorted(prep_dir.glob("*.sqlite3"))
    if not dbs:
        return {}
    tot = {"queries": 0, "total_s": 0.0, "compile_s": 0.0, "prepare_s": 0.0, "measure_s": 0.0, "measured_candidates": 0}
    by_comp: dict[str, dict] = {}
    for dbp in dbs:
        try:
            con = sqlite3.connect(f"file:{dbp}?mode=ro&immutable=1", uri=True)
            rows = con.execute("SELECT payload FROM ledger_v1").fetchall()
            con.close()
        except Exception:
            continue
        for (raw,) in rows:
            obj = json.loads(raw)
            comp = obj.get("component_id", "unknown")
            ps = obj.get("phase_seconds", {})
            cov = obj.get("coverage", {})
            c_d = by_comp.setdefault(
                comp, {"queries": 0, "total_s": 0.0, "compile_s": 0.0, "prepare_s": 0.0, "measure_s": 0.0, "measured_candidates": 0}
            )
            for d in (tot, c_d):
                d["queries"] += 1
                d["total_s"] += float(obj.get("seconds") or 0.0)
                d["compile_s"] += float(ps.get("compile") or 0.0)
                d["prepare_s"] += float(ps.get("prepare") or 0.0)
                d["measure_s"] += float(ps.get("measure") or 0.0)
                d["measured_candidates"] += int(cov.get("measured_count") or 0)
    return {
        "db_files": [str(p) for p in dbs],
        "total": {k: round(v, 3) if isinstance(v, float) else v for k, v in tot.items()},
        "by_component": {
            k: {ik: round(iv, 3) if isinstance(iv, float) else iv for ik, iv in v.items()}
            for k, v in sorted(by_comp.items(), key=lambda x: -x[1]["total_s"])
        },
    }


def make_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env["PYTHONPATH"] = str(KIMI_TRIAL / "fi-fasttune")
    env["XDG_CACHE_HOME"] = str(KIMI_TRIAL / "xdg_cache")
    env["XDG_CONFIG_HOME"] = str(KIMI_TRIAL / "xdg_config")
    env["B12X_COMPILE_CACHE_DIR"] = str(KIMI_TRIAL / "xdg_cache" / "b12x" / "compile")
    env["TRITON_CACHE_DIR"] = str(KIMI_TRIAL / "xdg_cache" / "triton")
    env["HF_HUB_CACHE"] = "/home/brandonmusic/.cache/huggingface/hub"
    env["HF_TOKEN_PATH"] = "/home/brandonmusic/.cache/huggingface/token"
    env["PYTHONUNBUFFERED"] = "1"
    env["B12X_FASTTUNE_SILICON_CACHE"] = "1"
    env["B12X_FASTTUNE_TOPK"] = "8"
    env["B12X_FASTTUNE_KERNEL_DB"] = str(DB_PATH)
    env["B12X_FASTTUNE_PRIOR_DIRS"] = "/home/brandonmusic/.cache/b12x/compile/preparation"
    return env


def main() -> int:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    # Clean disposable caches for a 100% cold Kimi TP=5 Forge Bot test
    for sub in ("kernel_cache", "core_cache", "export_staging", "xdg_cache", "xdg_config"):
        p = KIMI_TRIAL / sub
        if p.exists():
            shutil.rmtree(p)
        p.mkdir(parents=True, exist_ok=True)

    env = make_env()
    # Quick CPU import sanity check before stopping production
    chk = subprocess.run(
        [str(KIMI_VENV_BIN / "python"), "-c", "import b12x, b12x.preparation._fasttune as f; print(b12x.__file__, f.configured_topk())"],
        env={**env, "CUDA_VISIBLE_DEVICES": ""},
        capture_output=True,
        text=True,
    )
    print("PRE-STOP IMPORT CHECK:", chk.returncode, chk.stdout.strip(), chk.stderr.strip(), flush=True)
    if chk.returncode != 0 or str(KIMI_TRIAL / "fi-fasttune") not in chk.stdout:
        print("ABORTING BEFORE STOPPING PROD: isolated fi-fasttune did not override b12x!", file=sys.stderr)
        return 2

    cmd = [
        str(KIMI_VENV_BIN / "ignition"),
        "export",
        str(CKPT_DIR),
        "--config",
        str(CONFIG_PATH),
        "--gpus",
        "0-4",
        "--max-concurrency",
        "8",
        "--prefill-chunk-size",
        "3840",
        "--speculative-method",
        "dflash2",
        "--mtp-draft-tokens",
        "7",
        "--speculative-token-capacity",
        "64",
        "--speculative-graph-budget",
        "17",
        "--image-concurrency",
        "4",
        "--draft-body-quantization",
        "mxfp8",
        "--row-shard-prefill",
        "--autotune-effort",
        "default",
        "--verbose",
    ]

    log_path = LOGS_DIR / "export_kimi_fasttune.log"
    milestones: list[str] = []
    timed_out = False
    rc = -1
    export_elapsed_s = 0.0
    mems_after_stop: list[int] = []
    prod_restored = False
    prod_restore_s = 0.0
    prod_ready_detail = ""
    t_window0 = time.monotonic()

    try:
        print("[window] Stopping klc-paddleocr-gpu.service and klc-deepseek-prod.service...", flush=True)
        systemctl_user("stop", "klc-paddleocr-gpu.service")
        systemctl_user("stop", "klc-deepseek-prod.service")
        mems_after_stop = wait_gpus_clear(45.0)
        print(f"[window] GPUs after stop (MiB): {mems_after_stop}", flush=True)
        if any(m >= 1000 for m in mems_after_stop):
            raise RuntimeError(f"GPUs did not clear after stopping prod: {mems_after_stop}")

        t0 = time.monotonic()
        with log_path.open("w", encoding="utf-8") as fh:
            fh.write(f"# CMD: {' '.join(cmd)}\n")
            fh.write(f"# STARTED: {time.strftime('%Y-%m-%dT%H:%M:%S%z')} DEADLINE_S={DEADLINE_S}\n")
            fh.flush()
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
            assert proc.stdout is not None
            fd = proc.stdout.fileno()
            os.set_blocking(fd, False)
            buf = ""
            while True:
                elapsed = time.monotonic() - t0
                if elapsed >= DEADLINE_S:
                    timed_out = True
                    msg = f"[+{elapsed:8.2f}s] [DEADLINE] Hit 20-minute hard limit ({DEADLINE_S:.0f}s); stopping TP=5 export cleanly."
                    fh.write(msg + "\n")
                    fh.flush()
                    milestones.append(msg)
                    print(msg, flush=True)
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait(timeout=10)
                    rc = proc.returncode
                    break

                rlist, _, _ = select.select([fd], [], [], min(1.0, max(0.05, DEADLINE_S - elapsed)))
                if rlist:
                    try:
                        chunk = os.read(fd, 65536).decode("utf-8", errors="replace")
                    except BlockingIOError:
                        chunk = ""
                    if chunk:
                        buf += chunk
                        while "\n" in buf:
                            raw_line, buf = buf.split("\n", 1)
                            line = raw_line.rstrip("\r")
                            dt = time.monotonic() - t0
                            fh.write(f"[+{dt:8.2f}s] {line}\n")
                            if any(
                                tag in line
                                for tag in (
                                    "[ STARTED  ]",
                                    "[    OK    ]",
                                    "[  FAILED  ]",
                                    "b12x ready ",
                                    "Exported cache entry:",
                                    "error:",
                                )
                            ):
                                milestones.append(f"[+{dt:8.2f}s] {line}")
                        fh.flush()
                    elif proc.poll() is not None:
                        if buf.strip():
                            dt = time.monotonic() - t0
                            fh.write(f"[+{dt:8.2f}s] {buf.strip()}\n")
                            fh.flush()
                        rc = proc.wait()
                        break
                elif proc.poll() is not None:
                    rc = proc.wait()
                    break
            export_elapsed_s = time.monotonic() - t0
            fh.write(f"# FINISHED: {time.strftime('%Y-%m-%dT%H:%M:%S%z')} rc={rc} timed_out={timed_out} elapsed_s={export_elapsed_s:.3f}\n")
    finally:
        # Unconditionally ensure GPUs are clear and restart production FIRST, then OCR
        print("[restore] Waiting for GPUs to clear before restarting production...", flush=True)
        mems_before_restore = wait_gpus_clear(20.0)
        print(f"[restore] GPUs before prod start (MiB): {mems_before_restore}", flush=True)
        print("[restore] Starting klc-deepseek-prod.service...", flush=True)
        systemctl_user("start", "klc-deepseek-prod.service")
        prod_restored, prod_restore_s, prod_ready_detail = wait_prod_ready(300.0)
        print(f"[restore] Prod ready={prod_restored} in {prod_restore_s}s ({prod_ready_detail[:120]})", flush=True)
        print("[restore] Starting klc-paddleocr-gpu.service...", flush=True)
        systemctl_user("start", "klc-paddleocr-gpu.service")

    ledger = parse_ledger(KIMI_TRIAL / "kernel_cache" / "b12x" / "preparation")
    sel_jsons = sorted((KIMI_TRIAL / "kernel_cache" / "b12x" / "preparation").glob("*.json"))
    sel_records = 0
    sel_identity = None
    if sel_jsons:
        try:
            d = json.loads(sel_jsons[0].read_text())
            sel_records = len(d.get("records", {}))
            sel_identity = d.get("identity")
        except Exception:
            pass

    result = {
        "checkpoint": str(CKPT_DIR),
        "deadline_s": DEADLINE_S,
        "timed_out": timed_out,
        "returncode": rc,
        "export_elapsed_s": round(export_elapsed_s, 3),
        "export_elapsed_min": round(export_elapsed_s / 60.0, 2),
        "total_window_s": round(time.monotonic() - t_window0, 2),
        "mems_after_stop_mib": mems_after_stop,
        "prod_restored": prod_restored,
        "prod_restore_s": prod_restore_s,
        "prod_ready_detail": prod_ready_detail,
        "selection_cache_records": sel_records,
        "selection_cache_identity": sel_identity,
        "ledger_breakdown": ledger,
        "milestones": milestones,
    }
    out_json = KIMI_TRIAL / "kimi_fasttune_results.json"
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("KIMI RESULTS WRITTEN:", out_json, flush=True)
    print(json.dumps({k: v for k, v in result.items() if k != "milestones"}, indent=2), flush=True)
    return 0 if prod_restored else 1


if __name__ == "__main__":
    raise SystemExit(main())
