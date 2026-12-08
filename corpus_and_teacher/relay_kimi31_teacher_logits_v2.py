#!/usr/bin/env python3
"""Double-buffered, multi-stream SSH -> Hugging Face rolling relay.

Streams finalized atomic .safetensors teacher logit files from the B300 VM
through two alternating 10 GiB local staging slots in
/media/brandonmusic/lawdawg/kimi31_teacher_relay_stage/ (strictly <= 25 GiB
peak staging, zero /media/brandonmusic/data usage, zero tokens on B300) to
brandonmusic/Kimi-K3.1-Pro-Teacher-Logits (public, private=False) using the
home machine's OAuth login and HF_XET_HIGH_PERFORMANCE=1.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

from huggingface_hub import HfApi

REPO_ID = "brandonmusic/Kimi-K3.1-Pro-Teacher-Logits"
REPO_TYPE = "dataset"
SSH_KEY = "/home/brandonmusic/.ssh/nebius_ed25519"
B300_HOST = "brandonmusic@89.124.37.54"
REMOTE_ROOT = "/mnt/nvme/kimi31/sealed_teacher_logits"

RELAY_DIR = Path("/media/brandonmusic/lawdawg/kimi31_teacher_relay")
STAGE_DIR = Path("/media/brandonmusic/lawdawg/kimi31_teacher_relay_stage")
LOG_PATH = RELAY_DIR / "relay.log"
STATE_PATH = RELAY_DIR / "state.json"

# Double-buffered 10 GiB slots => <= 20.0 GiB simultaneous staging (strictly <= 25 GiB).
SLOT_BATCH_8K = 2        # 2 * 5.00 GiB = 10.00 GiB
SLOT_BATCH_2K = 8        # 8 * 1.25 GiB = 10.00 GiB
MAX_STAGE_BYTES = 25 * (1024 ** 3)
MIN_FREE_BYTES = 50 * (1024 ** 3)

# Multi-stream chunked SSH pull parameters (staggered to stay under sshd MaxStartups).
CHUNKS_8K = 6            # 2 files * 6 chunks = 12 streams
CHUNKS_2K = 2            # 8 files * 2 chunks = 16 tasks across 12 workers
PULL_WORKERS = 12
START_STAGGER_S = 0.20
MIN_COMMIT_INTERVAL_S = 32.0

TARGET_8K = 128
TARGET_2K = 512
TARGET_TOTAL = TARGET_8K + TARGET_2K

_LOG_LOCK = threading.Lock()
_SSH_STAGGER_LOCK = threading.Lock()
_LAST_SSH_START = 0.0

_REMOTE_SLICE_PY = (
    "import os,sys;"
    "p,off,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);"
    "fd=os.open(p,os.O_RDONLY);"
    "out=sys.stdout.buffer;"
    "rem=n;"
    "pos=off;"
    "bs=4194304\n"
    "while rem>0:\n"
    " b=os.pread(fd,min(bs,rem),pos)\n"
    " if not b: break\n"
    " out.write(b);pos+=len(b);rem-=len(b)\n"
    "out.flush();os.close(fd)"
)


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    with _LOG_LOCK:
        print(line, flush=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def _stagger_ssh() -> None:
    global _LAST_SSH_START
    with _SSH_STAGGER_LOCK:
        now = time.monotonic()
        wait = _LAST_SSH_START + START_STAGGER_S - now
        if wait > 0:
            time.sleep(wait)
        _LAST_SSH_START = time.monotonic()


def ssh_cmd(remote_cmd: str, *, stdin_text: str | None = None, timeout: int = 60) -> str:
    cmd = [
        "ssh",
        "-i", SSH_KEY,
        "-o", "StrictHostKeyChecking=no",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        B300_HOST,
        remote_cmd,
    ]
    res = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, timeout=timeout, check=True)
    return res.stdout


def list_remote_finalized() -> tuple[dict[str, dict], set[str]]:
    py = f"""
import glob, json, os
root = {REMOTE_ROOT!r}
items = {{}}
for p in sorted(glob.glob(os.path.join(root, '.done', '*.json'))):
    try:
        with open(p, 'r', encoding='utf-8') as f:
            d = json.load(f)
        if d.get('error') is not None or not d.get('finite_ok'):
            continue
        op = d.get('out_path', '')
        if not op.startswith(root + '/') or not os.path.isfile(op):
            continue
        rel = op[len(root) + 1:]
        if not rel.endswith('.safetensors'):
            continue
        items[rel] = {{'bytes': int(d['bytes']), 'sha256': d['sha256'], 'seq_id': d['seq_id']}}
    except Exception:
        pass
manifests = [m for m in ('windows-8192.json', 'cuts-2048.json') if os.path.isfile(os.path.join(root, m))]
print(json.dumps({{'items': items, 'manifests': manifests}}))
"""
    out = ssh_cmd("python3 -", stdin_text=py, timeout=60)
    data = json.loads(out)
    return data["items"], set(data["manifests"])


def list_hf_uploaded(api: HfApi) -> dict[str, tuple[int, str | None]]:
    uploaded: dict[str, tuple[int, str | None]] = {}
    for entry in api.list_repo_tree(REPO_ID, repo_type=REPO_TYPE, recursive=True):
        if getattr(entry, "size", None) is not None:
            lfs = getattr(entry, "lfs", None)
            sha = getattr(lfs, "sha256", None) if lfs is not None else None
            uploaded[entry.path] = (int(entry.size), sha)
    return uploaded


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def dir_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    total = 0
    for p in root.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def clear_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)


def _pull_chunk(remote_path: str, local_part: Path, offset: int, length: int) -> int:
    for attempt in range(1, 5):
        _stagger_ssh()
        cmd = [
            "ssh",
            "-i", SSH_KEY,
            "-c", "aes128-gcm@openssh.com",
            "-o", "Compression=no",
            "-o", "StrictHostKeyChecking=no",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=20",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4",
            B300_HOST,
            "python3", "-", remote_path, str(offset), str(length),
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
        try:
            proc.stdin.write(_REMOTE_SLICE_PY.encode("utf-8"))
            proc.stdin.close()
        except BrokenPipeError:
            pass
        fd = os.open(str(local_part), os.O_WRONLY)
        written = 0
        pos = offset
        try:
            while True:
                buf = proc.stdout.read(2 * 1024 * 1024)
                if not buf:
                    break
                view = memoryview(buf)
                while view:
                    n = os.pwrite(fd, view, pos)
                    pos += n
                    written += n
                    view = view[n:]
        finally:
            os.close(fd)
        rc = proc.wait(timeout=600)
        err = proc.stderr.read().decode("utf-8", errors="replace").strip()
        if rc == 0 and written == length:
            return written
        log(f"Chunk retry {attempt}/4 for {Path(remote_path).name}@{offset}+{length}: rc={rc}, got={written}, err={err[:160]}")
        time.sleep(2 * attempt)
    raise RuntimeError(f"Failed chunk {remote_path}@{offset}+{length} after 4 attempts")


def pull_batch_multistream(
    slot_dir: Path,
    batch: list[str],
    remote_items: dict[str, dict],
) -> tuple[int, float]:
    """Pull all files in `batch` into `slot_dir` via chunked multi-stream SSH and verify SHA-256."""
    clear_dir(slot_dir)
    incoming_bytes = sum(int(remote_items[r]["bytes"]) for r in batch)

    # Enforce strict <= 25 GiB staging cap and >= 50 GiB free space on lawdawg.
    free = shutil.disk_usage(STAGE_DIR).free
    if free < MIN_FREE_BYTES:
        raise RuntimeError(f"lawdawg free space {free / 1024**3:.1f} GiB < {MIN_FREE_BYTES / 1024**3:.1f} GiB")
    current_staged = dir_bytes(STAGE_DIR)
    if current_staged + incoming_bytes > MAX_STAGE_BYTES:
        raise RuntimeError(
            f"Staging cap exceeded: current={current_staged / 1024**3:.2f} GiB + "
            f"incoming={incoming_bytes / 1024**3:.2f} GiB > {MAX_STAGE_BYTES / 1024**3:.2f} GiB"
        )

    t0 = time.time()
    tasks: list[tuple[str, Path, int, int]] = []
    part_map: list[tuple[str, Path, Path, int, str]] = []
    for rel in batch:
        meta = remote_items[rel]
        size = int(meta["bytes"])
        sha = meta["sha256"]
        dst = slot_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_suffix(dst.suffix + ".part")
        with part.open("wb") as f:
            f.truncate(size)
        part_map.append((rel, part, dst, size, sha))
        n_chunks = CHUNKS_8K if rel.startswith("windows-8192/") else CHUNKS_2K
        chunk_sz = (size + n_chunks - 1) // n_chunks
        remote_p = f"{REMOTE_ROOT}/{rel}"
        for i in range(n_chunks):
            off = i * chunk_sz
            length = min(chunk_sz, size - off)
            if length > 0:
                tasks.append((remote_p, part, off, length))

    with ThreadPoolExecutor(max_workers=PULL_WORKERS) as ex:
        futs = [ex.submit(_pull_chunk, rp, lp, off, ln) for rp, lp, off, ln in tasks]
        for fut in as_completed(futs):
            fut.result()

    # Parallel SHA-256 verification across files in the batch before atomic rename.
    def _verify_one(entry: tuple[str, Path, Path, int, str]) -> int:
        rel, part, dst, size, expected_sha = entry
        actual_sz = part.stat().st_size
        if actual_sz != size:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{rel}: size mismatch {actual_sz} != {size}")
        actual_sha = sha256_file(part)
        if actual_sha != expected_sha:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"{rel}: sha256 mismatch {actual_sha} != {expected_sha}")
        os.replace(part, dst)
        return actual_sz

    with ThreadPoolExecutor(max_workers=min(len(part_map), 8)) as ex:
        verified_bytes = sum(ex.map(_verify_one, part_map))

    return verified_bytes, time.time() - t0


def scp_small_file(slot_dir: Path, rel_path: str) -> None:
    dst = slot_dir / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "scp",
        "-i", SSH_KEY,
        "-o", "StrictHostKeyChecking=no",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        f"{B300_HOST}:{REMOTE_ROOT}/{rel_path}",
        str(dst),
    ]
    subprocess.run(cmd, check=True, timeout=120)


def write_state(payload: dict) -> None:
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, STATE_PATH)


def main() -> int:
    RELAY_DIR.mkdir(parents=True, exist_ok=True)
    clear_dir(STAGE_DIR)
    slots = [STAGE_DIR / "slot_0", STAGE_DIR / "slot_1"]
    for s in slots:
        s.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    api.create_repo(REPO_ID, repo_type=REPO_TYPE, private=False, exist_ok=True)
    info = api.repo_info(REPO_ID, repo_type=REPO_TYPE)
    if info.private:
        api.update_repo_settings(REPO_ID, repo_type=REPO_TYPE, private=False)
        info = api.repo_info(REPO_ID, repo_type=REPO_TYPE)
    log(
        f"Started v2 double-buffered multi-stream relay -> {REPO_ID} "
        f"(private={info.private}, workers={PULL_WORKERS}, 8k_batch={SLOT_BATCH_8K}, 2k_batch={SLOT_BATCH_2K})"
    )

    t_start = time.time()
    last_commit_ts = 0.0
    batch_num = 0
    total_bytes_uploaded = 0
    in_flight_files: set[str] = set()
    upload_executor = ThreadPoolExecutor(max_workers=1)
    pending_upload: tuple[Future, int, list[str], Path] | None = None
    slot_idx = 0

    def _upload_and_verify(bnum: int, slot_dir: Path, batch: list[str], remote_items: dict[str, dict], nbytes: int) -> tuple[int, float, dict[str, tuple[int, str | None]]]:
        nonlocal last_commit_ts
        wait = last_commit_ts + MIN_COMMIT_INTERVAL_S - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        t_u = time.time()
        commit_msg = f"Add teacher logits batch {bnum} ({len(batch)} files, {nbytes / 1024**3:.2f} GiB)"
        for attempt in range(1, 5):
            try:
                api.upload_folder(
                    folder_path=str(slot_dir),
                    repo_id=REPO_ID,
                    repo_type=REPO_TYPE,
                    commit_message=commit_msg,
                )
                last_commit_ts = time.monotonic()
                break
            except Exception as exc:
                msg = str(exc)
                low = msg.lower()
                if any(k in low for k in ("credit", "billing", "quota", "storage limit", "402", "payment")):
                    (RELAY_DIR / "BLOCKED.json").write_text(
                        json.dumps({"blocked": True, "reason": msg, "batch": bnum, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    raise RuntimeError(f"HF_BILLING_OR_QUOTA_BLOCKED: {msg}") from exc
                log(f"Batch {bnum} upload retry {attempt}/4 ({type(exc).__name__}: {msg[:200]})")
                time.sleep(15 * attempt)
        else:
            raise RuntimeError(f"Batch {bnum} failed upload after 4 attempts")

        dt_u = time.time() - t_u
        hf_after = list_hf_uploaded(api)
        missing = []
        for rel in batch:
            meta = remote_items[rel]
            hf_e = hf_after.get(rel)
            if hf_e is None or hf_e[0] != meta["bytes"] or (hf_e[1] is not None and hf_e[1] != meta["sha256"]):
                missing.append((rel, hf_e, meta["bytes"], meta["sha256"]))
        if missing:
            raise RuntimeError(f"Batch {bnum} HF verification failed: {missing[:2]}")
        clear_dir(slot_dir)
        return nbytes, dt_u, hf_after

    try:
        remote_items, remote_manifests = list_remote_finalized()
        hf_files = list_hf_uploaded(api)
        log(f"Initial inventory: remote={len(remote_items)}/640, manifests={sorted(remote_manifests)}, hf_present={len(hf_files)}")

        while True:
            # Refresh inventory if remote isn't complete yet.
            if len(remote_items) < TARGET_TOTAL or len(remote_manifests) < 2:
                remote_items, remote_manifests = list_remote_finalized()

            verified_remote = {
                rel: meta
                for rel, meta in remote_items.items()
                if (hf_e := hf_files.get(rel)) is not None
                and hf_e[0] == meta["bytes"]
                and (hf_e[1] is None or hf_e[1] == meta["sha256"])
            }
            done_8k = sum(1 for k in verified_remote if k.startswith("windows-8192/"))
            done_2k = sum(1 for k in verified_remote if k.startswith("cuts-2048/"))
            write_state({
                "repo_id": REPO_ID,
                "private": info.private,
                "relay_version": "v2_double_buffered_12stream",
                "verified_8k": done_8k,
                "verified_2k": done_2k,
                "verified_total": len(verified_remote),
                "remote_finalized_total": len(remote_items),
                "remote_manifests": sorted(remote_manifests),
                "hf_manifests": sorted(m for m in ("windows-8192.json", "cuts-2048.json") if m in hf_files),
                "batches_completed": batch_num,
                "bytes_uploaded_this_run": total_bytes_uploaded,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })

            pending_8k = sorted(
                rel for rel in remote_items
                if rel.startswith("windows-8192/") and rel not in verified_remote and rel not in in_flight_files
            )
            pending_2k = sorted(
                rel for rel in remote_items
                if rel.startswith("cuts-2048/") and rel not in verified_remote and rel not in in_flight_files
            )

            batch: list[str] = []
            if pending_8k:
                batch = pending_8k[:SLOT_BATCH_8K]
            elif pending_2k:
                batch = pending_2k[:SLOT_BATCH_2K]

            if not batch:
                # Drain any in-flight upload first.
                if pending_upload is not None:
                    fut, prev_bnum, prev_batch, _ = pending_upload
                    up_bytes, dt_u, hf_files = fut.result()
                    total_bytes_uploaded += up_bytes
                    in_flight_files.difference_update(prev_batch)
                    pending_upload = None
                    log(
                        f"Batch {prev_bnum}: VERIFIED on HF & deleted local stage! "
                        f"upload={dt_u:.1f}s ({up_bytes / dt_u / 1e6:.1f} MB/s), hf_files={len(hf_files)}"
                    )
                    continue

                # Re-verify full HF tree before manifests + completion.
                hf_files = list_hf_uploaded(api)
                verified_remote = {
                    rel: meta
                    for rel, meta in remote_items.items()
                    if (hf_e := hf_files.get(rel)) is not None
                    and hf_e[0] == meta["bytes"]
                    and (hf_e[1] is None or hf_e[1] == meta["sha256"])
                }
                done_8k = sum(1 for k in verified_remote if k.startswith("windows-8192/"))
                done_2k = sum(1 for k in verified_remote if k.startswith("cuts-2048/"))
                pending_manifests = sorted(m for m in remote_manifests if m not in hf_files)
                if done_8k >= TARGET_8K and done_2k >= TARGET_2K and pending_manifests:
                    m_slot = slots[0]
                    clear_dir(m_slot)
                    for m in pending_manifests:
                        scp_small_file(m_slot, m)
                    api.upload_folder(
                        folder_path=str(m_slot),
                        repo_id=REPO_ID,
                        repo_type=REPO_TYPE,
                        commit_message=f"Add sealed manifests ({', '.join(pending_manifests)})",
                    )
                    clear_dir(m_slot)
                    hf_files = list_hf_uploaded(api)
                    log(f"Uploaded & verified manifests: {pending_manifests}")
                    continue

                if done_8k >= TARGET_8K and done_2k >= TARGET_2K and {"windows-8192.json", "cuts-2048.json"} <= set(hf_files):
                    clear_dir(STAGE_DIR)
                    log(
                        f"ALL {done_8k}/128 8K + {done_2k}/512 2K + BOTH MANIFESTS VERIFIED ON HF! "
                        f"Elapsed {(time.time() - t_start)/60:.1f} min."
                    )
                    (RELAY_DIR / "COMPLETE.json").write_text(
                        json.dumps({
                            "status": "complete",
                            "repo_id": REPO_ID,
                            "private": info.private,
                            "verified_8k": done_8k,
                            "verified_2k": done_2k,
                            "manifests": ["windows-8192.json", "cuts-2048.json"],
                            "elapsed_s": round(time.time() - t_start, 2),
                        }, indent=2) + "\n",
                        encoding="utf-8",
                    )
                    return 0

                time.sleep(10)
                continue

            # Pick the free staging slot; if the other slot's upload is still running, let it keep
            # running while we pull into THIS slot (peak <= 20 GiB). If THIS slot is still busy
            # (only possible if we somehow looped), wait for it first.
            cur_slot = slots[slot_idx]
            slot_idx ^= 1
            batch_num += 1
            expected_gib = sum(remote_items[r]["bytes"] for r in batch) / (1024 ** 3)
            log(
                f"Batch {batch_num} (v2): pulling {len(batch)} files ({expected_gib:.2f} GiB) "
                f"[{batch[0]} .. {batch[-1]}] into {cur_slot.name} (verified={len(verified_remote)}/640)"
            )
            pulled_bytes, dt_p = pull_batch_multistream(cur_slot, batch, remote_items)
            log(
                f"Batch {batch_num} (v2): pulled & SHA-256 verified {pulled_bytes / 1024**3:.2f} GiB "
                f"in {dt_p:.1f}s ({pulled_bytes / dt_p / 1e6:.1f} MB/s)"
            )

            # Wait for the PREVIOUS upload to finish & delete its slot before submitting this slot,
            # guaranteeing at most 1 upload in flight and <= 20 GiB total staged at all times.
            if pending_upload is not None:
                fut, prev_bnum, prev_batch, _ = pending_upload
                up_bytes, dt_u, hf_files = fut.result()
                total_bytes_uploaded += up_bytes
                in_flight_files.difference_update(prev_batch)
                pending_upload = None
                log(
                    f"Batch {prev_bnum} (v2): VERIFIED on HF & deleted local stage! "
                    f"upload={dt_u:.1f}s ({up_bytes / dt_u / 1e6:.1f} MB/s)"
                )

            in_flight_files.update(batch)
            fut = upload_executor.submit(_upload_and_verify, batch_num, cur_slot, batch, remote_items, pulled_bytes)
            pending_upload = (fut, batch_num, batch, cur_slot)
    finally:
        upload_executor.shutdown(wait=True)
        clear_dir(STAGE_DIR)


if __name__ == "__main__":
    raise SystemExit(main())
