#!/usr/bin/env python3
"""Fast parallel public HF recovery downloader for Kimi-K3.1-Pro + 32 sealed canary logits.

Streams directly from Hugging Face CDN to final persistent destination paths (no duplicate .cache
writes, zero HF tokens, exact byte-size verification against HF tree API, automatic retries).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

MODEL_REPO = "moonshotai/Kimi-K3.1-Pro"
MODEL_REV = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
MODEL_DIR = Path("/mnt/nvme/models/Kimi-K3.1-Pro")

SEALED_REPO = "brandonmusic/Kimi-K3.1-Pro-Teacher-Logits"
SEALED_DIR = Path("/mnt/nvme/kimi31/sealed_teacher_logits")
CANARY_LIST = SEALED_DIR / "kimi31_canary_32_files.json"

WORKERS = int(os.environ.get("PULL_WORKERS", "24"))
CHUNK_BYTES = 8 * 1024 * 1024


def list_hf_tree(repo_id: str, repo_type: str, revision: str, subdir: str = "") -> list[dict[str, Any]]:
    prefix = "datasets/" if repo_type == "dataset" else ""
    url = f"https://huggingface.co/api/{prefix}{repo_id}/tree/{revision}"
    if subdir:
        url += "/" + urllib.parse.quote(subdir)
    url += "?recursive=true&limit=1000"
    out: list[dict[str, Any]] = []
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "kimi31-recovery/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            out.extend(data)
            link = resp.headers.get("Link", "")
            next_url = None
            for part in link.split(","):
                if "rel=\"next\"" in part:
                    next_url = part.split(";")[0].strip().strip("<>")
            url = next_url
    return [x for x in out if x.get("type") == "file"]


def download_one(task: tuple[str, Path, int]) -> tuple[str, int, float, bool]:
    url, dst, expected_size = task
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and (expected_size <= 0 or dst.stat().st_size == expected_size):
        return (dst.name, dst.stat().st_size, 0.0, True)

    tmp = Path(str(dst) + ".part")
    t0 = time.monotonic()
    last_err: Exception | None = None
    for attempt in range(1, 7):
        try:
            resume_pos = tmp.stat().st_size if tmp.exists() else 0
            if expected_size > 0 and resume_pos > expected_size:
                tmp.unlink(missing_ok=True)
                resume_pos = 0
            headers = {"User-Agent": "kimi31-recovery/1.0"}
            if resume_pos > 0:
                headers["Range"] = f"bytes={resume_pos}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as resp:
                status = getattr(resp, "status", 200)
                if resume_pos > 0 and status != 206:
                    resume_pos = 0
                mode = "ab" if resume_pos > 0 else "wb"
                written = resume_pos
                with open(tmp, mode, buffering=CHUNK_BYTES) as fh:
                    while True:
                        buf = resp.read(CHUNK_BYTES)
                        if not buf:
                            break
                        fh.write(buf)
                        written += len(buf)
            actual = tmp.stat().st_size
            if expected_size > 0 and actual != expected_size:
                raise IOError(f"Size mismatch for {dst.name}: got {actual}, expected {expected_size}")
            os.replace(tmp, dst)
            return (dst.name, actual, time.monotonic() - t0, False)
        except Exception as exc:
            last_err = exc
            time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"Failed downloading {url} -> {dst}: {last_err}")


def run_batch(label: str, tasks: list[tuple[str, Path, int]], workers: int) -> None:
    tot_bytes = sum(t[2] for t in tasks)
    print(f"[{label}] Starting {len(tasks)} files ({tot_bytes / (1024**3):.2f} GiB) with {workers} workers...", flush=True)
    t0 = time.monotonic()
    done_bytes = 0
    done_cnt = 0
    skipped = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(download_one, t) for t in tasks]
        for fut in concurrent.futures.as_completed(futs):
            name, sz, dt, was_skip = fut.result()
            done_cnt += 1
            done_bytes += sz
            if was_skip:
                skipped += 1
            if done_cnt <= 3 or done_cnt % 10 == 0 or done_cnt == len(tasks):
                el = max(time.monotonic() - t0, 1e-6)
                mb_s = done_bytes / el / (1024**2)
                rem_s = max(tot_bytes - done_bytes, 0) / max(done_bytes / el, 1.0)
                print(
                    f"[{label}] {done_cnt}/{len(tasks)} ({done_bytes / (1024**3):.2f}/{tot_bytes / (1024**3):.2f} GiB) "
                    f"| {mb_s:.1f} MiB/s | skip={skipped} | ETA {rem_s / 60:.1f}m | last={name}",
                    flush=True,
                )
    print(f"[{label}] COMPLETE in {(time.monotonic() - t0) / 60:.2f} min ({done_bytes / (1024**3):.2f} GiB).", flush=True)


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"

    if mode in ("canary", "all"):
        cdict = json.loads(CANARY_LIST.read_text())
        tree = list_hf_tree(SEALED_REPO, "dataset", "main")
        by_path = {x["path"]: int(x.get("size") or (x.get("lfs") or {}).get("size") or 0) for x in tree}
        tasks: list[tuple[str, Path, int]] = []
        for mf in ("windows-8192.json", "cuts-2048.json"):
            if mf in by_path:
                url = f"https://huggingface.co/datasets/{SEALED_REPO}/resolve/main/{mf}"
                tasks.append((url, SEALED_DIR / mf, by_path[mf]))
        for split, flist in cdict.items():
            for fn in flist:
                rel = f"{split}/{fn}"
                if rel not in by_path:
                    raise RuntimeError(f"Canary file {rel} missing from HF dataset {SEALED_REPO}!")
                url = f"https://huggingface.co/datasets/{SEALED_REPO}/resolve/main/{urllib.parse.quote(rel)}"
                tasks.append((url, SEALED_DIR / split / fn, by_path[rel]))
        run_batch("SEALED_CANARY_32", tasks, workers=min(WORKERS, 16))
        (SEALED_DIR / ".CANARY_32_DONE").write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ')} 32_FILES_VERIFIED\n")

    if mode in ("model", "all"):
        tree = list_hf_tree(MODEL_REPO, "model", MODEL_REV)
        tasks = []
        for x in tree:
            rel = x["path"]
            sz = int(x.get("size") or (x.get("lfs") or {}).get("size") or 0)
            url = f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REV}/{urllib.parse.quote(rel)}"
            tasks.append((url, MODEL_DIR / rel, sz))
        # Download small config/tokenizer files first, then largest safetensors
        tasks.sort(key=lambda t: (t[2] > 10_000_000, t[0]))
        run_batch("KIMI31_MODEL", tasks, workers=WORKERS)
        (MODEL_DIR / ".MODEL_PULL_DONE").write_text(
            f"{time.strftime('%Y-%m-%dT%H:%M:%SZ')} {len(tasks)}_FILES_VERIFIED rev={MODEL_REV}\n"
        )


if __name__ == "__main__":
    main()
