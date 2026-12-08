#!/usr/bin/env python3
"""Pack Kimi-K3.1-Pro QAD sparse teacher shards into ~2.75 GiB uncompressed tarballs + SHA256SUMS.json.

Writes strictly into /mnt/nvme/scratch/hf_qad_shards_stage (ephemeral 21 TiB RAID-0 scratch NVMe;
0 B written to persistent /dev/vda1) using parallel CPU workers (zero GPU touch).
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import shutil
import tarfile
import time
from pathlib import Path
from typing import Any

STAGE_ROOT = Path("/mnt/nvme/scratch/hf_qad_shards_stage")
TARGET_TAR_BYTES = int(2.75 * (1024 ** 3))  # ~2.75 GiB per uncompressed tarball (target 2.5-3.0 GiB)
WORKERS = int(os.environ.get("PACK_WORKERS", "12"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(8 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def pack_one_tar(args: tuple[Path, list[Path], str]) -> dict[str, Any]:
    out_tar, files, rel_path = args
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out_tar) + ".tmp")
    h = hashlib.sha256()
    # Write tar directly while hashing via a thin wrapper stream so we read each .pt only ONCE!
    class HashingWriter:
        def __init__(self, fh):
            self.fh = fh
            self.n = 0
        def write(self, data: bytes) -> int:
            h.update(data)
            self.fh.write(data)
            self.n += len(data)
            return len(data)
        def flush(self) -> None:
            self.fh.flush()

    t0 = time.monotonic()
    with open(tmp, "wb", buffering=8 * 1024 * 1024) as raw_fh:
        hw = HashingWriter(raw_fh)
        with tarfile.open(fileobj=hw, mode="w|", format=tarfile.PAX_FORMAT) as tf:
            for fp in files:
                tf.add(fp, arcname=fp.name, recursive=False)
    os.replace(tmp, out_tar)
    sz = out_tar.stat().st_size
    assert sz == hw.n, f"Size mismatch for {out_tar}: {sz} != {hw.n}"
    return {
        "path": rel_path,
        "bytes": sz,
        "gib": round(sz / (1024 ** 3), 4),
        "sha256": h.hexdigest(),
        "num_shards": len(files),
        "first_shard": files[0].name,
        "last_shard": files[-1].name,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def plan_split_tars(src_dir: Path, dst_subdir: str, tar_prefix: str) -> tuple[list[tuple[Path, list[Path], str]], dict[str, Any]]:
    mpath = src_dir / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(f"Missing manifest: {mpath}")
    manifest = json.loads(mpath.read_text())
    shard_entries = manifest["shards"]
    shard_paths = [src_dir / e["file"] for e in shard_entries]
    for fp in shard_paths:
        if not fp.exists():
            raise FileNotFoundError(f"Missing shard: {fp}")

    # Partition greedily into ~2.75 GiB tarballs (respecting 2.5-3.0 GiB target band)
    groups: list[list[Path]] = []
    cur: list[Path] = []
    cur_bytes = 0
    for fp in shard_paths:
        fsz = fp.stat().st_size
        if cur and (cur_bytes + fsz > TARGET_TAR_BYTES):
            groups.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(fp)
        cur_bytes += fsz
    if cur:
        # Avoid tiny tail tarball (< 0.8 GiB) by merging into previous if still <= 3.4 GiB
        if len(groups) >= 1 and cur_bytes < int(0.8 * (1024 ** 3)):
            prev_bytes = sum(p.stat().st_size for p in groups[-1])
            if prev_bytes + cur_bytes <= int(3.4 * (1024 ** 3)):
                groups[-1].extend(cur)
                cur = []
        if cur:
            groups.append(cur)

    tasks: list[tuple[Path, list[Path], str]] = []
    for idx, grp in enumerate(groups):
        rel = f"{dst_subdir}/{tar_prefix}_{idx:03d}.tar"
        tasks.append((STAGE_ROOT / rel, grp, rel))
    return tasks, manifest


def copy_and_record(src: Path, rel_dst: str) -> dict[str, Any]:
    dst = STAGE_ROOT / rel_dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return {
        "path": rel_dst,
        "bytes": dst.stat().st_size,
        "gib": round(dst.stat().st_size / (1024 ** 3), 6),
        "sha256": sha256_file(dst),
    }


def main() -> None:
    t0 = time.monotonic()
    if STAGE_ROOT.exists():
        shutil.rmtree(STAGE_ROOT)
    STAGE_ROOT.mkdir(parents=True, exist_ok=True)

    w2_tasks, w2_man = plan_split_tars(
        Path("/mnt/nvme/kimi31/teacher_shards_stage2_w2"),
        "stage2_wave2",
        "stage2_w2_part",
    )
    s3_tasks, s3_man = plan_split_tars(
        Path("/mnt/nvme/kimi31/teacher_shards_stage3"),
        "stage3_1500",
        "stage3_1500_part",
    )
    all_tasks = w2_tasks + s3_tasks
    print(
        f"[pack-hf] Packing {len(w2_tasks)} Wave-2 tars ({w2_man["num_shards"]} shards) + "
        f"{len(s3_tasks)} Stage-3 tars ({s3_man["num_shards"]} shards) = {len(all_tasks)} tars "
        f"into {STAGE_ROOT} with {WORKERS} workers...",
        flush=True,
    )

    tar_records: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for rec in ex.map(pack_one_tar, all_tasks):
            tar_records.append(rec)
            if len(tar_records) <= 3 or len(tar_records) % 10 == 0 or len(tar_records) == len(all_tasks):
                print(
                    f"  [{len(tar_records):2d}/{len(all_tasks):2d}] {rec["path"]} "
                    f"({rec["gib"]:.2f} GiB, {rec["num_shards"]} shards, sha256={rec["sha256"][:12]}...)",
                    flush=True,
                )

    meta_files = [
        (Path("/mnt/nvme/kimi31/teacher_shards_stage2_w2/manifest.json"), "stage2_wave2/manifest.json"),
        (Path("/mnt/nvme/kimi31/teacher_shards_stage3/manifest.json"), "stage3_1500/manifest.json"),
        (Path("/mnt/nvme/kimi31/corpus/kindlingai_heldout_41x2k.pt"), "corpora/kindlingai_heldout_41x2k.pt"),
        (Path("/mnt/nvme/kimi31/corpus/kindlingai_heldout_41x2k_provenance.json"), "corpora/kindlingai_heldout_41x2k_provenance.json"),
        (Path("/mnt/nvme/kimi31/corpus/kimi31_stage2_nv_manifest.json"), "corpora/kimi31_stage2_nv_manifest.json"),
        (Path("/mnt/nvme/kimi31/corpus/kimi31_corpus_manifest.json"), "corpora/kimi31_corpus_manifest.json"),
    ]
    meta_records = [copy_and_record(src, rel) for src, rel in meta_files if src.exists()]

    tot_bytes = sum(r["bytes"] for r in tar_records) + sum(r["bytes"] for r in meta_records)
    summary = {
        "schema": "kimi31-qad-teacher-shards-hf-stage.v1",
        "target_hf_repo": "brandonmusic/Kimi-K3.1-Pro-QAD-Teacher-Shards",
        "private": False,
        "teacher_model": "moonshotai/Kimi-K3.1-Pro",
        "teacher_revision": "80aff651e9b2d2f5b9f70f92a0a7a77054418e16",
        "stage_root": str(STAGE_ROOT),
        "num_tarballs": len(tar_records),
        "stage2_wave2_tarballs": len(w2_tasks),
        "stage2_wave2_shards": w2_man["num_shards"],
        "stage2_wave2_tokens": w2_man["total_tokens"],
        "stage3_1500_tarballs": len(s3_tasks),
        "stage3_1500_shards": s3_man["num_shards"],
        "stage3_1500_tokens": s3_man["total_tokens"],
        "total_bytes": tot_bytes,
        "total_gib": round(tot_bytes / (1024 ** 3), 3),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": meta_records + tar_records,
    }
    out_sums = STAGE_ROOT / "SHA256SUMS.json"
    out_sums.write_text(json.dumps(summary, indent=2))
    print(
        f"[pack-hf] DONE: {len(tar_records)} tars + {len(meta_records)} metadata files "
        f"({summary["total_gib"]:.2f} GiB) in {summary["elapsed_s"]}s -> {out_sums}",
        flush=True,
    )


if __name__ == "__main__":
    main()
