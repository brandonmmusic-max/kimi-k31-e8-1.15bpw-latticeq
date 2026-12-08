#!/home/brandonmusic/.hf-cli/venv/bin/python
"""Assemble a bit-exact local Hyperflare-ready snapshot at /media/brandonmusic/data/kimi31-e8-1.15bpw-snapshot/.

Matches brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw (rev cd5688ac8b705fe1c40e4ec1c431de748fc72b3d) bit-for-bit:
  - Downloads config.json, model.safetensors.index.json, 11 support files, and shards 94/95/96 (~5.6 GiB)
    from brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw.
  - Builds shards 00001..00093 locally in parallel from dense_latent_bf16.safetensors and verifies
    96/96 SHA-256 exact match against the remote HF repo's LFS SHA-256 digests!
  - Creates a clean `e8_layers/` directory symlinking ONLY `layer-001.safetensors..layer-092.safetensors`
    (explicitly excluding stale pre-QAD `rotated_latent_projections.safetensors` so KimiWeightLoader
    reads the post-QAD rotated latent projections directly from `retained-model-00002..00093`!).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, "/media/brandonmusic/lawdawg/kimi31_sub2bit_checkpoints")
from upload_kimi31_e8_checkpoint_to_hf import (
    DENSE_SRC,
    E8_SRC_DIR,
    REPO_ID,
    UPSTREAM_SUPPORT_FILES,
    build_layer_retained_shard,
    compile_c_helper,
    read_st_header,
    sha256_file,
)

REPO_REV = "cd5688ac8b705fe1c40e4ec1c431de748fc72b3d"
OUT_DIR = Path("/media/brandonmusic/data/kimi31-e8-1.15bpw-snapshot")
BUILD_DIR = Path("/media/brandonmusic/lawdawg/kimi31_sub2bit_checkpoints/.snapshot_c_build")


def log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    t0 = time.monotonic()
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lib = compile_c_helper(BUILD_DIR)

    api = HfApi()
    remote_lfs: dict[str, tuple[int, str | None]] = {}
    for entry in api.list_repo_tree(REPO_ID, repo_type="model", revision=REPO_REV, recursive=True):
        if hasattr(entry, "size"):
            remote_lfs[entry.path] = (entry.size, entry.lfs.sha256 if getattr(entry, "lfs", None) else None)
    log(f"Fetched remote manifest for {REPO_ID}@{REPO_REV[:8]}: {len(remote_lfs)} files")

    # 1. Fetch small metadata/support files + shards 94/95/96 from our verified HF repo
    dl_files = (
        ["config.json", "model.safetensors.index.json"]
        + UPSTREAM_SUPPORT_FILES
        + [f"retained-model-{s:05d}-of-000096.safetensors" for s in (94, 95, 96)]
    )
    for fn in dl_files:
        dst = OUT_DIR / fn
        exp_sz, exp_sha = remote_lfs[fn]
        if dst.is_file() and dst.stat().st_size == exp_sz:
            continue
        cached = Path(hf_hub_download(REPO_ID, fn, revision=REPO_REV))
        shutil.copy2(cached, dst)
        if exp_sha is not None:
            got = sha256_file(dst)
            assert got == exp_sha, f"SHA mismatch on downloaded {fn}: {got} != {exp_sha}"
    log(f"Downloaded & verified {len(dl_files)} files (config, index, support, shards 94-96) in {time.monotonic()-t0:.1f}s")

    # 2. Build retained shards 00001..00093 locally in parallel and verify 100% SHA-256 vs HF
    idx = json.loads((OUT_DIR / "model.safetensors.index.json").read_text())
    shard_to_keys: dict[int, list[str]] = {}
    for k, sname in idx["weight_map"].items():
        m = re.match(r"^retained-model-(\d{5})-of-000096\.safetensors$", sname)
        assert m
        shard_to_keys.setdefault(int(m.group(1)), []).append(k)

    dense_hdr, dense_base = read_st_header(DENSE_SRC)
    dense_hdr.pop("__metadata__", None)

    def _build_one(snum: int) -> tuple[int, int, str]:
        sname = f"retained-model-{snum:05d}-of-000096.safetensors"
        out_p = OUT_DIR / sname
        exp_sz, exp_sha = remote_lfs[sname]
        if out_p.is_file() and out_p.stat().st_size == exp_sz and sha256_file(out_p) == exp_sha:
            return snum, exp_sz, exp_sha
        with open(DENSE_SRC, "rb") as dfh:
            sz, digest, _ = build_layer_retained_shard(
                snum - 1, dfh, dense_hdr, dense_base, shard_to_keys[snum], lib, out_p
            )
        if sz != exp_sz or digest != exp_sha:
            raise RuntimeError(f"MISMATCH shard {snum:02d}: local=({sz}, {digest}) != remote=({exp_sz}, {exp_sha})")
        return snum, sz, digest

    t1 = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_build_one, range(1, 94)))
    tot_b = sum(sz for _, sz, _ in results)
    log(f"Built & 100% SHA-256 verified 93/93 retained shards ({tot_b/1024**3:.2f} GiB) in {time.monotonic()-t1:.1f}s!")

    # 3. Create clean e8_layers/ with symlinks ONLY to layer-001..092.safetensors (NO stale rotated_latent_projections!)
    e8_dir = OUT_DIR / "e8_layers"
    if e8_dir.is_symlink():
        e8_dir.unlink()
    e8_dir.mkdir(exist_ok=True)
    for l in range(1, 93):
        src = E8_SRC_DIR / f"layer-{l:03d}.safetensors"
        assert src.is_file(), f"missing {src}"
        dst = e8_dir / f"layer-{l:03d}.safetensors"
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)
    assert not (e8_dir / "rotated_latent_projections.safetensors").exists(), "stale rotated_latent_projections MUST NOT exist!"
    assert len(list(e8_dir.glob("layer-*.safetensors"))) == 92

    shutil.rmtree(BUILD_DIR, ignore_errors=True)
    log(f"SNAPSHOT READY at {OUT_DIR} in {time.monotonic()-t0:.1f}s total (96/96 retained SHA-256 bit-exact + 92/92 clean e8_layers symlinks)!")


if __name__ == "__main__":
    main()
