#!/usr/bin/env python3
"""Automatically finalize Kimi-K3.1-Pro-E8-1.15bpw Flare release once signing finishes.

Waits for `upload/sign-page-state/SIGNED` (or runs immediately with `--now`), then:
  1. Verifies OUT/model.safetensors with flare-main and stock flare v0.7.1 inspect against a fresh `trusted = []` trust store.
  2. Computes exact SHA-256 against HF `gb202` for all companion files in OUT (`weights/` and `deployments/`), uploading ONLY changed/missing files (~0.67 GiB `deployments/gb202-tp5/` + `model.safetensors`, skipping all 470 identical `weights/tp5/` shards).
  3. Commits `model.safetensors`, `publisher.json`, `README.md`, `LICENSE`, `CREDITS.md`, and changed companions onto `gb202`, and updates `README.md`, `publisher.json`, and `assets/flare_kimi31_speed_tui.png` on `main` (zero deletes on `main`).
  4. Runs mandatory Rule 5 full-package anonymous verification: downloads `model.safetensors`, `publisher.json`, and `README.md` with `token=False` into a temporary directory on the same NVMe filesystem, hard-links `weights/` and `deployments/` from OUT beside it, runs `flare inspect` with fresh `trusted = []`, and requires `brandonmusic (signatures verified)`.
  5. Removes the Tailscale port 443 sign-page proxy on success.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

REPO = "brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw"
BASE = Path("/home/brandonmusic/KLC_SANDBOXES/kimi31-flare-release-20261213")
DEV_TREE = Path("/media/brandonmusic/data/kimi31-e8-lil-main-20261213")
ENTRY = DEV_TREE / "packages/models/kimi31-e8-1.15bpw-snapshot/gb202-tp5-202612131435"
OUT = DEV_TREE / "signed/gb202-tp5-202612131435"
KEY_PROFILE = Path("/home/brandonmusic/.config/flare/signing/brandonmusic-20261121b/publisher.json")
FLARE_MAIN = DEV_TREE / "bin/flare-main"
FLARE_STOCK = Path("/home/brandonmusic/.local/bin/flare")
SIGNED_FLAG = BASE / "upload" / "sign-page-state" / "SIGNED"
LOG = BASE / "upload" / "publish-watcher.log"

os.environ["HOME"] = "/home/brandonmusic"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
os.environ["HF_TOKEN_PATH"] = "/home/brandonmusic/.cache/huggingface/token"
env = dict(os.environ, CUDA_VISIBLE_DEVICES="")


def log(msg: str) -> None:
    line = f"{time.strftime('%F %T')} {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a") as h:
        h.write(line + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    return h.hexdigest()


def inspect_fresh(flare_bin: Path, core: Path, profile: Path) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as tf:
        tf.write("trusted = []\n")
        trust_path = tf.name
    try:
        r = subprocess.run(
            [str(flare_bin), "inspect", str(core), "--publisher-keys", str(profile), "--trust-store", trust_path],
            capture_output=True,
            text=True,
            env=env,
            timeout=900,
        )
        combined = r.stdout + "\n" + r.stderr
        ok = (r.returncode == 0) and ("brandonmusic (signatures verified)" in combined)
        return ok, combined
    finally:
        Path(trust_path).unlink(missing_ok=True)


def hardlink_tree(src_dir: Path, dst_dir: Path) -> int:
    count = 0
    for p in src_dir.rglob("*"):
        rel = p.relative_to(src_dir)
        target = dst_dir / rel
        if p.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        elif p.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(p, target)
            count += 1
    return count


def wait_for_signed() -> None:
    log(f"watcher started: waiting for {SIGNED_FLAG}")
    while not SIGNED_FLAG.is_file():
        time.sleep(10)
    log("SIGNED flag detected; beginning publish")


def main() -> None:
    if "--now" not in sys.argv:
        wait_for_signed()

    assert (OUT / "model.safetensors").is_file(), f"missing signed core: {OUT / 'model.safetensors'}"
    for bin_path in (FLARE_MAIN, FLARE_STOCK):
        if bin_path.is_file():
            ok_local, out_local = inspect_fresh(bin_path, OUT / "model.safetensors", KEY_PROFILE)
            log(f"local signed core inspect ({bin_path.name}) verified={ok_local}")
            if not ok_local:
                log(out_local[-1200:])
                raise RuntimeError(f"local signed core failed fresh inspect with {bin_path.name}")

    api = HfApi()
    remote: dict[str, tuple[int | None, str | None]] = {}
    for f in api.list_repo_tree(REPO, revision="gb202", recursive=True, repo_type="model"):
        if getattr(f, "size", None) is not None:
            lfs = getattr(f, "lfs", None)
            rsha = (lfs.sha256 if hasattr(lfs, "sha256") else (lfs or {}).get("sha256")) if lfs else None
            remote[f.path] = (f.size, rsha)

    changed: list[str] = []
    skipped_weights = 0
    for p in sorted(OUT.rglob("*")):
        if not p.is_file() or (p.name == "model.safetensors" and p.parent == OUT):
            continue
        rel = str(p.relative_to(OUT))
        size, rsha = remote.get(rel, (None, None))
        if size == p.stat().st_size and rsha is not None and sha256(p) == rsha:
            skipped_weights += 1
            continue
        changed.append(rel)

    changed_bytes = sum((OUT / rel).stat().st_size for rel in changed)
    log(
        f"companion diff vs HF gb202: {skipped_weights} identical files skipped, "
        f"{len(changed)} changed/new files ({changed_bytes / (1 << 20):.1f} MiB): {changed[:8]}"
    )

    gb_files: dict[str, Path] = {
        "model.safetensors": OUT / "model.safetensors",
        "publisher.json": KEY_PROFILE,
        "README.md": BASE / "cards" / "README-gb202.md",
        "LICENSE": BASE / "cards" / "LICENSE",
        "CREDITS.md": BASE / "cards" / "CREDITS.md",
    }
    for rel in changed:
        gb_files[rel] = OUT / rel

    c1 = api.create_commit(
        REPO,
        revision="gb202",
        operations=[CommitOperationAdd(k, str(v)) for k, v in gb_files.items()],
        commit_message="Update gb202 Flare core with autotuned kernels (gb202-tp5-202612131435)",
        commit_description=(
            "Updates deployments/gb202-tp5/ and brandonmusic-signed model.safetensors "
            "for autotuned gb202-tp5-202612131435 (+12.9% to +25.9% faster decode step latency, "
            "217.57 tok/s median / 221.97 tok/s best no-think Tetris, 3,016 tok/s 64k cold prefill, "
            "1,128,320 active GPU KV tokens). All 470 weight shards are unchanged."
        ),
    )
    log(f"gb202 commit succeeded: {c1.oid}")

    main_files: dict[str, Path] = {
        "README.md": BASE / "cards" / "README-main.md",
        "publisher.json": KEY_PROFILE,
        "assets/flare_kimi31_speed_tui.png": BASE / "cards" / "assets" / "flare_kimi31_speed_tui.png",
    }
    c2 = api.create_commit(
        REPO,
        revision="main",
        operations=[CommitOperationAdd(k, str(v)) for k, v in main_files.items()],
        commit_message="Update model card and speed graphic for autotuned gb202-tp5-202612131435 Flare core",
    )
    log(f"main commit succeeded: {c2.oid}")

    # Mandatory Rule 5 anonymous verification using the full gb202 directory set on same NVMe filesystem
    verify_parent = DEV_TREE / "anon-verify"
    verify_parent.mkdir(parents=True, exist_ok=True)
    verify_dir = Path(tempfile.mkdtemp(prefix="anon-", dir=verify_parent))
    try:
        core_dl = Path(hf_hub_download(REPO, "model.safetensors", revision="gb202", local_dir=str(verify_dir), token=False, force_download=True))
        prof_dl = Path(hf_hub_download(REPO, "publisher.json", revision="gb202", local_dir=str(verify_dir), token=False, force_download=True))
        hf_hub_download(REPO, "README.md", revision="gb202", local_dir=str(verify_dir), token=False, force_download=True)
        linked = 0
        for sub in ("weights", "deployments"):
            if (OUT / sub).is_dir():
                linked += hardlink_tree(OUT / sub, verify_dir / sub)
        sha_match = sha256(core_dl) == sha256(OUT / "model.safetensors")
        ok_main, out_main = inspect_fresh(FLARE_MAIN, core_dl, prof_dl)
        ok_stock, out_stock = inspect_fresh(FLARE_STOCK, core_dl, prof_dl)
        ok_anon = ok_main and ok_stock
        log(f"anonymous verification: sha_match={sha_match} linked_companions={linked} verified_main={ok_main} verified_stock={ok_stock}")
        if not (sha_match and ok_anon):
            log(out_main[-1200:])
            log(out_stock[-1200:])
            raise RuntimeError(f"ANONYMOUS VERIFICATION FAILED: sha_match={sha_match} verified_main={ok_main} verified_stock={ok_stock}")
        receipt = {
            "repo": REPO,
            "package": ENTRY.name,
            "gb202_commit": c1.oid,
            "main_commit": c2.oid,
            "core_sha256": sha256(core_dl),
            "linked_companions": linked,
            "changed_companions_uploaded": len(changed),
            "anonymous_verified_main": ok_main,
            "anonymous_verified_stock": ok_stock,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        (BASE / "upload" / "PUBLISHED_VERIFIED.json").write_text(json.dumps(receipt, indent=2) + "\n")
        log("PUBLISHED AND ANONYMOUSLY VERIFIED")
    finally:
        shutil.rmtree(verify_dir, ignore_errors=True)

    # Tear down tailscale port 443 sign-page proxy (keep 8443/8444 intact)
    subprocess.run(["tailscale", "serve", "--https=443", "off"], check=False)
    log("removed tailscale serve https:443 sign-page proxy")


if __name__ == "__main__":
    main()
