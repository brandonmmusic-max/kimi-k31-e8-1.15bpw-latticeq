#!/usr/bin/env python3
"""Automatically finalize and publish Kimi-K3.1-Pro E8 1.15bpw TP=4 Tiered RAM Offload to Hugging Face.

Waits for `upload/sign-page-state/SIGNED` (or runs immediately with `--now`), then:
  1. Verifies OUT/model.safetensors with `flare inspect` against a fresh `trusted = []` trust store.
  2. Creates clean branch `gb202-tp4-offload` from initial commit `2d0514fd9c74` (zero inherited weights).
  3. Uploads all `weights/` files in resumable Xet HIGH-PERFORMANCE batched commits (~20 files/commit,
     skipping any file already matching size+SHA-256 on HF, retrying transient errors).
  4. Uploads `deployments/`, `model.safetensors`, `publisher.json`, `README.md`, `LICENSE`, `CREDITS.md`
     LAST onto `gb202-tp4-offload` so no partial manifest is ever exposed.
  5. Updates `README.md` on `main` to document both `gb202` (TP=5) and `gb202-tp4-offload` (TP=4).
  6. Runs mandatory Rule 5 full-package anonymous verification: downloads `model.safetensors`,
     `publisher.json`, and `README.md` with `token=False` into `/home/brandonmusic/models/kimi31-e8-tp4-offload-anon-verify/`,
     hard-links `weights/` and `deployments/` from OUT on the same `/` filesystem, runs `flare inspect`
     with fresh `trusted = []`, and requires `brandonmusic (signatures verified)`.
  7. Tears down the Tailscale port 443 sign-page proxy on success.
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
TARGET_BRANCH = "gb202-tp4-offload"
ROOT_EMPTY_COMMIT = "2d0514fd9c74"

BASE = Path("/home/brandonmusic/KLC_SANDBOXES/kimi31-tp4-offload-release-20261213")
ENTRY = Path("/home/brandonmusic/models/kimi31-e8-tp4-offload-packages/models/kimi31-e8-1.15bpw-snapshot/gb202-tp4-202612132237")
OUT = Path("/home/brandonmusic/models/kimi31-e8-tp4-offload-signed/gb202-tp4-202612132237")
VERIFY_PARENT = Path("/home/brandonmusic/models/kimi31-e8-tp4-offload-anon-verify")
KEY_PROFILE = Path("/home/brandonmusic/.config/flare/signing/brandonmusic-20261121b/publisher.json")
FLARE_BIN = Path("/home/brandonmusic/.local/bin/flare")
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


def commit_with_retry(api: HfApi, *, revision: str, operations: list[CommitOperationAdd], message: str, description: str = "") -> str:
    for attempt in range(1, 6):
        try:
            c = api.create_commit(
                REPO,
                revision=revision,
                operations=operations,
                commit_message=message,
                commit_description=description or None,
            )
            return c.oid
        except Exception as e:
            log(f"commit attempt {attempt}/5 failed ({message}): {e}")
            if attempt == 5:
                raise
            time.sleep(min(120, 15 * attempt))
    raise RuntimeError("unreachable")


def main() -> None:
    if "--now" not in sys.argv:
        wait_for_signed()

    assert (OUT / "model.safetensors").is_file(), f"missing signed core: {OUT / 'model.safetensors'}"
    ok_local, out_local = inspect_fresh(FLARE_BIN, OUT / "model.safetensors", KEY_PROFILE)
    log(f"local signed core inspect ({FLARE_BIN.name}) verified={ok_local}")
    if not ok_local:
        log(out_local[-1200:])
        raise RuntimeError("local signed core failed fresh inspect")

    api = HfApi()
    api.create_branch(REPO, branch=TARGET_BRANCH, revision=ROOT_EMPTY_COMMIT, repo_type="model", exist_ok=True)
    log(f"ensured branch {TARGET_BRANCH} exists (base {ROOT_EMPTY_COMMIT})")

    remote: dict[str, tuple[int | None, str | None]] = {}
    for f in api.list_repo_tree(REPO, revision=TARGET_BRANCH, recursive=True, repo_type="model"):
        if getattr(f, "size", None) is not None:
            lfs = getattr(f, "lfs", None)
            rsha = (lfs.sha256 if hasattr(lfs, "sha256") else (lfs or {}).get("sha256")) if lfs else None
            remote[f.path] = (f.size, rsha)

    weight_files = sorted(p for p in (OUT / "weights").rglob("*") if p.is_file())
    pending_weights: list[Path] = []
    skipped = 0
    for p in weight_files:
        rel = str(p.relative_to(OUT))
        size, rsha = remote.get(rel, (None, None))
        if size == p.stat().st_size and rsha is not None and sha256(p) == rsha:
            skipped += 1
        else:
            pending_weights.append(p)

    tot_w_gib = sum(p.stat().st_size for p in pending_weights) / (1 << 30)
    log(f"weights scan: {len(pending_weights)} to upload ({tot_w_gib:.2f} GiB), {skipped} already present")

    # Upload weights in ~25 GiB batches (or max 24 files per commit) so Xet upload is clean and resumable
    batch: list[Path] = []
    batch_bytes = 0
    batches: list[list[Path]] = []
    for p in pending_weights:
        sz = p.stat().st_size
        if batch and (len(batch) >= 24 or batch_bytes + sz > 25 * (1 << 30)):
            batches.append(batch)
            batch = []
            batch_bytes = 0
        batch.append(p)
        batch_bytes += sz
    if batch:
        batches.append(batch)

    uploaded_bytes = 0
    for idx, b in enumerate(batches, 1):
        b_gib = sum(p.stat().st_size for p in b) / (1 << 30)
        ops = [CommitOperationAdd(str(p.relative_to(OUT)), str(p)) for p in b]
        t0 = time.time()
        oid = commit_with_retry(
            api,
            revision=TARGET_BRANCH,
            operations=ops,
            message=f"Add TP=4 tiered offload weight shards batch {idx}/{len(batches)} ({len(b)} files, {b_gib:.2f} GiB)",
        )
        uploaded_bytes += sum(p.stat().st_size for p in b)
        dt = time.time() - t0
        log(f"weights batch {idx}/{len(batches)} committed ({oid[:12]}, {b_gib:.2f} GiB in {dt:.0f}s, {uploaded_bytes/(1<<30):.2f}/{tot_w_gib:.2f} GiB)")

    # Commit deployments/, model.safetensors, publisher.json, README.md, LICENSE, CREDITS.md LAST
    final_ops = [
        CommitOperationAdd("model.safetensors", str(OUT / "model.safetensors")),
        CommitOperationAdd("publisher.json", str(KEY_PROFILE)),
        CommitOperationAdd("README.md", str(BASE / "cards" / "README-gb202-tp4-offload.md")),
        CommitOperationAdd("LICENSE", str(BASE / "cards" / "LICENSE")),
        CommitOperationAdd("CREDITS.md", str(BASE / "cards" / "CREDITS.md")),
    ]
    for p in sorted((OUT / "deployments").rglob("*")):
        if p.is_file():
            final_ops.append(CommitOperationAdd(str(p.relative_to(OUT)), str(p)))

    c1 = commit_with_retry(
        api,
        revision=TARGET_BRANCH,
        operations=final_ops,
        message="Publish signed Kimi-K3.1-Pro E8 1.15bpw TP=4 tiered RAM offload Flare package (gb202-tp4-202612132237)",
        description=(
            "Publishes deployments/gb202-tp4-pool/ and brandonmusic-signed model.safetensors "
            "for zero-requantization TP=4 tiered VRAM+RAM offload (64 graphs/rank, 13,907 autotuned candidates, "
            "DFlash2 MXFP8, learned ShadowRecurDepthAttn predictor, 16 concurrent requests, 2,330,112 active GPU KV tokens, "
            "1,090-1,110 tok/s cold prefill 8k-128k, 40.4-194.4 tok/s 0k decode C=1..16, 47.9-127.7 tok/s 32k decode C=1..8)."
        ),
    )
    log(f"{TARGET_BRANCH} final commit succeeded: {c1}")

    c2 = commit_with_retry(
        api,
        revision="main",
        operations=[
            CommitOperationAdd("README.md", str(BASE / "cards" / "README-main.md")),
            CommitOperationAdd("publisher.json", str(KEY_PROFILE)),
        ],
        message="Document signed TP=4 tiered RAM offload Flare package (gb202-tp4-offload) on main model card",
    )
    log(f"main commit succeeded: {c2}")

    # Mandatory Rule 5 anonymous verification using full directory set on same Gen 5 / filesystem
    VERIFY_PARENT.mkdir(parents=True, exist_ok=True)
    verify_dir = Path(tempfile.mkdtemp(prefix="anon-", dir=VERIFY_PARENT))
    try:
        core_dl = Path(hf_hub_download(REPO, "model.safetensors", revision=TARGET_BRANCH, local_dir=str(verify_dir), token=False, force_download=True))
        prof_dl = Path(hf_hub_download(REPO, "publisher.json", revision=TARGET_BRANCH, local_dir=str(verify_dir), token=False, force_download=True))
        hf_hub_download(REPO, "README.md", revision=TARGET_BRANCH, local_dir=str(verify_dir), token=False, force_download=True)
        linked = 0
        for sub in ("weights", "deployments"):
            if (OUT / sub).is_dir():
                linked += hardlink_tree(OUT / sub, verify_dir / sub)
        sha_match = sha256(core_dl) == sha256(OUT / "model.safetensors")
        ok_anon, out_anon = inspect_fresh(FLARE_BIN, core_dl, prof_dl)
        log(f"anonymous verification: sha_match={sha_match} linked_companions={linked} verified={ok_anon}")
        if not (sha_match and ok_anon):
            log(out_anon[-1200:])
            raise RuntimeError(f"ANONYMOUS VERIFICATION FAILED: sha_match={sha_match} verified={ok_anon}")
        receipt = {
            "repo": REPO,
            "revision": TARGET_BRANCH,
            "package": ENTRY.name,
            "branch_commit": c1,
            "main_commit": c2,
            "core_sha256": sha256(core_dl),
            "linked_companions": linked,
            "weight_batches": len(batches),
            "anonymous_verified": ok_anon,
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
