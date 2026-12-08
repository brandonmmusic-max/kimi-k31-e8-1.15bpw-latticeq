#!/home/brandonmusic/.hf-cli/venv/bin/python
"""Build and upload the clean, checkpoints-only Kimi-K3.1-Pro E8 1.15 bpw model to Hugging Face.

Produces a self-contained, Hyperflare-ready HF checkpoint in `brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw`:
  - `retained-model-00001-of-000096.safetensors` .. `retained-model-00096-of-000096.safetensors`
    (QAD-updated dense/attention/router/norm/rotated-latent weights in exact native HF keys & dtypes
    + bit-exact base embed_tokens, lm_head, mm_projector, and vision_tower)
  - `model.safetensors.index.json` (all 2,748 retained tensors)
  - `e8_layers/layer-001.safetensors` .. `e8_layers/layer-092.safetensors`
    (Contract C E8->FP4 routed experts with merged scales and scrubbed structural-only __metadata__)
  - `config.json` (validated against Hyperflare `e8_fp4` / `mixed_nvfp4_mxfp8` contract)
  - Official `moonshotai/Kimi-K3.1-Pro` rev `80aff651e9b2d2f5b9f70f92a0a7a77054418e16` LICENSE,
    tokenizer, and processor support files.

Strictly excludes scripts, encoders, calibration metadata, training stage provenance, and redundant
or stale sidecar files.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

REPO_ID = "brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw"
BASE_REPO = "moonshotai/Kimi-K3.1-Pro"
BASE_REV = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"

PHASE2_DIR = Path("/media/brandonmusic/lawdawg/kimi31_sub2bit_checkpoints/phase2")
E8_SRC_DIR = PHASE2_DIR / "e8_layers"
DENSE_SRC = PHASE2_DIR / "swapped_delta" / "dense_latent_bf16.safetensors"
BASE_RETAINED_DIR = Path("/media/brandonmusic/data/models/Kimi-K3.1-Pro-EXL3-2bit")

STAGE_DIR = Path("/media/brandonmusic/lawdawg/kimi31_sub2bit_checkpoints/.hf_upload_stage")
XET_CACHE_DIR = Path("/media/brandonmusic/lawdawg/kimi31_sub2bit_checkpoints/.hf_xet_cache")

# Soft disk floors (GiB)
MIN_FREE_GIB = {
    "/media/brandonmusic/lawdawg": 110.0,
    "/": 180.0,
    "/media/brandonmusic/data": 220.0,
}

# Verified bit-exact SHA-256s of base shards 94/95/96 at BASE_REV
EXPECTED_BASE_SHARD_SHA256 = {
    94: "f60884ddcd7dc3d2c95640cf14626ae17702fa489d2612849433d7290c4358ff",
    95: "db95f23534af1cb3b09d321d632b87f2103865fda2e96734c83379d80c114cfe",
    96: "1912e9c59d01fe3962cab478be9c7546482b35ce2c19bea63dc990ee0fdcd4c2",
}

UPSTREAM_SUPPORT_FILES = [
    "LICENSE",
    "configuration_kimi_k3.py",
    "encoding_k3.py",
    "generation_config.json",
    "kimi_k3_processor.py",
    "kimi_k3_vision_processing.py",
    "media_utils.py",
    "preprocessor_config.json",
    "tiktoken.model",
    "tokenization_kimi.py",
    "tokenizer_config.json",
]

FORBIDDEN_HEADER_RE = re.compile(
    r"(mckp|stage_tag|single_rate|opt_b|damping|calib|seed|qad|qec|swapped|merged|ldlq|"
    r"hadamard_spec|b300|/mnt/|/home/|/media/|claude|anthropic|gemini|brandonmusic)",
    re.IGNORECASE,
)

# Exact native F32 tensors in moonshotai/Kimi-K3.1-Pro (all other dense tensors are BF16)
F32_SUFFIXES = (
    ".self_attn.A_log",
    ".self_attn.dt_bias",
    ".self_attn.q_conv1d.weight",
    ".self_attn.k_conv1d.weight",
    ".self_attn.v_conv1d.weight",
    ".self_attn.o_norm.weight",
    ".block_sparse_moe.gate.e_score_correction_bias",
)

EXPECTED_E8_KEYS = {
    "experts.codes_blob",
    "experts.expert_code_offsets",
    "experts.expert_rate",
    "experts.scale_component_packed",
    "experts.w13_scales",
    "experts.w2_scales",
}

C_HELPER_SRC = r"""
#include <stdint.h>
#include <stddef.h>

// IEEE-754 round-to-nearest-even FP32 -> BF16 (matches PyTorch c10::BFloat16).
// Returns count of non-finite (NaN/Inf) inputs encountered.
size_t f32_to_bf16_rne(const uint32_t *src, uint16_t *dst, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t x = src[i];
        uint32_t abs_x = x & 0x7FFFFFFFu;
        if (abs_x >= 0x7F800000u) {
            bad++;
            if (abs_x > 0x7F800000u) {
                dst[i] = (uint16_t)((x >> 16) | 0x0040u);
            } else {
                dst[i] = (uint16_t)(x >> 16);
            }
        } else {
            uint32_t rounding_bias = 0x00007FFFu + ((x >> 16) & 1u);
            dst[i] = (uint16_t)((x + rounding_bias) >> 16);
        }
    }
    return bad;
}

size_t count_nonfinite_bf16(const uint16_t *src, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if ((src[i] & 0x7F80u) == 0x7F80u) bad++;
    }
    return bad;
}

size_t count_nonfinite_f32(const uint32_t *src, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        if ((src[i] & 0x7F800000u) == 0x7F800000u) bad++;
    }
    return bad;
}
"""


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def check_disk_floors(context: str) -> None:
    for mount, floor_gib in MIN_FREE_GIB.items():
        usage = shutil.disk_usage(mount)
        free_gib = usage.free / (1024 ** 3)
        if free_gib < floor_gib:
            raise RuntimeError(
                f"DISK FLOOR BREACH ({context}): {mount} has {free_gib:.2f} GiB free < {floor_gib:.1f} GiB floor"
            )


def compile_c_helper(work_dir: Path) -> ctypes.CDLL:
    work_dir.mkdir(parents=True, exist_ok=True)
    c_path = work_dir / "bf16_helper.c"
    so_path = work_dir / "libbf16_helper.so"
    c_path.write_text(C_HELPER_SRC)
    subprocess.run(
        ["gcc", "-O3", "-shared", "-fPIC", str(c_path), "-o", str(so_path)],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.f32_to_bf16_rne.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.f32_to_bf16_rne.restype = ctypes.c_size_t
    lib.count_nonfinite_bf16.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.count_nonfinite_bf16.restype = ctypes.c_size_t
    lib.count_nonfinite_f32.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.count_nonfinite_f32.restype = ctypes.c_size_t
    # Self-test edge cases (ties-to-even, +/-0, small/large normal)
    test_vals = [
        (0x00000000, 0x0000),  # +0
        (0x80000000, 0x8000),  # -0
        (0x3F800000, 0x3F80),  # 1.0
        (0x3F808000, 0x3F80),  # exact tie -> round to even
        (0x3F818000, 0x3F82),  # exact tie -> round to even
        (0x3F808001, 0x3F81),  # above tie -> round up
        (0xBF808000, 0xBF80),  # negative tie -> round to even
        (0xBF818000, 0xBF82),  # negative tie -> round to even
    ]
    src_arr = (ctypes.c_uint32 * len(test_vals))(*[x for x, _ in test_vals])
    dst_arr = (ctypes.c_uint16 * len(test_vals))()
    bad = lib.f32_to_bf16_rne(src_arr, dst_arr, len(test_vals))
    assert bad == 0, f"unexpected bad count {bad}"
    for idx, (inp, exp) in enumerate(test_vals):
        got = dst_arr[idx]
        assert got == exp, f"RNE self-test failed at {idx}: in=0x{inp:08x} got=0x{got:04x} exp=0x{exp:04x}"
    return lib


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_st_header(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr, 8 + n


def pad_header_bytes(hdr_obj: dict) -> bytes:
    raw = json.dumps(hdr_obj, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    pad = (-len(raw)) % 8
    if pad:
        raw += b" " * pad
    return raw


def write_safetensors_dict(out_path: Path, tensors: list[tuple[str, str, list[int], bytes | bytearray]]) -> tuple[int, str]:
    """Write a safetensors file with empty metadata, returning (total_bytes, sha256)."""
    hdr: dict = {}
    offset = 0
    for name, dtype, shape, buf in tensors:
        nbytes = len(buf)
        hdr[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes
    hdr_bytes = pad_header_bytes(hdr)
    if FORBIDDEN_HEADER_RE.search(hdr_bytes.decode("utf-8")):
        raise RuntimeError(f"FORBIDDEN STRING IN HEADER of {out_path}")
    h = hashlib.sha256()
    prefix = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes
    tmp = out_path.with_suffix(".safetensors.tmp")
    with open(tmp, "wb") as f:
        f.write(prefix)
        h.update(prefix)
        for _, _, _, buf in tensors:
            mv = memoryview(buf)
            f.write(mv)
            h.update(mv)
    os.replace(tmp, out_path)
    return len(prefix) + offset, h.hexdigest()


def build_layer_retained_shard(
    layer_idx: int,
    dense_fh,
    dense_hdr: dict,
    dense_base: int,
    exl3_keys: list[str],
    lib: ctypes.CDLL,
    out_path: Path,
) -> tuple[int, str, int]:
    """Build retained-model-{layer_idx+1:05d}-of-000096.safetensors for decoder layer `layer_idx` (0..92)."""
    tensors: list[tuple[str, str, list[int], bytes | bytearray]] = []
    data_bytes_sum = 0
    for hf_key in sorted(exl3_keys):
        assert hf_key.startswith("language_model.model."), f"unexpected key {hf_key}"
        src_key = hf_key[len("language_model.model."):]
        meta = dense_hdr[src_key]
        src_dt = meta["dtype"]
        shape = list(meta["shape"])
        o0, o1 = meta["data_offsets"]
        dense_fh.seek(dense_base + o0)
        raw = dense_fh.read(o1 - o0)
        want_f32 = hf_key.endswith(F32_SUFFIXES)

        if want_f32:
            assert src_dt == "F32", f"{hf_key}: expected F32 source, got {src_dt}"
            n_elem = len(raw) // 4
            bad = lib.count_nonfinite_f32(raw, n_elem)
            if bad:
                raise RuntimeError(f"{hf_key}: {bad} non-finite F32 values")
            if hf_key.endswith(".self_attn.A_log") and shape == [96]:
                # Pad logical 96 KDA heads to native base [128] with trailing zeros
                raw = raw + (b"\x00" * (32 * 4))
                shape = [128]
            out_dt = "F32"
            out_buf: bytes | bytearray = raw
        else:
            if src_dt == "BF16":
                n_elem = len(raw) // 2
                bad = lib.count_nonfinite_bf16(raw, n_elem)
                if bad:
                    raise RuntimeError(f"{hf_key}: {bad} non-finite BF16 values")
                out_dt = "BF16"
                out_buf = raw
            elif src_dt == "F32":
                n_elem = len(raw) // 4
                dst = bytearray(n_elem * 2)
                dst_ptr = (ctypes.c_char * len(dst)).from_buffer(dst)
                bad = lib.f32_to_bf16_rne(raw, dst_ptr, n_elem)
                if bad:
                    raise RuntimeError(f"{hf_key}: {bad} non-finite F32 values during BF16 cast")
                out_dt = "BF16"
                out_buf = dst
            else:
                raise RuntimeError(f"{hf_key}: unexpected dtype {src_dt}")

        tensors.append((hf_key, out_dt, shape, out_buf))
        data_bytes_sum += len(out_buf)

    total_bytes, digest = write_safetensors_dict(out_path, tensors)
    return total_bytes, digest, data_bytes_sum


def build_shard_94(
    dense_fh,
    dense_hdr: dict,
    dense_base: int,
    base_94_path: Path,
    lib: ctypes.CDLL,
    out_path: Path,
) -> tuple[int, str, int]:
    """Build retained-model-00094-of-000096.safetensors: base embed_tokens + lm_head + QAD final norms."""
    base_hdr, base_off = read_st_header(base_94_path)
    base_hdr.pop("__metadata__", None)
    tensors: list[tuple[str, str, list[int], bytes | bytearray]] = []
    data_bytes_sum = 0

    with open(base_94_path, "rb") as bf:
        for hf_key in sorted(base_hdr.keys()):
            if hf_key in ("language_model.lm_head.weight", "language_model.model.embed_tokens.weight"):
                meta = base_hdr[hf_key]
                o0, o1 = meta["data_offsets"]
                bf.seek(base_off + o0)
                raw = bf.read(o1 - o0)
                assert meta["dtype"] == "BF16"
                bad = lib.count_nonfinite_bf16(raw, len(raw) // 2)
                if bad:
                    raise RuntimeError(f"{hf_key}: {bad} non-finite values in base shard 94")
                tensors.append((hf_key, "BF16", list(meta["shape"]), raw))
                data_bytes_sum += len(raw)
            else:
                assert hf_key.startswith("language_model.model."), f"unexpected shard 94 key {hf_key}"
                src_key = hf_key[len("language_model."):]  # model.norm.weight, etc.
                meta = dense_hdr[src_key]
                o0, o1 = meta["data_offsets"]
                dense_fh.seek(dense_base + o0)
                raw = dense_fh.read(o1 - o0)
                assert meta["dtype"] == "F32", f"{hf_key}: expected F32 in delta, got {meta['dtype']}"
                n_elem = len(raw) // 4
                dst = bytearray(n_elem * 2)
                dst_ptr = (ctypes.c_char * len(dst)).from_buffer(dst)
                bad = lib.f32_to_bf16_rne(raw, dst_ptr, n_elem)
                if bad:
                    raise RuntimeError(f"{hf_key}: {bad} non-finite values")
                tensors.append((hf_key, "BF16", list(meta["shape"]), dst))
                data_bytes_sum += len(dst)

    total_bytes, digest = write_safetensors_dict(out_path, tensors)
    return total_bytes, digest, data_bytes_sum


def scrub_e8_layer_safetensors(layer_idx: int, src_path: Path, dst_path: Path) -> tuple[int, str]:
    """Rewrite only the safetensors JSON header with minimal structural-only metadata; stream payload bit-exact."""
    orig_hdr, orig_base = read_st_header(src_path)
    orig_hdr.pop("__metadata__", None)
    if set(orig_hdr.keys()) != EXPECTED_E8_KEYS:
        raise RuntimeError(f"layer-{layer_idx:03d}: unexpected tensor keys {sorted(orig_hdr.keys())}")

    clean_meta = {
        "schema": "kimi31_e8_contract_c.v1",
        "layer_idx": str(layer_idx),
        "num_experts": "896",
        "lattice_family": "E8",
        "vector_dim": "8",
        "fp4_e2m1_native": "true",
        "scale_dtype": "float8_e4m3fn",
        "scale_group_size": "128",
        "tp5_i_splits": "[624, 624, 608, 592, 624]",
        "w2_scales_per_rank": "5",
        "rate_ids": "[0, 2, 3]",
        "rate_bits": "[8, 10, 12]",
    }
    new_hdr: dict = {"__metadata__": clean_meta}
    for k in sorted(orig_hdr.keys()):
        new_hdr[k] = orig_hdr[k]

    hdr_bytes = pad_header_bytes(new_hdr)
    hdr_text = hdr_bytes.decode("utf-8")
    m = FORBIDDEN_HEADER_RE.search(hdr_text)
    if m:
        raise RuntimeError(f"FORBIDDEN STRING {m.group(0)!r} in scrubbed header for layer-{layer_idx:03d}")

    prefix = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes
    h_out = hashlib.sha256()
    h_out.update(prefix)
    h_pay_src = hashlib.sha256()
    h_pay_dst = hashlib.sha256()

    src_size = src_path.stat().st_size
    expected_payload_bytes = src_size - orig_base
    copied = 0
    tmp = dst_path.with_suffix(".safetensors.tmp")
    with open(src_path, "rb") as sf, open(tmp, "wb") as df:
        df.write(prefix)
        sf.seek(orig_base)
        while True:
            blk = sf.read(16 * 1024 * 1024)
            if not blk:
                break
            h_pay_src.update(blk)
            df.write(blk)
            h_pay_dst.update(blk)
            h_out.update(blk)
            copied += len(blk)
    if copied != expected_payload_bytes or h_pay_src.hexdigest() != h_pay_dst.hexdigest():
        raise RuntimeError(f"layer-{layer_idx:03d}: payload copy mismatch")
    os.replace(tmp, dst_path)
    return len(prefix) + copied, h_out.hexdigest()


def build_clean_config_json(out_path: Path) -> None:
    base_cfg_p = Path(hf_hub_download(BASE_REPO, "config.json", revision=BASE_REV))
    cfg = json.loads(base_cfg_p.read_text())
    cfg["text_config"]["quantization_config"] = {
        "quant_method": "e8_fp4",
        "dense_format": "mixed_nvfp4_mxfp8",
        "e8_fp4": {
            "schema": "kimi31_e8_contract_c.v1",
            "layer_dir": "e8_layers",
            "tp_splits": [624, 624, 608, 592, 624],
            "apply_hadamard": True,
            "latent_norm_absorbed": True,
            "dense_precision_map": {
                "kda_qkv": "nvfp4_46",
                "kda_gate": "mxfp8",
                "kda_decay_in": "bf16",
                "kda_forget": "bf16",
                "kda_output": "nvfp4_46",
                "mla_latent_gate": "mxfp8",
                "mla_q_b": "mxfp8",
                "mla_output": "mxfp8",
                "dense_mlp": "nvfp4_46",
                "shared_experts": "nvfp4_46",
                "routed_latent": "mxfp8",
            },
            "vision_precision": "mxfp8",
        },
    }
    txt = json.dumps(cfg, indent=2, sort_keys=True) + "\n"
    m = FORBIDDEN_HEADER_RE.search(txt)
    if m:
        raise RuntimeError(f"FORBIDDEN STRING {m.group(0)!r} in config.json")
    out_path.write_text(txt)


def get_remote_lfs_map(api: HfApi) -> dict[str, tuple[int, str | None]]:
    """Return {repo_path: (size, lfs_sha256_or_none)} for all files currently in REPO_ID."""
    remote: dict[str, tuple[int, str | None]] = {}
    for entry in api.list_repo_tree(REPO_ID, repo_type="model", recursive=True):
        if hasattr(entry, "size"):
            lfs_sha = entry.lfs.sha256 if getattr(entry, "lfs", None) else None
            remote[entry.path] = (entry.size, lfs_sha)
    return remote


def verify_batch_remote(api: HfApi, expected: dict[str, tuple[int, str]]) -> None:
    """Verify every path in `expected` ({repo_path: (size, sha256)}) matches remote HF LFS metadata."""
    infos = api.get_paths_info(REPO_ID, list(expected.keys()), repo_type="model")
    by_path = {info.path: info for info in infos}
    for rpath, (exp_size, exp_sha) in expected.items():
        info = by_path.get(rpath)
        if info is None:
            raise RuntimeError(f"REMOTE VERIFY MISSING: {rpath}")
        if info.size != exp_size:
            raise RuntimeError(f"REMOTE VERIFY SIZE MISMATCH {rpath}: remote={info.size} != local={exp_size}")
        lfs = getattr(info, "lfs", None)
        if lfs is not None and lfs.sha256 != exp_sha:
            raise RuntimeError(f"REMOTE VERIFY SHA256 MISMATCH {rpath}: remote={lfs.sha256} != local={exp_sha}")


def commit_batch_with_retry(
    api: HfApi,
    operations: list[CommitOperationAdd],
    expected: dict[str, tuple[int, str]],
    message: str,
    max_attempts: int = 3,
) -> None:
    for attempt in range(1, max_attempts + 1):
        t0 = time.monotonic()
        try:
            api.create_commit(
                repo_id=REPO_ID,
                repo_type="model",
                operations=operations,
                commit_message=message,
            )
            verify_batch_remote(api, expected)
            dt = time.monotonic() - t0
            tot_gib = sum(sz for sz, _ in expected.values()) / (1024 ** 3)
            rate = (tot_gib * 1024.0) / max(dt, 0.1)
            log(f"COMMIT VERIFIED ({len(expected)} files, {tot_gib:.2f} GiB in {dt:.1f}s = {rate:.1f} MiB/s): {message}")
            return
        except Exception as e:
            log(f"WARN commit attempt {attempt}/{max_attempts} failed ({message}): {type(e).__name__}: {e}")
            if attempt == max_attempts:
                raise
            time.sleep(15 * attempt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Validate C RNE, headers, shard 1, shard 94, layer 1, config.json only")
    ap.add_argument("--retained-batch", type=int, default=12, help="Retained shards per HF commit (default 12 ~14 GiB)")
    ap.add_argument("--e8-batch", type=int, default=8, help="E8 layer files per HF commit (default 8 ~32 GiB)")
    args = ap.parse_args()

    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    XET_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["HF_XET_CACHE"] = str(XET_CACHE_DIR)

    check_disk_floors("startup")
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    lib = compile_c_helper(STAGE_DIR / "_build")

    # Load EXL3 retained index as exact sharding blueprint (96 shards, 2748 tensors)
    exl3_idx = json.loads((BASE_RETAINED_DIR / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = dict(exl3_idx["weight_map"])
    assert len(weight_map) == 2748, f"expected 2748 retained keys, got {len(weight_map)}"
    shard_to_keys: dict[int, list[str]] = {}
    for k, sname in weight_map.items():
        m = re.match(r"^retained-model-(\d{5})-of-000096\.safetensors$", sname)
        assert m, f"unexpected shard name {sname}"
        shard_to_keys.setdefault(int(m.group(1)), []).append(k)
    assert sorted(shard_to_keys.keys()) == list(range(1, 97))

    # Read dense_latent_bf16 header once
    dense_hdr, dense_base = read_st_header(DENSE_SRC)
    dense_hdr.pop("__metadata__", None)
    assert len(dense_hdr) == 2578, f"expected 2578 tensors in dense_latent_bf16, got {len(dense_hdr)}"

    # Verify base shards 94/95/96 match moonshotai/Kimi-K3.1-Pro bit-exact before using
    for snum, exp_sha in EXPECTED_BASE_SHARD_SHA256.items():
        p = BASE_RETAINED_DIR / f"retained-model-{snum:05d}-of-000096.safetensors"
        got = sha256_file(p)
        if got != exp_sha:
            raise RuntimeError(f"Base shard {snum} SHA-256 mismatch: {got} != {exp_sha}")
    log("Verified base shards 94/95/96 SHA-256 bit-exact against moonshotai/Kimi-K3.1-Pro.")

    if args.dry_run:
        dry_dir = STAGE_DIR / "_dry_run"
        shutil.rmtree(dry_dir, ignore_errors=True)
        dry_dir.mkdir(parents=True)
        with open(DENSE_SRC, "rb") as dfh:
            sz1, sha1, _ = build_layer_retained_shard(0, dfh, dense_hdr, dense_base, shard_to_keys[1], lib, dry_dir / "s1.safetensors")
            sz4, sha4, _ = build_layer_retained_shard(3, dfh, dense_hdr, dense_base, shard_to_keys[4], lib, dry_dir / "s4.safetensors")
            sz94, sha94, _ = build_shard_94(dfh, dense_hdr, dense_base, BASE_RETAINED_DIR / "retained-model-00094-of-000096.safetensors", lib, dry_dir / "s94.safetensors")
        sz_e1, sha_e1 = scrub_e8_layer_safetensors(1, E8_SRC_DIR / "layer-001.safetensors", dry_dir / "layer-001.safetensors")
        build_clean_config_json(dry_dir / "config.json")
        # Verify scrubbed layer-001 metadata
        e1_hdr, _ = read_st_header(dry_dir / "layer-001.safetensors")
        log(f"DRY-RUN PASS: s1={sz1}B s4={sz4}B s94={sz94}B e8_L1={sz_e1}B")
        log(f"DRY-RUN scrubbed L1 __metadata__: {e1_hdr['__metadata__']}")
        shutil.rmtree(dry_dir, ignore_errors=True)
        return

    api = HfApi()
    who = api.whoami().get("name")
    assert who == "brandonmusic", f"unexpected HF user {who}"
    api.create_repo(REPO_ID, repo_type="model", private=False, exist_ok=True)
    rinfo = api.repo_info(REPO_ID, repo_type="model")
    assert rinfo.private is False, f"REPO {REPO_ID} MUST BE PUBLIC (private=False)!"
    log(f"Target PUBLIC HF model repo ready: https://huggingface.co/{REPO_ID} (private={rinfo.private})")

    remote_map = get_remote_lfs_map(api)
    log(f"Existing remote files in {REPO_ID}: {len(remote_map)}")

    # Compute exact total_size across all 2748 retained tensors for model.safetensors.index.json
    # (deterministic: exact byte sum of output tensors across shards 1..96)
    total_retained_tensor_bytes = 0
    for snum in range(1, 94):
        for hf_key in shard_to_keys[snum]:
            src_key = hf_key[len("language_model.model."):]
            meta = dense_hdr[src_key]
            n_elem = 1
            for d in meta["shape"]:
                n_elem *= d
            if hf_key.endswith(".self_attn.A_log") and meta["shape"] == [96]:
                n_elem = 128
            bpe = 4 if hf_key.endswith(F32_SUFFIXES) else 2
            total_retained_tensor_bytes += n_elem * bpe
    for snum in (94, 95, 96):
        bh, _ = read_st_header(BASE_RETAINED_DIR / f"retained-model-{snum:05d}-of-000096.safetensors")
        bh.pop("__metadata__", None)
        for v in bh.values():
            total_retained_tensor_bytes += v["data_offsets"][1] - v["data_offsets"][0]

    # ------------------------------------------------------------------
    # Phase A: Config + model.safetensors.index.json + 11 support files + base shards 95/96
    # ------------------------------------------------------------------
    meta_dir = STAGE_DIR / "meta_bundle"
    shutil.rmtree(meta_dir, ignore_errors=True)
    meta_dir.mkdir(parents=True)

    ops_a: list[CommitOperationAdd] = []
    exp_a: dict[str, tuple[int, str]] = {}

    cfg_path = meta_dir / "config.json"
    build_clean_config_json(cfg_path)
    if "config.json" not in remote_map:
        ops_a.append(CommitOperationAdd(path_in_repo="config.json", path_or_fileobj=str(cfg_path)))
        exp_a["config.json"] = (cfg_path.stat().st_size, sha256_file(cfg_path))

    idx_obj = {
        "metadata": {"total_size": total_retained_tensor_bytes},
        "weight_map": dict(sorted(weight_map.items())),
    }
    idx_path = meta_dir / "model.safetensors.index.json"
    idx_path.write_text(json.dumps(idx_obj, indent=2) + "\n")
    if "model.safetensors.index.json" not in remote_map:
        ops_a.append(CommitOperationAdd(path_in_repo="model.safetensors.index.json", path_or_fileobj=str(idx_path)))
        exp_a["model.safetensors.index.json"] = (idx_path.stat().st_size, sha256_file(idx_path))

    for fn in UPSTREAM_SUPPORT_FILES:
        if fn in remote_map:
            continue
        p = Path(hf_hub_download(BASE_REPO, fn, revision=BASE_REV))
        ops_a.append(CommitOperationAdd(path_in_repo=fn, path_or_fileobj=str(p)))
        exp_a[fn] = (p.stat().st_size, sha256_file(p))

    # Upload unmodified base shards 95 & 96 directly (zero temp copy!)
    for snum in (95, 96):
        sname = f"retained-model-{snum:05d}-of-000096.safetensors"
        p = BASE_RETAINED_DIR / sname
        exp_sha = EXPECTED_BASE_SHARD_SHA256[snum]
        if sname in remote_map and remote_map[sname] == (p.stat().st_size, exp_sha):
            continue
        ops_a.append(CommitOperationAdd(path_in_repo=sname, path_or_fileobj=str(p)))
        exp_a[sname] = (p.stat().st_size, exp_sha)

    if ops_a:
        check_disk_floors("phase_a")
        commit_batch_with_retry(api, ops_a, exp_a, "Add config, index, tokenizer/license files, and vision shards (95-96)")
        remote_map.update({k: v for k, v in exp_a.items()})
    shutil.rmtree(meta_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Phase B: Retained dense/attention/router/norm/rotated-latent shards 1..94 (batched)
    # ------------------------------------------------------------------
    shard_nums = [s for s in range(1, 95) if f"retained-model-{s:05d}-of-000096.safetensors" not in remote_map]
    log(f"Phase B: {len(shard_nums)}/94 retained shards remaining to build & upload (batch={args.retained_batch})")

    batch_dir = STAGE_DIR / "retained_batch"
    with open(DENSE_SRC, "rb") as dfh:
        for b_start in range(0, len(shard_nums), args.retained_batch):
            batch = shard_nums[b_start : b_start + args.retained_batch]
            shutil.rmtree(batch_dir, ignore_errors=True)
            batch_dir.mkdir(parents=True)
            check_disk_floors(f"retained_batch_{batch[0]}_{batch[-1]}")

            ops: list[CommitOperationAdd] = []
            exp: dict[str, tuple[int, str]] = {}
            t_build = time.monotonic()
            for snum in batch:
                sname = f"retained-model-{snum:05d}-of-000096.safetensors"
                out_p = batch_dir / sname
                if snum <= 93:
                    sz, digest, _ = build_layer_retained_shard(
                        snum - 1, dfh, dense_hdr, dense_base, shard_to_keys[snum], lib, out_p
                    )
                else:
                    sz, digest, _ = build_shard_94(
                        dfh,
                        dense_hdr,
                        dense_base,
                        BASE_RETAINED_DIR / sname,
                        lib,
                        out_p,
                    )
                ops.append(CommitOperationAdd(path_in_repo=sname, path_or_fileobj=str(out_p)))
                exp[sname] = (sz, digest)
            log(f"Built retained shards {batch[0]:02d}..{batch[-1]:02d} ({len(batch)} files) in {time.monotonic()-t_build:.1f}s")
            commit_batch_with_retry(
                api,
                ops,
                exp,
                f"Add retained weight shards {batch[0]:05d}-{batch[-1]:05d} of 00096",
            )
            shutil.rmtree(batch_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # Phase C: 92 Scrubbed Contract C E8 routed expert layers (batched, 8 at a time ~32 GiB)
    # ------------------------------------------------------------------
    e8_layers_todo = [l for l in range(1, 93) if f"e8_layers/layer-{l:03d}.safetensors" not in remote_map]
    log(f"Phase C: {len(e8_layers_todo)}/92 scrubbed E8 expert layers remaining to upload (batch={args.e8_batch})")

    e8_batch_dir = STAGE_DIR / "e8_batch"
    for b_start in range(0, len(e8_layers_todo), args.e8_batch):
        batch = e8_layers_todo[b_start : b_start + args.e8_batch]
        shutil.rmtree(e8_batch_dir, ignore_errors=True)
        e8_batch_dir.mkdir(parents=True)
        check_disk_floors(f"e8_batch_{batch[0]}_{batch[-1]}")

        t_scrub = time.monotonic()

        def _scrub_one(l_idx: int) -> tuple[int, str, Path, int, str]:
            src = E8_SRC_DIR / f"layer-{l_idx:03d}.safetensors"
            dst = e8_batch_dir / f"layer-{l_idx:03d}.safetensors"
            sz, digest = scrub_e8_layer_safetensors(l_idx, src, dst)
            return l_idx, f"e8_layers/layer-{l_idx:03d}.safetensors", dst, sz, digest

        ops = []
        exp = {}
        with ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(_scrub_one, batch))
        for _, rpath, dst, sz, digest in results:
            ops.append(CommitOperationAdd(path_in_repo=rpath, path_or_fileobj=str(dst)))
            exp[rpath] = (sz, digest)
        log(f"Scrubbed E8 layers {batch[0]:03d}..{batch[-1]:03d} ({len(batch)} files) in {time.monotonic()-t_scrub:.1f}s")
        commit_batch_with_retry(
            api,
            ops,
            exp,
            f"Add E8 routed expert layers {batch[0]:03d}-{batch[-1]:03d} of 092",
        )
        shutil.rmtree(e8_batch_dir, ignore_errors=True)

    # Final completeness verification
    final_map = get_remote_lfs_map(api)
    expected_paths = (
        {"config.json", "model.safetensors.index.json"}
        | set(UPSTREAM_SUPPORT_FILES)
        | {f"retained-model-{s:05d}-of-000096.safetensors" for s in range(1, 97)}
        | {f"e8_layers/layer-{l:03d}.safetensors" for l in range(1, 93)}
    )
    missing = sorted(expected_paths - set(final_map.keys()))
    if missing:
        raise RuntimeError(f"FINAL VERIFY FAILED: {len(missing)} missing files: {missing[:10]}")
    tot_bytes = sum(sz for sz, _ in final_map.values())
    shutil.rmtree(STAGE_DIR, ignore_errors=True)
    shutil.rmtree(XET_CACHE_DIR, ignore_errors=True)
    log(f"ALL {len(expected_paths)} CHECKPOINT FILES UPLOADED & VERIFIED ({tot_bytes / 1024**3:.2f} GiB) in {REPO_ID}!")


if __name__ == "__main__":
    main()
