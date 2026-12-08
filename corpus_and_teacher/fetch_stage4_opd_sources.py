#!/usr/bin/env python3
"""Download minimal disjoint tail shards / HTTP Range slices for Stage 4 OPD prompts.

Uses public ungated Hugging Face resolve endpoints only (no credentials).
Writes strictly into ephemeral /mnt/nvme/scratch/stage4_src_cache/.
"""
import concurrent.futures
import os
import time
import urllib.request
from typing import Optional, Tuple

OUT_DIR = "/mnt/nvme/scratch/stage4_src_cache"

# (local_name, hf_dataset_repo, hf_path, byte_range_or_None)
# Tail shards and high byte offsets guarantee strict disjointness from Wave 1 / Stage 2 Wave 2 / Stage 3 / Replay W4.
TARGETS = [
    # 1. Agentic + Tool Calling (35%)
    ("agentic_v4_tool.jsonl", "nvidia/Nemotron-SFT-Agentic-v4", "data/tool_calling.jsonl", (8500000000, 8850000000)),
    ("agentic_v4_know.jsonl", "nvidia/Nemotron-SFT-Agentic-v4", "data/knowledge_agent.jsonl", (6800000000, 7050000000)),
    ("agentic_v1_tool.jsonl", "nvidia/Nemotron-Agentic-v1", "data/tool_calling.jsonl", (4200000000, 4450000000)),
    ("agentic_v1_inter.jsonl", "nvidia/Nemotron-Agentic-v1", "data/interactive_agent.jsonl", (300000000, 448000000)),
    ("term_mixed_debug.parquet", "nvidia/Nemotron-Terminal-Corpus", "synthetic_tasks/skill_based/mixed/debugging/data_filtered.parquet", None),
    ("term_mixed_sec.parquet", "nvidia/Nemotron-Terminal-Corpus", "synthetic_tasks/skill_based/mixed/security/data_filtered.parquet", None),
    ("term_mixed_file.parquet", "nvidia/Nemotron-Terminal-Corpus", "synthetic_tasks/skill_based/mixed/file_operations/data_filtered.parquet", None),
    ("term_mixed_ds.parquet", "nvidia/Nemotron-Terminal-Corpus", "synthetic_tasks/skill_based/mixed/data_science/data_filtered.parquet", None),
    ("term_mixed_dp.parquet", "nvidia/Nemotron-Terminal-Corpus", "synthetic_tasks/skill_based/mixed/data_processing/data_filtered.parquet", None),
    ("term_mixed_sci.parquet", "nvidia/Nemotron-Terminal-Corpus", "synthetic_tasks/skill_based/mixed/scientific_computing/data_filtered.parquet", None),
    ("term_med_sysadmin.parquet", "nvidia/Nemotron-Terminal-Corpus", "synthetic_tasks/skill_based/medium/system_administration/data_filtered.parquet", None),

    # 2. Multi-turn SWE / Repo Debugging (25%)
    ("swe_v3_093.parquet", "nvidia/Nemotron-SFT-SWE-v3", "data/train-00093-of-00096.parquet", None),
    ("swe_v3_095.parquet", "nvidia/Nemotron-SFT-SWE-v3", "data/train-00095-of-00096.parquet", None),
    ("open_swe_tail.parquet", "nvidia/Open-SWE-Traces", "data/sweagent/qwen38_flash_next/swe-rebench-v2/train-00007-of-00008.parquet", None),
    ("open_swe_cc_tail.parquet", "nvidia/Open-SWE-Traces", "data/claudecode/qwen38_27b/scale-swe/train-00006-of-00007.parquet", None),
    ("swe_zero_063.parquet", "nvidia/SWE-Zero-openhands-trajectories", "data/train-00063-of-00064.parquet", None),
    ("swe_zero_062.parquet", "nvidia/SWE-Zero-openhands-trajectories", "data/train-00062-of-00064.parquet", None),

    # 3. Long-Context & Public Legal Reasoning (15% - ZERO private/kentucky data!)
    ("longctx_tail.jsonl", "nvidia/Nemotron-SFT-Long-Context-Transduction-v1", "data/train.jsonl", (820000000, 1220000000)),
    ("legal_ecfr_qa_3.parquet", "nvidia/Nemotron-Pretraining-Legal-v1", "Nemotron-Pretraining-Legal-eCFR-QA/part_000003.parquet", None),
    ("legal_cuad.parquet", "nvidia/Nemotron-Pretraining-Legal-v1", "Nemotron-Pretraining-Legal-LegalBench-CUAD-v2/part_000000.parquet", None),
    ("legal_caselaw_sum.parquet", "nvidia/Nemotron-Pretraining-Legal-v1", "Nemotron-Pretraining-Legal-Case-Law-Summary/part_000000.parquet", None),
    ("legal_func_dec.parquet", "nvidia/Nemotron-Pretraining-Legal-v1", "Nemotron-Pretraining-Legal-Function-Of-Decision/part_000000.parquet", None),
    ("legal_ny_ethics.parquet", "nvidia/Nemotron-Pretraining-Legal-v1", "Nemotron-Pretraining-Legal-NYCourts-Judicial-Ethics-Opinions/part_000000.parquet", None),
    ("legal_tosdr_qa.parquet", "nvidia/Nemotron-Pretraining-Legal-v1", "Nemotron-Pretraining-Legal-ToSDR-QA/part_000000.parquet", None),

    # 4. Hard Math & Coding (15%)
    ("math_v4_011.parquet", "nvidia/Nemotron-SFT-Math-v4", "data/train-00011-of-00012.parquet", None),
    ("code_py_tail.jsonl", "nvidia/Nemotron-SFT-Competitive-Programming-v2", "data/competitive_programming_python_01.jsonl", (20000000000, 20150000000)),
    ("code_cpp_tail.jsonl", "nvidia/Nemotron-SFT-Competitive-Programming-v2", "data/competitive_programming_cpp_01.jsonl", (20000000000, 20150000000)),
    ("code_exercism_tail.jsonl", "nvidia/Nemotron-SFT-Competitive-Programming-v2", "data/exercism.jsonl", (550000000, 685000000)),

    # 5. Chat / IF / Safety / Multilingual (10%)
    ("if_tail.jsonl", "nvidia/Nemotron-SFT-Instruction-Following-Chat-v3", "data/instruction_following.jsonl", (2600000000, 2750000000)),
    ("chat_tail.jsonl", "nvidia/Nemotron-SFT-Instruction-Following-Chat-v3", "data/chat.jsonl", (14500000000, 14650000000)),
    ("safety_tail.jsonl", "nvidia/Nemotron-SFT-Safety-v2", "data/train.jsonl", (400000000, 575000000)),
    ("multi_ja_code.jsonl", "nvidia/Nemotron-SFT-Multilingual-v2", "ultra-v3_code_ja_translated_final.jsonl", (1100000000, 1220000000)),
    ("multi_ja_stem.jsonl", "nvidia/Nemotron-SFT-Multilingual-v2", "ultra-v3_stem_ja_translated_postedit_final.jsonl", None),
    ("multi_cs_wiki3.parquet", "wikimedia/wikipedia", "20231101.cs/train-00003-of-00004.parquet", None),
]


def fetch_one(item: Tuple[str, str, str, Optional[Tuple[int, int]]]) -> Tuple[str, int, float]:
    local_name, repo, hf_path, brange = item
    dst = os.path.join(OUT_DIR, local_name)
    if os.path.exists(dst) and os.path.getsize(dst) > 100000:
        return (local_name, os.path.getsize(dst), 0.0)
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{hf_path}"
    headers = {"User-Agent": "Mozilla/5.0"}
    if brange is not None:
        headers["Range"] = f"bytes={brange[0]}-{brange[1]}"
    t0 = time.time()
    tmp = dst + ".tmp"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(4 * 1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    # Trim partial first/last lines on HTTP Range JSONL slices so every line is valid JSON
    if brange is not None and local_name.endswith(".jsonl"):
        with open(tmp, "rb") as f:
            raw = f.read()
        first_nl = raw.find(b"\n")
        last_nl = raw.rfind(b"\n")
        if first_nl != -1 and last_nl > first_nl:
            with open(tmp + ".clean", "wb") as f:
                f.write(raw[first_nl + 1 : last_nl + 1])
            os.replace(tmp + ".clean", tmp)
    os.replace(tmp, dst)
    sz = os.path.getsize(dst)
    return (local_name, sz, time.time() - t0)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    total_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(fetch_one, it): it[0] for it in TARGETS}
        for fut in concurrent.futures.as_completed(futs):
            name = futs[fut]
            try:
                fn, sz, dt = fut.result()
                total_bytes += sz
                print(f"[fetch] {fn:28s}: {sz/1e6:7.1f} MB ({dt:4.1f}s)", flush=True)
            except Exception as e:
                print(f"[fetch] FAIL {name}: {e}", flush=True)
                raise
    print(f"[fetch] ALL {len(TARGETS)} sources fetched: {total_bytes/1e9:.2f} GB in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
