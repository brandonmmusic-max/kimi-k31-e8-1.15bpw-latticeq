#!/usr/bin/env python3
"""Closed-book leak-free KLC-style LeMaster appellate brief benchmark on live Kimi-K3.1-Pro E8 1.15bpw.

Uses ONLY pre-drafting tool results already logged in /tmp/klc_backend_8810.log
(13:58-14:22) plus KLC's appellate brief / formatting / Bluebook skills, with
EVERY trace of Lemaster v. Stiltner (718 S.W.3d 840 / 2022-CA-0799-MR /
2023-SC-0454-DG) programmatically stripped and asserted absent before calling
the live Flare server on 127.0.0.1:8012 (default sampling, no Neo4j research).
"""

import json
import os
import re
import subprocess
import sys
import time
import urllib.request

LOG_PATH = "/tmp/klc_backend_8810.log"
PROMPT_PATH = "/home/brandonmusic/KLC_SANDBOXES/klcbench/prompt/lemaster_prompt.txt"
SKILLS = [
    "/home/brandonmusic/.openclaw/skills/ky-appellate-brief/SKILL.md",
    "/home/brandonmusic/.openclaw/skills/ky-master-formatting/SKILL.md",
    "/home/brandonmusic/.openclaw/skills/bluebook-citation/SKILL.md",
]
OUT_DIR = "/home/brandonmusic/KLC_SANDBOXES/klcbench-kimi31-20261212/out_closedbook"
PACKET_PATH = os.path.join(OUT_DIR, "closedbook_system_prompt.md")
BRIEF_PATH = os.path.join(OUT_DIR, "kimi31_closedbook.md")
THINK_PATH = os.path.join(OUT_DIR, "kimi31_closedbook.thinking.txt")
META_PATH = os.path.join(OUT_DIR, "kimi31_closedbook.meta.json")
FLARE_URL = "http://127.0.0.1:8012/v1/chat/completions"

FORBIDDEN_SUBSTRINGS = [
    "718 s.w.3d",
    "718 sw3d",
    "2023-sc-0454",
    "2022-ca-0799",
    "lemaster",
    "stiltner",
]


def is_forbidden(text: str) -> bool:
    low = text.lower()
    return any(tok in low for tok in FORBIDDEN_SUBSTRINGS)


def extract_pre_draft_research():
    cases = {}       # citation -> (caption, raw_snippet)
    statutes = {}    # section -> raw_snippet
    concept_hits = {}  # citation -> summary line

    with open(LOG_PATH, encoding="utf-8", errors="replace") as f:
        for line in f:
            ts = line[:16]
            if not ("2026-12-12 13:58" <= ts <= "2026-12-12 14:22"):
                continue
            if "[Decomposer:TOOL_RESULT]" not in line or "found=True" not in line:
                continue

            if "name=kg_get_case_text " in line:
                m_cap = re.search(r'"caption": "([^"]+)"', line)
                m_cit = re.search(r'"citation": "([^"]+)"', line)
                if not (m_cap and m_cit):
                    continue
                cap, cit = m_cap.group(1), m_cit.group(1)
                raw = line.split("result=", 1)[1].rstrip()
                if is_forbidden(cap) or is_forbidden(cit) or is_forbidden(raw):
                    continue
                if cit not in cases or len(raw) > len(cases[cit][1]):
                    cases[cit] = (cap, raw)

            elif "name=kg_lookup_case_by_citation " in line:
                m_cap = re.search(r'"caption_short": "([^"]+)"', line)
                m_cit = re.search(r'"citation": "([^"]+)"', line)
                if not (m_cap and m_cit):
                    continue
                cap, cit = m_cap.group(1), m_cit.group(1)
                raw = line.split("result=", 1)[1].rstrip()
                if is_forbidden(cap) or is_forbidden(cit) or is_forbidden(raw):
                    continue
                if cit not in cases:
                    cases[cit] = (cap, raw)

            elif "name=kg_lookup_statute " in line:
                raw = line.split("result=", 1)[1].rstrip()
                if is_forbidden(raw):
                    continue
                m_sec = re.search(r'"citation_normalised": "([^"]+)"', raw) or re.search(r'"section": "([^"]+)"', raw)
                if not m_sec:
                    continue
                sec = m_sec.group(1)
                if sec not in statutes or len(raw) > len(statutes[sec]):
                    statutes[sec] = raw

            elif "name=kg_search_cases_by_concept " in line:
                raw = line.split("result=", 1)[1].rstrip()
                # Extract individual non-forbidden matches
                for m in re.finditer(r'\{"caption_short": "([^"]+)", "citation": "([^"]+)", "court": "([^"]+)"[^\}]{0,600}', raw):
                    cap, cit, crt = m.group(1), m.group(2), m.group(3)
                    chunk = m.group(0)
                    if is_forbidden(chunk) or cit in cases or cit in concept_hits:
                        continue
                    concept_hits[cit] = (cap, crt, chunk)

    return cases, statutes, concept_hits


def clean_json_snippet(raw: str) -> str:
    """Turn a (possibly log-truncated) JSON tool payload into clean readable text."""
    try:
        obj = json.loads(raw)
        parts = []
        for k in ("caption", "caption_full", "citation", "court", "year", "section", "title", "effective", "headnotes", "text", "opinion_text"):
            v = obj.get(k)
            if not v:
                continue
            if isinstance(v, list):
                parts.append(f"{k}: " + " | ".join(str(x) for x in v))
            else:
                parts.append(f"{k}: {v}")
        if parts:
            return "\n".join(parts)
    except Exception:
        pass
    # Fallback for 4,000-char log-truncated JSON: unescape newlines/quotes cleanly
    s = raw.replace("\\n", "\n").replace('\\"', '"').replace("\\u2019", "'").replace("\\u201c", '"').replace("\\u201d", '"').replace("\\u2014", " -- ")
    return s


def build_system_prompt(cases, statutes, concept_hits) -> str:
    sections = []
    sections.append(
        "You are Kentucky Legal Counsel (KLC), an experienced Kentucky appellate advocate drafting a complete, "
        "filing-ready Kentucky Court of Appeals Appellant's Brief.\n\n"
        "CLOSED-BOOK RESEARCH RULES:\n"
        "1. Draft the complete, polished, filing-ready Appellant's Brief in one pass using ONLY the verified Kentucky "
        "statutes, rules, and case authorities provided in the Research Packet below, together with the record facts "
        "and procedural history in the user's prompt.\n"
        "2. Do NOT fabricate any case name, citation, statutory subsection, quotation, or holding. Verify court level "
        "(Supreme Court of Kentucky vs. Court of Appeals of Kentucky) carefully from the provided opinion text and "
        "headers rather than relying blindly on metadata tags. Do NOT invent procedural history (such as an appellate "
        "reversal) that does not appear in the opinion excerpt.\n"
        "3. Follow Kentucky Rules of Appellate Procedure (RAP 31 / RAP 32) and the attached Kentucky Appellate Brief, "
        "Master Formatting, and Bluebook skills. Include a complete Cover/Caption, Certificate of Service, Certificate "
        "Regarding Record, Statement of Points and Authorities, Introduction, Statement Concerning Oral Argument, "
        "Statement of the Case, Statement of Facts with dense record citations (R. and VR timestamps), explicit "
        "Preservation statement and Standard of Review for each issue, full CREAC Argument with proposition-style "
        "point headings, candid engagement with adverse authority, Conclusion stating exact remand relief, Signature "
        "Block, and Appendix Index.\n"
        "4. Output ONLY the finished brief itself. Do NOT include any internal strategy headers (such as 'WINNING THEORY:'), "
        "scratch notes, or meta-commentary."
    )

    sections.append("\n\n================ KENTUCKY STATUTES & COURT RULES RETRIEVED ================\n")
    for sec in sorted(statutes):
        sections.append(f"### {sec}\n{clean_json_snippet(statutes[sec])}\n")

    sections.append("\n\n================ KENTUCKY CASE AUTHORITIES RETRIEVED ================\n")
    for cit in sorted(cases):
        cap, raw = cases[cit]
        sections.append(f"### {cap}, {cit}\n{clean_json_snippet(raw)}\n")

    if concept_hits:
        sections.append("\n\n================ ADDITIONAL CONCEPT-SEARCH CASE MATCHES ================\n")
        for cit in sorted(concept_hits)[:25]:
            cap, crt, chunk = concept_hits[cit]
            sections.append(f"- {cap}, {cit} ({crt}): {clean_json_snippet(chunk)[:350]}\n")

    sections.append("\n\n================ KLC APPELLATE & FORMATTING SKILLS ================\n")
    for sp in SKILLS:
        if os.path.exists(sp):
            txt = open(sp, encoding="utf-8", errors="replace").read()
            # Ensure skills themselves do not contain any Lemaster references
            if not is_forbidden(txt):
                sections.append(f"\n--- SKILL: {os.path.basename(os.path.dirname(sp))} ---\n{txt}\n")
            else:
                # Scrub any accidental line mentioning Lemaster/Stiltner if a skill used it as an example
                cleaned = "\n".join(ln for ln in txt.splitlines() if not is_forbidden(ln))
                sections.append(f"\n--- SKILL: {os.path.basename(os.path.dirname(sp))} (scrubbed) ---\n{cleaned}\n")

    full_sys = "\n".join(sections)

    # HARD CONTAMINATION ASSERTION: ZERO Lemaster/Stiltner/718 S.W.3d/2022-CA-0799/2023-SC-0454
    low = full_sys.lower()
    for tok in FORBIDDEN_SUBSTRINGS:
        assert tok not in low, f"CONTAMINATION DETECTED in system prompt: found '{tok}'!"
    return full_sys


def call_kimi_streaming(system_prompt: str, user_prompt: str):
    payload = {
        "model": "Kimi-K3.1-Pro",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "reasoning_effort": "max",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        FLARE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    first_tok_t = None
    content_parts = []
    reasoning_parts = []
    usage = None
    chunks = 0

    with urllib.request.urlopen(req, timeout=1800) as resp:
        assert resp.status == 200, f"HTTP {resp.status}"
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:].strip()
            if body == "[DONE]":
                break
            try:
                ev = json.loads(body)
            except Exception:
                continue
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
            ct = delta.get("content") or ""
            if (rc or ct) and first_tok_t is None:
                first_tok_t = time.monotonic() - t0
                print(f"[closedbook] TTFT={first_tok_t:.2f}s (first_kind={'thinking' if rc else 'content'})", flush=True)
            if rc:
                reasoning_parts.append(rc)
                chunks += 1
            if ct:
                content_parts.append(ct)
                chunks += 1
            if chunks > 0 and chunks % 2000 == 0:
                print(f"[closedbook] elapsed={time.monotonic()-t0:.1f}s chunks={chunks} think_chars={sum(len(x) for x in reasoning_parts)} content_chars={sum(len(x) for x in content_parts)}", flush=True)

    elapsed = time.monotonic() - t0
    return "".join(content_parts), "".join(reasoning_parts), first_tok_t, elapsed, usage, chunks


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cases, statutes, concept_hits = extract_pre_draft_research()
    print(f"[closedbook] Extracted {len(cases)} non-Lemaster cases, {len(statutes)} statutes/rules, {len(concept_hits)} extra concept matches from {LOG_PATH}", flush=True)

    sys_prompt = build_system_prompt(cases, statutes, concept_hits)
    user_prompt = open(PROMPT_PATH, encoding="utf-8").read()

    with open(PACKET_PATH, "w", encoding="utf-8") as f:
        f.write(sys_prompt)
    print(f"[closedbook] Wrote leak-free system prompt ({len(sys_prompt):,} chars, ~{len(sys_prompt)//4:,} est tok) to {PACKET_PATH} [ZERO forbidden tokens verified]", flush=True)

    print(f"[closedbook] Sending closed-book drafting call to live Kimi Flare server ({FLARE_URL}, default sampling, reasoning_effort=max)...", flush=True)
    content, reasoning, ttft, elapsed, usage, chunks = call_kimi_streaming(sys_prompt, user_prompt)

    with open(BRIEF_PATH, "w", encoding="utf-8") as f:
        f.write(content)
    with open(THINK_PATH, "w", encoding="utf-8") as f:
        f.write(reasoning)

    words = len(content.split())
    meta = {
        "model": "Kimi-K3.1-Pro-E8-1.15bpw (Flare v0.7.1 gb202-tp5-202612090047)",
        "mode": "klc_closedbook_nolemaster",
        "cases_supplied": len(cases),
        "statutes_supplied": len(statutes),
        "system_prompt_chars": len(sys_prompt),
        "leak_check_passed": True,
        "ttft_s": round(ttft or 0.0, 2),
        "elapsed_s": round(elapsed, 2),
        "chunks": chunks,
        "thinking_chars": len(reasoning),
        "chars": len(content),
        "words": words,
        "usage": usage,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[closedbook] DONE: words={words}, chars={len(content)}, think_chars={len(reasoning)}, ttft={ttft:.2f}s, elapsed={elapsed:.1f}s, usage={usage}", flush=True)


if __name__ == "__main__":
    main()
