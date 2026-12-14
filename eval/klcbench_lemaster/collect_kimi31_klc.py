#!/usr/bin/env python3
"""Collect the brief of a KLC-pipeline ('klc') KLCBench arm for Kimi-K3.1-Pro E8 1.15bpw."""

import json
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

APP = Path("/home/brandonmusic/KLC_SANDBOXES/klc-ui-sandbox-20260428-000408/source_snapshot/kentucky_legal_counsel_local")
CONV_DB = APP / "data" / "conversations.db"


def brief_from_sse(sse_path: Path) -> str:
    draft, tokens = "", []
    for line in sse_path.read_text(errors="replace").splitlines():
        if not line.startswith("data:"):
            continue
        raw = line[5:].strip()
        if not raw or raw == "[DONE]":
            continue
        try:
            ev = json.loads(raw)
        except Exception:
            continue
        t = ev.get("type") or ev.get("event")
        if t in ("draft_done", "final", "message", "replace") and isinstance(ev.get("content"), str):
            if len(ev["content"]) > len(draft):
                draft = ev["content"]
        if t in ("token", "text") and isinstance(ev.get("content"), str):
            tokens.append(ev["content"])
        elif isinstance(ev.get("delta"), str):
            tokens.append(ev["delta"])
    joined = "".join(tokens)
    return draft if len(draft) > len(joined) else joined


def brief_from_docx(sse_path: Path) -> str:
    m = re.findall(r'"(?:filename|document|artifact)"\s*:\s*"([^"]+\.docx)"', sse_path.read_text(errors="replace"))
    art = Path.home() / ".klc-artifacts" / m[-1] if m else None
    if art is None or not art.exists():
        return ""
    try:
        from docx import Document

        doc = Document(str(art))
        parts = [p.text for p in doc.paragraphs]
        for tbl in doc.tables:
            for row in tbl.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return "\n".join(parts)
    except Exception:
        return ""


def brief_from_store(since: float, conversation_id: str) -> str:
    if not CONV_DB.exists() or not conversation_id:
        return ""
    cutoff = datetime.fromtimestamp(since, tz=timezone.utc).replace(tzinfo=None).isoformat()
    sql = (
        "SELECT content FROM messages WHERE role='assistant' AND created_at > ? "
        "AND length(content) > 2000 AND conversation_id = ? ORDER BY created_at DESC LIMIT 1"
    )
    try:
        db = sqlite3.connect(f"file:{CONV_DB}?mode=ro", uri=True)
        row = db.execute(sql, [cutoff, conversation_id]).fetchone()
        db.close()
    except Exception:
        return ""
    return (row[0] or "") if row else ""


runs_dir, driver_log, out, t0 = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], float(sys.argv[4])
log = driver_log.read_text(errors="replace") if driver_log.exists() else ""
cm = re.search(r'"conversation_id"\s*:\s*"([0-9a-f-]{16,})"', log)
conv = cm.group(1) if cm else ""
sses = sorted(
    (p for p in runs_dir.rglob("stream.sse") if p.stat().st_size > 0 and p.stat().st_mtime >= t0),
    key=lambda p: p.stat().st_mtime,
)
text, src = "", ""
if sses:
    if not conv:
        m2 = re.search(r'"conversation_id"\s*:\s*"([0-9a-f-]{16,})"', sses[-1].read_text(errors="replace"))
        conv = m2.group(1) if m2 else ""
    a, b = brief_from_sse(sses[-1]), brief_from_docx(sses[-1])
    text, src = (b, "rendered .docx") if len(b) > len(a) else (a, "stream")
if len(text) < 2000:
    s = brief_from_store(t0, conv)
    if len(s) > len(text):
        text, src = s, "conversation store"

grade = {}
for g in sorted(runs_dir.rglob("grade.json"), key=lambda p: p.stat().st_mtime):
    if g.stat().st_mtime >= t0:
        grade = json.loads(g.read_text())

meta = dict(
    model="Kimi-K3.1-Pro-E8-1.15bpw (Flare v0.7.1 gb202-tp5-202612090047)",
    mode="klc",
    pipeline="KLC backend :8810 via sampling-strip proxy :18962 -> :8012, BACKEND_PROFILE glm-5.3, scripts/live_pipeline_grade.py",
    text_source=src,
    conversation_id=conv,
    chars=len(text),
    words=len(text.split()),
    seconds=grade.get("elapsed_s"),
    pipeline_grade={
        k: grade.get(k)
        for k in (
            "passed",
            "grade",
            "failures",
            "warnings",
            "citation_count",
            "kentucky_citation_count",
            "pipeline_b_seen",
            "pipeline_b_fallback_seen",
        )
    },
)
Path(out + ".md").write_text(text, encoding="utf-8")
Path(out + ".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print(json.dumps(meta), flush=True)
