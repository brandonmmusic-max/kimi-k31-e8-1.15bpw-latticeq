#!/usr/bin/env python3
"""One-use web page for signing the prepared Kimi-K3.1-Pro E8 1.15bpw Flare package from another device.

The publisher key of namespace `brandonmusic` is encrypted with a passphrase held only by the owner.
A passphrase submitted on the page is passed in memory over a pipe to `scripts/pty-passphrase.py`,
never written to disk, logs, arguments, or environment variables.

Usage: sign-page.py ADDRESS PORT ENTRY OUT STATE [KEYDIR]
"""
import html
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

address, port = sys.argv[1], int(sys.argv[2])
entry, out, state_dir = Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
keydir = Path(sys.argv[6]) if len(sys.argv) > 6 else Path("/home/brandonmusic/.config/flare/signing/brandonmusic-20261121b")
scripts = Path(__file__).resolve().parent
tree = os.environ.get("KIMI_DEV_TREE", "/media/brandonmusic/data/kimi31-e8-tp4-offload-20261213")
source = os.environ.get("KIMI_OFFICIAL_SOURCE", "https://huggingface.co/brandonmusic/Kimi-K3.1-Pro-E8-1.15bpw")
LIFETIME, ATTEMPTS = float(os.environ.get("SIGN_PAGE_HOURS", "6")) * 3600, 5

state_dir.mkdir(parents=True, exist_ok=True)
token = secrets.token_hex(16)
url_file = state_dir / "url.txt"
url_file.write_text(f"http://{address}:{port}/{token}\n")
os.chmod(url_file, 0o600)
started = time.time()

_profile = json.loads((keydir / "publisher.json").read_text())
_profile = _profile[0] if isinstance(_profile, list) else _profile
fingerprint = bytes(_profile["public_key"]).hex()[:16] + "..."
lock = threading.Lock()
status = {"state": "idle", "message": "", "began": 0.0, "wrong": 0}
ansi = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def note(text: str) -> None:
    with open(state_dir / "page.log", "a") as handle:
        handle.write(f"{time.strftime('%F %T')} {text}\n")


def tail(path: Path, lines: int = 6) -> str:
    try:
        text = ansi.sub("", path.read_text(errors="replace")).replace("\r", "\n")
    except OSError:
        return ""
    kept = [line.strip() for line in text.split("\n") if line.strip() and not line.startswith("Passphrase for")]
    return "\n".join(kept[-lines:])


def sign(passphrase: str) -> None:
    log = state_dir / "sign.log"
    with open(log, "w") as handle:
        child = subprocess.Popen(
            [
                sys.executable,
                str(scripts / "pty-passphrase.py"),
                tree,
                str(scripts / "kimi31-sign-entry.sh"),
                str(entry),
                str(out),
                str(keydir),
                source,
            ],
            stdin=subprocess.PIPE,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
        assert child.stdin is not None
        child.stdin.write(passphrase.encode() + b"\n")
        child.stdin.close()
        del passphrase
        code = child.wait()
    text = tail(log, 6)
    with lock:
        if code == 0 and (out / "model.safetensors").is_file():
            status.update(state="done", message=text)
            (state_dir / "SIGNED").write_text(f"{out}\n")
            note("signed")
        elif "bad decrypt" in text or "import Ed25519" in text or "wrong passphrase" in text.lower():
            status["wrong"] += 1
            status.update(state="wrong", message="That passphrase does not open the key.")
            note(f"wrong passphrase ({status['wrong']} of {ATTEMPTS})")
        else:
            status.update(state="failed", message=text)
            note(f"signing failed with exit code {code}")


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">{refresh}
<title>Sign Kimi-K3.1-Pro E8 1.15bpw TP=4 Tiered Offload Flare package</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;max-width:40rem;margin:2rem auto;padding:0 1rem;color:#1b1b1b;background:#fafafa}}
h1{{font-size:1.3rem}}code{{background:#eee;padding:0 .25rem;word-break:break-all}}input{{font:inherit;padding:.5rem;width:100%;box-sizing:border-box}}
button{{font:inherit;padding:.6rem 1.2rem;margin-top:.8rem}}.box{{border:1px solid #bbb;background:#fff;padding:1rem;margin:1rem 0}}
pre{{white-space:pre-wrap;word-break:break-word;background:#eee;padding:.6rem}}</style></head><body>
<h1>Sign Kimi-K3.1-Pro E8 1.15bpw TP=4 Tiered Offload Flare package</h1>
<p>Signs prepared TP=4 tiered RAM offload package (<code>gb202-tp4-offload</code>) with publisher key <code>{key}</code> (public key <code>{fingerprint}</code>) on the
server and verifies with Flare. No GPU is used.</p>
<div class="box"><div>Package: <code>{entry}</code></div><div>Repository: <code>{source}</code></div>
<div>Signed copy: <code>{out}</code></div></div>
{body}
</body></html>"""

FORM = """<form method="post" autocomplete="off"><label for="p">Passphrase of the signing key</label>
<input id="p" name="passphrase" type="password" autocomplete="off" autofocus required minlength="16">
<button type="submit">Sign the package</button></form>
<p>The passphrase stays in memory and is written nowhere. Signing takes a few minutes while Flare hashes and verifies
the 425 GiB package; this page refreshes automatically.</p>"""


def body():
    with lock:
        current = dict(status)
    if current["state"] == "running":
        seconds = int(time.time() - current["began"])
        return (
            '<meta http-equiv="refresh" content="5">',
            f"<p><b>Signing, {seconds} seconds so far.</b> Flare is verifying and signing the package. This page refreshes automatically.</p>"
            f"<pre>{html.escape(tail(state_dir / 'sign.log', 3))}</pre>",
        )
    if current["state"] == "done":
        return (
            "",
            f"<p><b>Signed and verified.</b> Automatic upload of the signed core, cards, and anonymous verification will finish without further input. You can close this page.</p>"
            f"<pre>{html.escape(current['message'])}</pre>",
        )
    if current["state"] == "wrong":
        left = ATTEMPTS - current["wrong"]
        return "", f"<p><b>{html.escape(current['message'])}</b> Nothing was written. {left} more tries.</p>" + FORM
    if current["state"] == "failed":
        return "", f"<p><b>Signing failed.</b> Nothing was published.</p><pre>{html.escape(current['message'])}</pre>" + FORM
    return "", FORM


class Handler(BaseHTTPRequestHandler):
    server_version = "sign-page"

    def log_message(self, *arguments):
        pass

    def reply(self, code, text="", location=None):
        data = text.encode()
        self.send_response(code)
        if location:
            self.send_header("Location", location)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != f"/{token}":
            return self.reply(404)
        refresh, content = body()
        self.reply(
            200,
            PAGE.format(
                refresh=refresh,
                entry=html.escape(entry.name),
                source=html.escape(source),
                key=html.escape(keydir.name),
                fingerprint=html.escape(fingerprint),
                out=html.escape(str(out)),
                body=content,
            ),
        )

    def do_POST(self):
        if self.path != f"/{token}":
            return self.reply(404)
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= 4096:
            return self.reply(400)
        fields = parse_qs(self.rfile.read(length).decode("utf-8", "replace"), keep_blank_values=True)
        passphrase = (fields.get("passphrase") or [""])[0]
        with lock:
            if status["state"] in ("running", "done") or status["wrong"] >= ATTEMPTS:
                return self.reply(303, location=f"/{token}")
            status.update(state="running", began=time.time(), message="")
        threading.Thread(target=sign, args=(passphrase,), daemon=True).start()
        del passphrase
        self.reply(303, location=f"/{token}")


server = ThreadingHTTPServer((address, port), Handler)
note(f"listening on {address}:{port} for {entry.name}")


def watchdog():
    while True:
        time.sleep(5)
        with lock:
            done_at = status["state"] == "done"
            exhausted = status["wrong"] >= ATTEMPTS
        if done_at:
            time.sleep(30)
            note("stopping after signature")
            server.shutdown()
            return
        if exhausted:
            note("stopping after max failed attempts")
            server.shutdown()
            return
        if time.time() - started > LIFETIME:
            note("stopping after lifetime expiry")
            server.shutdown()
            return


threading.Thread(target=watchdog, daemon=True).start()
server.serve_forever()
