#!/usr/bin/env python3
"""Run a command on a pseudo-terminal and answer its passphrase prompts.

Flare's key commands ask for the passphrase on a terminal and refuse input they cannot hide. This driver gives the
command a terminal of its own, reads the passphrase once from its own standard input (a pipe, so it is in no file,
no argument list and no environment), and types it whenever the command prints a prompt that ends in
"passphrase: " or starts with "Passphrase for". The command's output goes to standard output with the passphrase
removed should it ever appear. The passphrase is not written anywhere by this script.

Usage: printf '%s\n' PASSPHRASE | pty-passphrase.py CWD COMMAND [ARGS...]
"""
import os
import pty
import re
import select
import sys

secret = sys.stdin.readline().rstrip("\n")
if len(secret.encode()) < 16:
    sys.exit("the passphrase must be at least 16 bytes")
cwd, command = sys.argv[1], sys.argv[2:]
pid, master = pty.fork()
if pid == 0:
    os.chdir(cwd)
    os.execvp(command[0], command)
buffer, answered = "", 0
prompt = re.compile(r"(passphrase: |Passphrase for [^\n]*: )$", re.I)
status = None
while True:
    ready, _, _ = select.select([master], [], [], 1.0)
    if ready:
        try:
            chunk = os.read(master, 65536)
        except OSError:
            chunk = b""
        if not chunk:
            break
        text = chunk.decode("utf-8", "replace")
        buffer = (buffer + text)[-4000:]
        sys.stdout.write(text.replace(secret, "[passphrase]"))
        sys.stdout.flush()
        if prompt.search(buffer):
            os.write(master, secret.encode() + b"\n")
            answered += 1
            buffer = ""
    done, code = os.waitpid(pid, os.WNOHANG)
    if done:
        status = code
        # drain what is left
        while select.select([master], [], [], 0.2)[0]:
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            sys.stdout.write(chunk.decode("utf-8", "replace").replace(secret, "[passphrase]"))
        break
if status is None:
    _, status = os.waitpid(pid, 0)
code = os.waitstatus_to_exitcode(status)
print(f"\n[driver] prompts answered: {answered}; exit code: {code}", flush=True)
sys.exit(code)
