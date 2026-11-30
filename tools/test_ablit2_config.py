#!/usr/bin/env python3
"""ABLIT=2 in scripts/config.sh: the identity it sets, and what it refuses.

Sources config.sh in a clean bash and checks that ABLIT=2 serves SERVED_NAME-abliterated from the directions file prepare.sh
recovers from the ABLIT=1 overlay (a path under HF_CACHE named after both pinned revisions), that a TENSORFOLD_IDENTITIES of your
own takes precedence, that the file's SHA-256 is pinned, and that another checkpoint revision is refused as with ABLIT=1.

Usage: tools/test_ablit2_config.py        (needs bash; no GPU, no Docker, no network)
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def config(env: dict, show: str) -> subprocess.CompletedProcess:
    script = f"source scripts/config.sh && {show}"
    base = {"PATH": os.environ["PATH"], "HOME": "/tmp"}
    return subprocess.run(["bash", "-c", script], cwd=ROOT, env={**base, **env}, capture_output=True, text=True)


def main() -> int:
    fails = 0

    def check(name, ok, detail=""):
        nonlocal fails
        fails += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f": {detail}"))

    got = config({"ABLIT": "2"}, 'echo "$TENSORFOLD_IDENTITIES"').stdout.strip()
    check("ABLIT=2 serves SERVED_NAME-abliterated from the recovered file",
          got == "Qwen3.8-Flash-Next-abliterated=/root/.cache/huggingface/tensorfold-qwen38/ablit-directions-b9ce18a6-c44f5b92.safetensors", got)
    got = config({"ABLIT": "2", "TENSORFOLD_IDENTITIES": "mine=/x.safetensors"}, 'echo "$TENSORFOLD_IDENTITIES"').stdout.strip()
    check("a TENSORFOLD_IDENTITIES of your own takes precedence", got == "mine=/x.safetensors", got)
    got = config({"ABLIT": "0"}, 'echo "${TENSORFOLD_IDENTITIES:-}"').stdout.strip()
    check("ABLIT=0 sets no identity", got == "", got)
    got = config({"ABLIT": "2"}, 'echo "$ABLIT_DIRECTIONS_SHA256"').stdout.strip()
    check("the directions file's SHA-256 is pinned", re.fullmatch(r"[0-9a-f]{64}", got) is not None, got)
    proc = config({"ABLIT": "2", "MODEL_REVISION": "0" * 40}, "true")
    check("ABLIT=2 on another checkpoint revision is refused", proc.returncode != 0 and "fits nvidia/" in proc.stderr, proc.stderr)
    proc = config({"ABLIT": "3"}, "true")
    check("ABLIT=3 is refused", proc.returncode != 0 and "ABLIT must be 0, 1 or 2" in proc.stderr, proc.stderr)

    print("\nall passed" if not fails else f"\n{fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
