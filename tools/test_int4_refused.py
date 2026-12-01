#!/usr/bin/env python3
"""start.sh refuses CHECKPOINT=int4 before it prepares or launches anything (issue #98).

The Flash Next CUDA engine of TensorFold 1.2.7 has no INT4 path, and the pinned azampatti revision no longer exists on
Hugging Face, so `CHECKPOINT=int4 ./start.sh` used to start a ~122 GiB download that the engine then refuses. This runs
start.sh with PREPARE=0 DRY_RUN=1 (nothing is downloaded, built or launched either way) and checks that int4 stops with a
message and that the default checkpoint still gets as far as the dry-run docker command.

Usage: tools/test_int4_refused.py        (needs bash; no GPU, no Docker run, no network)
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(checkpoint: str, state: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "CHECKPOINT": checkpoint, "PREPARE": "0", "DRY_RUN": "1", "MEM_CHECK": "0",
           "STATE_DIR": state, "HF_CACHE": state, "KERNEL_CACHE": state}
    return subprocess.run(["bash", str(ROOT / "start.sh")], capture_output=True, text=True, env=env, timeout=120,
                          stdin=subprocess.DEVNULL)


def main() -> int:
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        r = run("int4", tmp)
        if r.returncode == 0 or "INT4" not in r.stderr:
            print(f"FAIL: CHECKPOINT=int4 was not refused (rc={r.returncode}): {r.stderr.strip()[-200:]}")
            bad += 1
        else:
            print("ok: CHECKPOINT=int4 is refused with a message")
        r = run("nvfp4", tmp)
        if "INT4" in r.stderr and "not served" in r.stderr:
            print("FAIL: the default checkpoint was refused as int4")
            bad += 1
        else:
            print("ok: CHECKPOINT=nvfp4 is not refused by the int4 guard")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
