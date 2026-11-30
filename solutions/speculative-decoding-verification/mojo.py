# Speculative Decoding Verification (LeetGPU #87) — Mojo wrapper. Runs
# the .mojo program (which self-checks against a host reference) and
# reports PASS/FAIL via exit status + stdout.
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MOJO = os.environ.get("MOJO_BIN", "/tmp/p2env/bin/mojo")


def build_and_run():
    r = subprocess.run([MOJO, os.path.join(HERE,
                       "speculative_decoding_verification.mojo")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        raise RuntimeError("mojo build/run failed")
    return r.stdout.strip()
