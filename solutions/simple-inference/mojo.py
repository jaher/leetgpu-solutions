# Simple inference (LeetGPU #41) — Modular Mojo host module for the GB10.
#
# The kernel is simple_inference.mojo (self-verifying main); this module
# drives it for the phase-2 harness. NOTE: the upstream spec passes an
# nn.Module — not expressible in Mojo — so the .mojo main verifies the
# equivalent computation from raw weight/bias pointers, and this module
# (run via test_phase2.py mojo simple-inference) just executes that binary.
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MOJO = os.environ.get("MOJO_BIN", "/tmp/p2env/bin/mojo")


def build_and_run():
    """Compile and run the Mojo kernel binary; returns its printed output."""
    r = subprocess.run([MOJO, os.path.join(HERE, "simple_inference.mojo")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        raise RuntimeError("mojo build/run failed")
    return r.stdout.strip()


if __name__ == "__main__":
    print(build_and_run())
