# Categorical cross-entropy loss (LeetGPU #25) — Modular Mojo host module
# for the GB10.
#
# The kernel is categorical_cross_entropy_loss.mojo (self-verifying main);
# this module drives it for the phase-2 harness (same pattern as the other
# mojo.py files).
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MOJO = os.environ.get("MOJO_BIN", "/tmp/p2env/bin/mojo")


def build_and_run():
    """Compile and run the Mojo kernel binary; returns its printed output."""
    r = subprocess.run([MOJO, os.path.join(HERE,
                        "categorical_cross_entropy_loss.mojo")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        raise RuntimeError("mojo build/run failed")
    return r.stdout.strip()


if __name__ == "__main__":
    print(build_and_run())
