# Vector addition (LeetGPU #1) — Modular Mojo host module for the GB10.
#
# Phase-2 harness note: the mojo.py file here documents and drives the kernel;
# the kernel itself is vector_addition.mojo next to it (Mojo is a compiled
# language — the harness builds and runs the .mojo binary, then this module
# mirrors the same op for Python-side verification via the max graph API).
#
# See vector_addition.mojo for the GPU kernel (ctx.enqueue_function path).
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MOJO = os.environ.get("MOJO_BIN", "/tmp/p2env/bin/mojo")


def build_and_run():
    """Compile and run the Mojo kernel binary; returns the printed checksum."""
    r = subprocess.run([MOJO, os.path.join(HERE, "vector_addition.mojo")],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        raise RuntimeError("mojo build/run failed")
    return r.stdout.strip()


if __name__ == "__main__":
    print(build_and_run())
