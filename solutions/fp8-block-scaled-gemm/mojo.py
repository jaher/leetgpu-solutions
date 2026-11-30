# FP8 Block-Scaled GEMM (LeetGPU #140) — harness target: mojo.
# Runs the sibling Mojo GPU program (fp8_block_scaled_gemm.mojo),
# which self-verifies each case against an fp64 host reference using
# the same E4M3 decode.
import subprocess
import sys
from pathlib import Path

_here = Path(__file__).parent


def main() -> None:
    r = subprocess.run(
        ["/tmp/p2env/bin/mojo", str(_here / "fp8_block_scaled_gemm.mojo")],
        capture_output=True,
        text=True,
        timeout=560,
    )
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr[-2000:])
    ok = "all ok" in r.stdout and "FAILED" not in r.stdout
    assert ok, "mojo cases did not all pass"


main()
