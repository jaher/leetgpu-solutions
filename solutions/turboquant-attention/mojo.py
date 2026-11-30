# TurboQuant KV attention (LeetGPU #95) — harness target: mojo.
# Runs the sibling Mojo GPU program (turboquant_attention.mojo, compiled
# and executed by `mojo`), reads the printed ok lines and exits nonzero
# if any case failed. The Mojo self-check computes an fp64 host
# reference from the same inputs and compares against the device path.
import subprocess
import sys
from pathlib import Path

_here = Path(__file__).parent


def main() -> None:
    r = subprocess.run(
        ["/tmp/p2env/bin/mojo", str(_here / "turboquant_attention.mojo")],
        capture_output=True,
        text=True,
        timeout=560,
    )
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr[-2000:])
    ok = "all ok" in r.stdout and "FAILED" not in r.stdout
    assert ok, "mojo cases did not all pass"


main()
