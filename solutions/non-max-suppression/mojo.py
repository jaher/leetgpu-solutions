# Non-Maximum Suppression (LeetGPU #117) — harness target: mojo.
# Runs the sibling Mojo GPU program (non_max_suppression.mojo), which
# self-verifies each case against an fp64 host reference.
import subprocess
import sys
from pathlib import Path

_here = Path(__file__).parent


def main() -> None:
    r = subprocess.run(
        ["/tmp/p2env/bin/mojo", str(_here / "non_max_suppression.mojo")],
        capture_output=True,
        text=True,
        timeout=560,
    )
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr[-2000:])
    ok = "all ok" in r.stdout and "FAILED" not in r.stdout
    assert ok, "mojo cases did not all pass"


main()
