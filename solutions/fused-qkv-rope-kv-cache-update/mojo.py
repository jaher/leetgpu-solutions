# Fused QKV Projection with RoPE and KV Cache Update (LeetGPU #115) —
# harness target: mojo. Runs the sibling Mojo GPU program
# (fused_qkv_rope_kv_cache_update.mojo), which self-verifies each case
# against an fp64 host reference.
import subprocess
import sys
from pathlib import Path

_here = Path(__file__).parent


def main() -> None:
    r = subprocess.run(
        ["/tmp/p2env/bin/mojo",
         str(_here / "fused_qkv_rope_kv_cache_update.mojo")],
        capture_output=True,
        text=True,
        timeout=560,
    )
    sys.stdout.write(r.stdout)
    sys.stderr.write(r.stderr[-2000:])
    ok = "all ok" in r.stdout and "FAILED" not in r.stdout
    assert ok, "mojo cases did not all pass"


main()
