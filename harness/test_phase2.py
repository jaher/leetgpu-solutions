#!/usr/bin/env python3
"""Phase-2 harness: run one language's solve for a problem slug against the
CPU reference from the CUDA spec's test-case logic.

Usage: test_phase2.py <lang> <slug> [slug...]

lang: triton | pytorch | mojo

Each problem gets a phase-2 spec module harness/specs2/<slug>.py defining
`cases()` (list of arg dicts) and `check(out, args)` (reference compare).
When specs2/<slug>.py is absent, the fallback is the generic contract:
the spec.py convention is documented in harness/README.md.
"""
import importlib.util
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
P2ENV = os.environ.get("P2ENV", "/tmp/p2env/bin/python")
MOJO = os.environ.get("MOJO_BIN", "/tmp/p2env/bin/mojo")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_case(slug, lang):
    spec_path = os.path.join(HERE, "specs2", f"{slug}.py")
    if not os.path.exists(spec_path):
        print(f"== {slug}: no phase-2 spec (harness/specs2/{slug}.py missing)")
        return False
    spec = load_module(f"p2spec_{slug}", spec_path)
    sol_file = {"triton": "triton.py", "pytorch": "pytorch.py",
                "mojo": "mojo.py"}[lang]
    sol_path = os.path.join(ROOT, "solutions", slug, sol_file)
    if not os.path.exists(sol_path):
        print(f"== {slug}: no {lang} solution yet")
        return False
    if lang == "mojo":
        # mojo problems run via their own .mojo main (self-verifying)
        mojo_file = os.path.join(ROOT, "solutions", slug, f"{_mojo_name(slug)}.mojo")
        if not os.path.exists(mojo_file):
            mojo_file = os.path.join(ROOT, "solutions", slug, f"{slug.replace('-', '_')}.mojo")
        r = subprocess.run([MOJO, mojo_file], capture_output=True, text=True)
        out = r.stdout
        ok = r.returncode == 0 and "all ok" in out
        print(out.rstrip())
        if r.returncode != 0:
            sys.stderr.write(r.stderr[-3000:])
        print(f"== {slug}: mojo {'PASS' if ok else 'FAIL'}")
        return ok
    # triton / pytorch run in the p2env python; spec interface:
    #   cases() -> list of dicts with 'args' (all solve inputs, output buffer
    #   included as the last positional arg, pre-filled with sentinel 777)
    #   check(out_args, args) -> bool
    runner = f"""
import importlib.util, torch
spec = importlib.util.spec_from_file_location('p2spec', {spec_path!r})
sp = importlib.util.module_from_spec(spec); spec.loader.exec_module(sp)
spec2 = importlib.util.spec_from_file_location('p2sol', {sol_path!r})
sol = importlib.util.module_from_spec(spec2); spec2.loader.exec_module(sol)
ok = True
for i, args in enumerate(sp.cases()):
    outs = sol.solve(*args)
    torch.cuda.synchronize()
    if not sp.check(args):
        print('case', i, 'FAIL')
        ok = False
print('PASS' if ok else 'FAIL')
"""
    r = subprocess.run([P2ENV, "-c", runner], capture_output=True, text=True)
    lines = r.stdout.strip().split("\n")
    detail = "\n".join(lines[:-1])
    verdict = lines[-1] if lines else "FAIL"
    if detail:
        print(detail)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-3000:])
    print(f"== {slug}: {lang} {verdict}")
    return verdict == "PASS"


def _mojo_name(slug):
    return slug.replace("-", "_")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    lang, slugs = sys.argv[1], sys.argv[2:]
    fail = 0
    for slug in slugs:
        if not run_case(slug, lang):
            fail = 1
    return fail


if __name__ == "__main__":
    sys.exit(main())
