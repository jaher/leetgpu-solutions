# tools/roofline — versioned roofline analysis + auto-recompute

Roofline analysis of all 147 LeetGPU solutions against the GB10 roofs
(273 GB/s memory, 31 TFLOPS FP32 vector; FP4 tensor ~500 TFLOPS as reference,
per `GPU_TECHNIQUES.md`), with a mechanism that **recomputes it automatically
whenever a kernel is optimized**.

## Files
- `roofline-dataset.csv` — the analysis, one row per problem: category, perf
  shape, total FLOPs, DRAM bytes, arithmetic intensity, measured ms, achieved
  GB/s + GFLOPS, % of each roof, verdict, note — plus `basis_commit` (last
  commit that touched `solutions/<slug>/`) and `refreshed_at` (last
  re-measurement). This file is the source of truth; it is versioned.
- `plot.py` — renders `out/roofline-main.png` (log-log roofline scatter) and
  `out/roofline-pct.png` (two-column % of limiting roof, high-res dpi 200).
  Run: `python3 plot.py` (needs matplotlib). Output dir is gitignored.
- `roofline-method.md` — methodology: roof citations, FLOPs/bytes formula
  conventions per category, unplottable list, summary stats.
- `post-commit` + `install-hook.sh` — git hook that flags staleness (below).
- `refresh-prompt-template.md` — prompt used to re-measure stale slugs.
- `ROOFLINE_STALE` (gitignored) — slugs awaiting re-measurement, one per line.

## Auto-recompute mechanism
1. **Flag**: `.git/hooks/post-commit` (install once via `./install-hook.sh`)
   inspects every commit; if it touched `solutions/<slug>/solution*` files,
   the slug is appended to `ROOFLINE_STALE`. Commits whose message contains
   `[roofline-refresh]` are skipped (recursion guard). The hook never blocks
   or fails a commit.
2. **Dispatch**: the OpenClaw automation `leetgpu-roofline-refresh` (every
   30 min) sees a non-empty `ROOFLINE_STALE` and launches the headless
   leetgpu agent with a refresh request built from
   `refresh-prompt-template.md`: re-run each stale slug's `bench.cu` under
   the flock lock, update that CSV row (ms, achieved rates, pcts, basis/
   refreshed commits, provenance note), and commit once with the
   `[roofline-refresh]` marker.
3. **Re-plot + report**: when the agent's log shows `REFRESH-DONE`, the
   automation clears the processed slugs, re-runs `plot.py` on the host, and
   reports the ms deltas to the user.

## Manual operations
- Check staleness: for each row, compare `basis_commit` with
  `git log -1 --format=%h -- solutions/<slug>/`; mismatches are stale.
- Force a refresh: `rm -f tools/roofline/ROOFLINE_STALE; echo <slug> >> tools/roofline/ROOFLINE_STALE`
  (the automation picks it up within 30 min), or run the template prompt
  manually via `claude -p --resume`.
- Re-plot only: `python3 plot.py`.

## Notes
- FLOPs/bytes/AI are shape-derived and do NOT change when a kernel is
  optimized — only `measured_ms`, achieved rates, pcts, and notes are
  refreshed. If a perf shape itself changes, update flops/bytes/ai too.
- Points above 100% of a roof are cache-resident measurements judged against
  the DRAM roof; each is documented in its row's note.
- History lives in git: `git log --oneline --grep 'roofline-refresh'` and the
  note column's `refreshed <date> @ <hash>: <old> -> <new> ms` entries.