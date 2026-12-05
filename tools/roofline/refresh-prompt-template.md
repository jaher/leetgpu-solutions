Roofline refresh task. Stale slugs (solution kernels changed since last
measurement):

{{SLUGS}}

For EACH slug, in order:
1. Rebuild + run solutions/<slug>/bench.cu under
   `flock /workspace/.git/gb10-bench.lock -c "..."` (nvcc -O2 -arch=sm_121,
   the bench's standard build), capture the best ms at the perf shape.
2. Update that row in /workspace/tools/roofline/roofline-dataset.csv:
   measured_ms; achieved_gflops = flops/(ms*1e6); achieved_gbps = bytes/(ms*1e6);
   pct_mem = achieved_gbps/273*100; pct_compute = achieved_gflops/31000*100;
   append to note: "refreshed <YYYY-MM-DD> @ <short-hash>: <old-ms> -> <new-ms> ms".
   Set basis_commit AND refreshed_at for the row to
   `git log -1 --format=%h -- solutions/<slug>/` output.
   Do NOT touch flops/bytes/ai/category unless the perf shape itself changed.
3. ONE commit for all updated rows; message MUST start with "[roofline-refresh] "
   (the post-commit hook skips this marker to avoid a recursion loop).
CSV + commit only — no transcript edits, no git push. If a bench fails to
build/run, keep the old row values, note "REFRESH-FAILED: <reason>" in the
note column, and continue.
When every slug is done, reply with exactly one line: REFRESH-DONE
