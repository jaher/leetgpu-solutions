# Fused Residual Add and LayerNorm with Saved Statistics — Mojo
# (LeetGPU #143, hard)

Target: `python3 harness/test_phase2.py mojo
fused-residual-add-layernorm`
(= `mojo solutions/fused-residual-add-layernorm/
fused_residual_add_layernorm.mojo`, self-checked against an fp64 host
reference). Result: **PASS, 6/6 self-check cases** (statement
example, N=1, C=1, random, constant rows (r = 1/√eps), ±1000 means).

## Kernel layout

`fused_kernel2` — thread per row (grid ceil(N/256)): three scalar
fp64 passes over exactly C elements (sum, squared-deviation sum,
write pass) — h recomputed per pass from x+residual (no scratch),
residual_out/mean/rstd/y all written in the final pass.

## Notes

- All device scalars Int32(...); Float64 eps passed as Float64(...).
- The ±1000 case exercises the fp64 mean/var stability requirement.

## Verification

`P2ENV=/tmp/p2env/bin/python bash tests/run_exercise.sh
fused-residual-add-layernorm --skip-cuda` →
`PASS fused-residual-add-layernorm (triton:PASS pytorch:PASS
mojo:PASS)`.
