# PyTorch Transcript — INT4 Weight-Only Quantized MatMul (LeetGPU #81, medium)

## Goal

Phase-2 pure-PyTorch port of W4A16 GEMM (no custom CUDA): unpack the
packed int4 weights, dequantize group-wise, fp16 matmul, write y.

## Design

Five ops: unpack high/low nibbles with shifts (`(w_q.int() >> 4) & 0xF`
for even k, `w_q & 0xF` for odd k), interleave back to k order with
`torch.stack([hi, lo], dim=-1).reshape(N, K)`, dequantize
`(nib - 8).half() * scales.repeat_interleave(group_size, dim=1)`, matmul
`x @ w.t()` in fp16 (native torch fp16 GEMM, fp32 accumulate on tensor
cores), `y.copy_()`. The int32 upcast before shifting is required —
uint8 shifts mask into surprises in torch.

## Development

### Attempt 1: passed first try

The spec2 reference (fp64, same unpack math vectorized) and the solve
agree at the harness tolerances on all 7 shapes including the G=K
single-scale-per-row case. NaN-prefilled y catches unwritten outputs.

## Result

PASS all 7 shapes. Files: solutions/int4-matmul/pytorch.py. Verified
with harness/test_phase2.py pytorch int4-matmul.
