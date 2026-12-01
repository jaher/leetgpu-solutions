# =====================================================================================
# matrix-multiplication (LeetGPU #2) — Mojo rewrite of the GB10 CUDA kernel
# (solution_sm121.cu), arch suffix in the name per the per-arch convention.
# C(M,K) = A(M,N) @ B(N,K), fp32 row-major; N = contraction dim, K = output width.
#
# WHAT CARRIES OVER FROM THE CUDA FFMA KERNEL (27.49 ms / 15.0 TFLOPS at
# 8192x6144x4096): the single-FMA-pass consume shape — every thread owns an
# 8x8 output micro-tile (64 fp32 accumulators as 8 rows of SIMD[Float32, 8]),
# streams 8 A values + one 8-wide B vector per k step, 64 FMA per step, 2048
# FMA per thread per 32-wide k block. Tile geometry identical: 16x16
# threads/block cover 128x128 outputs; rows on grid Y, cols on X (the Y-axis
# mistake from connected-components #79 must not repeat).
#
# WHAT THE MOJO 1.2 DRIVER PATH CANNOT EXPRESS (established repo-wide —
# phase2-conventions memory, simple-inference/softmax transcripts):
#   - NO shared memory -> no 3-stage cp.async pipeline, no XOR-swizzled /
#     +8-padded smem tiles, no split-at-staging. A and B stream from L1/L2
#     every k step; the CUDA kernel's smem stage gives each A element 32-way
#     and each B element 32-way intra-block reuse, which this kernel pays
#     for in cache bandwidth instead.
#   - NO atomics (int or float) -> the split-K branch of the T55 picker
#     (T53) cannot port; whole-K only, which is the CUDA kernel's default
#     path for large shapes anyway.
#   - NO barriers -> no block-level software pipelining; the k loop is
#     straight-line per thread (the compiler's ILP over the 8 independent
#     accumulator rows is what hides load latency here).
# MEASURED (GB10, 5-rep best, 2026-12-01; bench_sm121.mojo harness —
# full table in transcript-mojo.md):
#   8192x6144x4096 (perf shape): 74.62 ms / 5.53 TFLOPS
#   vs CUDA FFMA kernel (solution_sm121.cu): 27.49 ms / 15.0 TFLOPS (2.7x)
#   vs cuBLAS SGEMM: 28.70 ms / 14.36 TFLOPS (2.6x)
#   vs generic 4x4 scalar Mojo (matrix_multiplication.mojo): 4.48 TF @ 1024^3
#     -> this file: 4.77 TF @ 1024^3 (8x8 SIMD tile + 32B B loads: +6.5%)
# The 5.5 TFLOPS plateau at large shapes IS the no-smem wall: without
# staging, every block re-streams its full A and B slabs from cache every
# k step (6.4 GB each on the perf shape) and the per-thread load chain
# (8 A broadcasts + 1 B vector) has nothing to hide behind — the CUDA
# kernel's 3-stage cp.async pipeline is exactly the missing piece.
#
# Vectorization: B rows are loaded as one 32-byte SIMD[Float32, 8] vector
# per k step (col0 = tx*8 keeps every B and C access 32B-aligned when K%8==0
# and the edge guard holds); A values are scalar broadcasts. The edge path
# falls back to the generic file's scalar bounds-guarded loop — every output
# element written exactly once, no pair-store epilogue to get wrong (the
# CUDA zero-column rule does not apply to scalar-per-element writes).
# =====================================================================================
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


comptime tile = 8   # 8x8 micro-tile: 8 accumulator rows x 8-wide SIMD columns
comptime block_edge = 16  # 16x16 threads -> 128x128 outputs per block


def matmul_ffma8_kernel(a: Pointer[Float32, MutAnyOrigin],
                        b: Pointer[Float32, MutAnyOrigin],
                        c: Pointer[Float32, MutAnyOrigin],
                        m: Int32, n: Int32, k: Int32):
    var row0 = (block_idx.y * block_dim.y + thread_idx.y) * tile
    var col0 = (block_idx.x * block_dim.x + thread_idx.x) * tile

    var full = (row0 + tile <= Int(m)) and (col0 + tile <= Int(k))
    # vec path needs every row offset (gm*K + col0)*4 to be 32B-aligned: K%8==0
    var aligned = (k % 8 == 0)
    if full and aligned:
        # 8 accumulator rows, each SIMD[Float32, 8] — the CUDA kernel's 8x8
        # register tile with the B dimension vectorized (LDS.128 -> 32B loads)
        var acc0 = SIMD[DType.float32, 8](0.0)
        var acc1 = SIMD[DType.float32, 8](0.0)
        var acc2 = SIMD[DType.float32, 8](0.0)
        var acc3 = SIMD[DType.float32, 8](0.0)
        var acc4 = SIMD[DType.float32, 8](0.0)
        var acc5 = SIMD[DType.float32, 8](0.0)
        var acc6 = SIMD[DType.float32, 8](0.0)
        var acc7 = SIMD[DType.float32, 8](0.0)
        var i: Int32 = 0
        var k_i = Int(k)
        while i < n:
            var bvec = b.unsafe_load[8](Int(i) * k_i + Int(col0))
            var a0 = a.unsafe_offset((row0 + 0) * Int(n) + Int(i))[]
            var a1 = a.unsafe_offset((row0 + 1) * Int(n) + Int(i))[]
            var a2 = a.unsafe_offset((row0 + 2) * Int(n) + Int(i))[]
            var a3 = a.unsafe_offset((row0 + 3) * Int(n) + Int(i))[]
            var a4 = a.unsafe_offset((row0 + 4) * Int(n) + Int(i))[]
            var a5 = a.unsafe_offset((row0 + 5) * Int(n) + Int(i))[]
            var a6 = a.unsafe_offset((row0 + 6) * Int(n) + Int(i))[]
            var a7 = a.unsafe_offset((row0 + 7) * Int(n) + Int(i))[]
            acc0 += SIMD[DType.float32, 8](a0) * bvec
            acc1 += SIMD[DType.float32, 8](a1) * bvec
            acc2 += SIMD[DType.float32, 8](a2) * bvec
            acc3 += SIMD[DType.float32, 8](a3) * bvec
            acc4 += SIMD[DType.float32, 8](a4) * bvec
            acc5 += SIMD[DType.float32, 8](a5) * bvec
            acc6 += SIMD[DType.float32, 8](a6) * bvec
            acc7 += SIMD[DType.float32, 8](a7) * bvec
            i += 1
        # stores: one 32B vector per row (aligned by the same K%8 condition)
        c.unsafe_store[8](row0 * k_i + Int(col0), acc0)
        c.unsafe_store[8]((row0 + 1) * k_i + Int(col0), acc1)
        c.unsafe_store[8]((row0 + 2) * k_i + Int(col0), acc2)
        c.unsafe_store[8]((row0 + 3) * k_i + Int(col0), acc3)
        c.unsafe_store[8]((row0 + 4) * k_i + Int(col0), acc4)
        c.unsafe_store[8]((row0 + 5) * k_i + Int(col0), acc5)
        c.unsafe_store[8]((row0 + 6) * k_i + Int(col0), acc6)
        c.unsafe_store[8]((row0 + 7) * k_i + Int(col0), acc7)
    else:
        # edge tile: scalar bounds-guarded path (generic-file convention)
        var row = row0
        while row < Int(m) and row < row0 + tile:
            var col = col0
            while col < Int(k) and col < col0 + tile:
                var acc1: Float32 = Float32(0.0)
                var ii: Int32 = 0
                while ii < n:
                    acc1 += a.unsafe_offset(row * Int(n) + Int(ii))[] * b.unsafe_offset(Int(ii) * Int(k) + col)[]
                    ii += 1
                c.unsafe_offset(row * Int(k) + col)[] = acc1
                col += 1
            row += 1


def main() raises:
    var ctx = DeviceContext()
    print("device: ", ctx.name())
    # correctness sweep: official-spec shapes + edges + a scaled perf proxy;
    # scaled-error rule as in the generic file (fp32 accumulation noise on
    # 100-magnitude products)
    comptime cases = [(2, 2, 2), (1, 3, 1), (2, 3, 1), (5, 3, 1),
                      (8, 6, 10), (32, 8, 16), (128, 64, 96),
                      (256, 192, 128), (512, 384, 256), (64, 70, 72)]
    var rng_state: UInt64 = 0x253253253
    comptime for si in range(len(cases)):
        comptime m = cases[si][0]
        comptime n = cases[si][1]
        comptime k = cases[si][2]
        var asz = m * n
        var bsz = n * k
        var ha = ctx.enqueue_create_host_buffer[DType.float32](asz)
        var hb = ctx.enqueue_create_host_buffer[DType.float32](bsz)
        ctx.synchronize()
        for i in range(asz):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
        for i in range(bsz):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            hb[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
        var da = ctx.enqueue_create_buffer[DType.float32](asz)
        var db = ctx.enqueue_create_buffer[DType.float32](bsz)
        var dc = ctx.enqueue_create_buffer[DType.float32](m * k)
        ctx.enqueue_copy(dst_buf=da, src_buf=ha)
        ctx.enqueue_copy(dst_buf=db, src_buf=hb)
        var gdim = (ceildiv(k, block_edge * tile), ceildiv(m, block_edge * tile))
        ctx.enqueue_function[matmul_ffma8_kernel](
            da, db, dc, Int32(m), Int32(n), Int32(k),
            grid_dim=gdim, block_dim=(block_edge, block_edge))
        var hc = ctx.enqueue_create_host_buffer[DType.float32](m * k)
        ctx.enqueue_copy(dst_buf=hc, src_buf=dc)
        ctx.synchronize()  # enqueue_copy is ASYNC — sync before host reads
        var worst = Float32(0)
        for r in range(m):
            for cc in range(k):
                var want: Float32 = Float32(0.0)
                for i in range(n):
                    want += ha[r * n + i] * hb[i * k + cc]
                var err = hc[r * k + cc] - want
                if err < 0: err = -err
                var scale = want
                if scale < 0: scale = -scale
                var scaled = err / (scale + 1.0)
                if scaled > worst: worst = scaled
        print("case ", si, " m=", m, " n=", n, " k=", k, " worst ", worst)
        if worst > 1e-2:
            print("FAILED")
            return
    print("matrix-multiplication mojo sm121: all ok")
