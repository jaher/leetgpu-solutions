# =====================================================================================
# matrix-multiplication (LeetGPU #2) — Mojo rewrite of the GB10 CUDA kernel
# (solution_sm121.cu), arch suffix in the name per the per-arch convention.
# C(M,K) = A(M,N) @ B(N,K), fp32 row-major; N = contraction dim, K = output width.
#
# ROUND-2 CORRECTION (2026-12-01): this file's first cut claimed the Mojo 1.2
# driver path has "no shared memory / no barriers". That was WRONG — the
# probes behind it used Mojo 24.x-era import spellings (`gpu`/`memory`
# modules instead of `max.gpu`/`std.memory`) and misread import errors as
# missing features. Verified live on THIS toolchain: shared memory exists
# (`stack_allocation[..., address_space=AddressSpace.SHARED]`, 66 KB run on
# GB10 with automatic opt-in above the 48 KB default), `barrier()` from
# max.gpu is a real full-block sync, and vectorized smem access works. A
# fully staged variant of this kernel was built and verified correct —
# see solution_sm121_staged.mojo and transcript-mojo.md — but measures 31x
# SLOWER than this no-smem version (0.18 vs 5.5 TFLOPS) on a demonstrated
# compiler scheduling cliff (semantically-identical variants land on either
# side of it; PTX is spill-free on both). Device float atomics remain
# unavailable (Pointer has no atomic_add) so the T55 picker's split-K branch
# still cannot port; whole-K only.
#
# THIS FILE (no smem): every thread owns an 8x8 output micro-tile (64 fp32
# accumulators as 8 rows of SIMD[DType.float32, 8]), streams 8 A values +
# one 8-wide B vector per k step, 64 FMA per step. 16x16 threads cover
# 128x128 outputs; rows on grid Y, cols on X. Without staging, A and B
# stream from L1/L2 every k step — the 5.5 TFLOPS plateau at large shapes
# IS that streaming (the CUDA kernel's smem stage is worth 2.7x here).
#
# MEASURED (GB10, 5-rep best, 2026-12-01; full tables in transcript-mojo.md):
#   8192x6144x4096 (perf shape): 74.62 ms / 5.53 TFLOPS
#   vs CUDA FFMA kernel (solution_sm121.cu): 27.49 ms / 15.0 TFLOPS (2.7x)
#   vs cuBLAS SGEMM: 28.70 ms / 14.36 TFLOPS (2.6x)
#   vs the generic 4x4 scalar Mojo file: 4.48 TF @ 1024^3 -> 4.77 TF here
#
# Toolchain notes (parse-gated, on top of the generic file's list):
# `InlineArray` is not importable in this toolchain (std.inline_array /
# collections / memory paths all fail to resolve — scalars or SIMD vectors
# are the only register arrays); `SIMD[DType.float32, 8]` requires the
# DType.float32 parameter form; `Pointer.load`/`store` are deprecated in
# favor of `unsafe_load`/`unsafe_store` (32B vector forms work, both global
# and shared space); `perf_counter_ns` from `std.time` is the wall clock;
# device buffers can only be filled from same-size-or-larger host buffers
# (enqueue_copy has no offsets — "not enough data in src" otherwise).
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
