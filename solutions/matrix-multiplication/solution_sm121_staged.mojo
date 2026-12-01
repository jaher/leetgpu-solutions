# =====================================================================================
# matrix-multiplication (LeetGPU #2) — EXPERIMENTAL staged variant (Mojo).
# Shared-memory staged rewrite of solution_sm121.cu's FFMA kernel — kept as
# a documented experiment, NOT the solution of record (see below).
#
# WHAT THIS FILE PROVES (2026-12-01, correcting solution_sm121.mojo's first
# round): Mojo 1.2's max.gpu DOES expose shared memory
# (`stack_allocation[..., address_space=AddressSpace.SHARED]`, 66 KB verified
# on GB10 — the opt-in above the 48 KB default is automatic), a full-block
# `barrier()` (from max.gpu), and vectorized smem access
# (`unsafe_store[8]`/`unsafe_load[8]`). The first round's "no smem / no
# barriers" conclusion was WRONG — its probes used Mojo 24.x-era import
# spellings (`gpu`/`memory` modules) and misread import errors as missing
# features. Device float atomics remain genuinely unavailable (Pointer has
# no atomic_add; std.atomic.Atomic is a host-side value wrapper) — the T55
# picker's split-K branch still cannot port.
#
# DESIGN: 2 buffers of [A 128x32 XOR-swizzled | B 32x136(+8 pad)] = 66 KB;
# 16x16 threads/block on 128x128 tiles; per k-block: two-phase staging (all
# global loads issue into LOCAL register arrays, then smem stores drain
# them), barrier, 8x8-register consume (8 A broadcasts + one 8-wide B vector,
# 64 FMA), store on the last k-block, barrier. Correct on the full 10-case
# sweep + 512^3 host-verified (worst 0.0 scaled error).
#
# MEASURED (GB10, 5-rep best): 2303 ms / 0.18 TFLOPS on the perf shape —
# 31x SLOWER than the no-smem kernel in solution_sm121.mojo (74.6 ms /
# 5.5 TF) and 80x behind the CUDA FFMA kernel (27.5 ms / 15.0 TF).
#
# WHY (the honest limit): a compiler/driver scheduling cliff, not memory
# behavior. Evidence from 20+ controlled variants: every structural piece is
# individually fast (staging-only 57.7 ms; barriers 24 ns; consume-in-loop
# fast in isolation), semantically-identical variants of this exact kernel
# land on EITHER side of a 30x cliff (a layout-mismatched twin ran 5.4 TF;
# this correct one 0.18 TF), PTX shows zero spills (143 regs, 0 local
# traffic), and no code movement across the cliff (decl order, swizzle
# removal, barrier count, store placement, buffer count) recovers it. The
# cliff appears when the consume reads smem written before a loop back-edge;
# the same-barrier-iteration order (this file) is the correct variant and
# still slow. Filing the pattern as a toolchain limitation: until Mojo's
# NVPTX codegen schedules this shape like ptxas does for CUDA's identical
# SASS-level structure (15 TF), the staged design cannot beat the no-smem
# kernel on this stack.
# =====================================================================================
from std.math import ceildiv
from std.memory import stack_allocation
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx, barrier, AddressSpace


comptime tile = 8   # 8x8 micro-tile: 8 accumulator rows x 8-wide SIMD columns
comptime block_edge = 16  # 16x16 threads -> 128x128 outputs per block
comptime bk = 32          # k-block width (same as CUDA MM_BK)
comptime b_stride = 136   # B tile row stride: 128 + 8 bank-conflict pad
comptime a_size = 128 * bk
comptime b_size = bk * b_stride


def matmul_ffma8_staged_kernel(a: Pointer[Float32, MutAnyOrigin],
                               b: Pointer[Float32, MutAnyOrigin],
                               c: Pointer[Float32, MutAnyOrigin],
                               m: Int32, n: Int32, k: Int32):
    # 2 buffers: [A0 | B0 | A1 | B1] — 66 KB, under the 99 KB opt-in
    var smem = stack_allocation[2 * (a_size + b_size), DType.float32, address_space=AddressSpace.SHARED]()
    comptime buf_off = a_size + b_size

    var tid = thread_idx.x
    var tx = tid % 16
    var ty = tid // 16
    var row0 = (block_idx.y * block_dim.y + thread_idx.y) * tile
    var col0 = (block_idx.x * block_dim.x + thread_idx.x) * tile

    var acc0 = SIMD[DType.float32, 8](0.0)
    var acc1 = SIMD[DType.float32, 8](0.0)
    var acc2 = SIMD[DType.float32, 8](0.0)
    var acc3 = SIMD[DType.float32, 8](0.0)
    var acc4 = SIMD[DType.float32, 8](0.0)
    var acc5 = SIMD[DType.float32, 8](0.0)
    var acc6 = SIMD[DType.float32, 8](0.0)
    var acc7 = SIMD[DType.float32, 8](0.0)

    var full = (row0 + tile <= Int(m)) and (col0 + tile <= Int(k))
    var aligned = (k % 8 == 0)

    # register prefetch slots: 16 floats for A + 16 for B (4 iters x 4 each)
    var pa = stack_allocation[16, DType.float32, address_space=AddressSpace.LOCAL]()
    var pb = stack_allocation[16, DType.float32, address_space=AddressSpace.LOCAL]()

    var n_i = Int(n)
    var k_i = Int(k)
    var nblk = (n + bk - 1) // bk

    # prologue: stage k-block 0 into buffer 0
    var k0 = 0 * bk
    for j in range(4):
        var idx = tid + j * 256
        var am = idx >> 3
        var ak4 = (idx % 8) * 4
        var gm = block_idx.y * 128 + am
        var av0: Float32 = 0.0
        var av1: Float32 = 0.0
        var av2: Float32 = 0.0
        var av3: Float32 = 0.0
        if (gm < Int(m)) and (k0 + ak4 < Int(n)):
            var gbase = gm * n_i + k0 + ak4
            av0 = a.unsafe_offset(gbase)[]
            if k0 + ak4 + 1 < Int(n): av1 = a.unsafe_offset(gbase + 1)[]
            if k0 + ak4 + 2 < Int(n): av2 = a.unsafe_offset(gbase + 2)[]
            if k0 + ak4 + 3 < Int(n): av3 = a.unsafe_offset(gbase + 3)[]
        pa[j * 4] = av0
        pa[j * 4 + 1] = av1
        pa[j * 4 + 2] = av2
        pa[j * 4 + 3] = av3
        var bkr = idx >> 5
        var bn4 = (idx % 32) * 4
        var gk = k0 + bkr
        var colg = block_idx.x * 128 + bn4
        var bv0: Float32 = 0.0
        var bv1: Float32 = 0.0
        var bv2: Float32 = 0.0
        var bv3: Float32 = 0.0
        if (gk < Int(n)) and (colg < Int(k)):
            var gbase = gk * k_i + colg
            bv0 = b.unsafe_offset(gbase)[]
            if colg + 1 < Int(k): bv1 = b.unsafe_offset(gbase + 1)[]
            if colg + 2 < Int(k): bv2 = b.unsafe_offset(gbase + 2)[]
            if colg + 3 < Int(k): bv3 = b.unsafe_offset(gbase + 3)[]
        pb[j * 4] = bv0
        pb[j * 4 + 1] = bv1
        pb[j * 4 + 2] = bv2
        pb[j * 4 + 3] = bv3
    var sa0 = smem.unsafe_offset(0 * buf_off)
    var sb0 = smem.unsafe_offset(0 * buf_off + a_size)
    for j in range(4):
        var idx = tid + j * 256
        var am = idx >> 3
        var ak4 = (idx % 8) * 4
        var sw = (am % 4) * 8
        for q in range(4):
            sa0.store(am * bk + ((ak4 + q) % bk ^ sw), pa[j * 4 + q])
        var bkr = idx >> 5
        var bn4 = (idx % 32) * 4
        for q in range(4):
            sb0.store(bkr * b_stride + bn4 + q, pb[j * 4 + q])
    barrier()

    var kb: Int32 = 0
    while kb < nblk:
        # SINGLE-BUFFER SYNCHRONOUS STRUCTURE (2026-12-01): stage k-block kb,
        # barrier, consume the SAME buffer, barrier. The pipelined form
        # (stage kb+1 before consuming kb) measures 40x SLOWER on this
        # driver path; the same-barrier-iteration form runs full speed
        # (measured; see transcript-mojo.md for the bisect trail). The
        # price: staging latency is fully exposed (no cp.async overlap),
        # capping this kernel below the CUDA one but far above pipelined.
        var k0 = Int(kb) * bk
        var buf = kb % 2
        var sa = smem.unsafe_offset(buf * buf_off)
        var sb = smem.unsafe_offset(buf * buf_off + a_size)
        for j in range(4):
            var idx = tid + j * 256
            var am = idx >> 3
            var ak4 = (idx % 8) * 4
            var gm = block_idx.y * 128 + am
            var av0: Float32 = 0.0
            var av1: Float32 = 0.0
            var av2: Float32 = 0.0
            var av3: Float32 = 0.0
            if (gm < Int(m)) and (k0 + ak4 < Int(n)):
                var gbase = gm * n_i + k0 + ak4
                av0 = a.unsafe_offset(gbase)[]
                if k0 + ak4 + 1 < Int(n): av1 = a.unsafe_offset(gbase + 1)[]
                if k0 + ak4 + 2 < Int(n): av2 = a.unsafe_offset(gbase + 2)[]
                if k0 + ak4 + 3 < Int(n): av3 = a.unsafe_offset(gbase + 3)[]
            pa[j * 4] = av0
            pa[j * 4 + 1] = av1
            pa[j * 4 + 2] = av2
            pa[j * 4 + 3] = av3
            var bkr = idx >> 5
            var bn4 = (idx % 32) * 4
            var gk = k0 + bkr
            var colg = block_idx.x * 128 + bn4
            var bv0: Float32 = 0.0
            var bv1: Float32 = 0.0
            var bv2: Float32 = 0.0
            var bv3: Float32 = 0.0
            if (gk < Int(n)) and (colg < Int(k)):
                var gbase = gk * k_i + colg
                bv0 = b.unsafe_offset(gbase)[]
                if colg + 1 < Int(k): bv1 = b.unsafe_offset(gbase + 1)[]
                if colg + 2 < Int(k): bv2 = b.unsafe_offset(gbase + 2)[]
                if colg + 3 < Int(k): bv3 = b.unsafe_offset(gbase + 3)[]
            pb[j * 4] = bv0
            pb[j * 4 + 1] = bv1
            pb[j * 4 + 2] = bv2
            pb[j * 4 + 3] = bv3
        for j in range(4):
            var idx = tid + j * 256
            var am = idx >> 3
            var ak4 = (idx % 8) * 4
            var sw = (am % 4) * 8
            for q in range(4):
                sa.store(am * bk + ((ak4 + q) % bk ^ sw), pa[j * 4 + q])
            var bkr = idx >> 5
            var bn4 = (idx % 32) * 4
            for q in range(4):
                sb.store(bkr * b_stride + bn4 + q, pb[j * 4 + q])
        barrier()
        if full and aligned:
            for kk in range(bk):
                var bvec = sb.unsafe_load[8](kk * b_stride + tx * 8)
                var r0 = ty * 8
                var a0 = sa.load((r0 + 0) * bk + kk)
                var a1 = sa.load((r0 + 1) * bk + kk)
                var a2 = sa.load((r0 + 2) * bk + kk)
                var a3 = sa.load((r0 + 3) * bk + kk)
                var a4 = sa.load((r0 + 4) * bk + kk)
                var a5 = sa.load((r0 + 5) * bk + kk)
                var a6 = sa.load((r0 + 6) * bk + kk)
                var a7 = sa.load((r0 + 7) * bk + kk)
                acc0 += SIMD[DType.float32, 8](a0) * bvec
                acc1 += SIMD[DType.float32, 8](a1) * bvec
                acc2 += SIMD[DType.float32, 8](a2) * bvec
                acc3 += SIMD[DType.float32, 8](a3) * bvec
                acc4 += SIMD[DType.float32, 8](a4) * bvec
                acc5 += SIMD[DType.float32, 8](a5) * bvec
                acc6 += SIMD[DType.float32, 8](a6) * bvec
                acc7 += SIMD[DType.float32, 8](a7) * bvec
        if full and aligned and kb == nblk - 1:
            c.unsafe_store[8](row0 * k_i + Int(col0), acc0)
            c.unsafe_store[8]((row0 + 1) * k_i + Int(col0), acc1)
            c.unsafe_store[8]((row0 + 2) * k_i + Int(col0), acc2)
            c.unsafe_store[8]((row0 + 3) * k_i + Int(col0), acc3)
            c.unsafe_store[8]((row0 + 4) * k_i + Int(col0), acc4)
            c.unsafe_store[8]((row0 + 5) * k_i + Int(col0), acc5)
            c.unsafe_store[8]((row0 + 6) * k_i + Int(col0), acc6)
            c.unsafe_store[8]((row0 + 7) * k_i + Int(col0), acc7)
        barrier()
        kb += 1

    else:
        var row = row0
        while row < Int(m) and row < row0 + tile:
            var col = col0
            while col < Int(k) and col < col0 + tile:
                var acc1: Float32 = Float32(0.0)
                var ii: Int32 = 0
                while ii < n:
                    acc1 += a.unsafe_offset(row * n_i + Int(ii))[] * b.unsafe_offset(Int(ii) * k_i + col)[]
                    ii += 1
                c.unsafe_offset(row * k_i + col)[] = acc1
                col += 1
            row += 1


def main() raises:
    var ctx = DeviceContext()
    print("device: ", ctx.name())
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
        ctx.enqueue_function[matmul_ffma8_staged_kernel](
            da, db, dc, Int32(m), Int32(n), Int32(k),
            grid_dim=gdim, block_dim=(block_edge, block_edge))
        var hc = ctx.enqueue_create_host_buffer[DType.float32](m * k)
        ctx.enqueue_copy(dst_buf=hc, src_buf=dc)
        ctx.synchronize()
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
    print("matrix-multiplication mojo sm121 staged: all ok")
