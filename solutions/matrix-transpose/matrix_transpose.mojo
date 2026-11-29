# Matrix transpose (LeetGPU #3) — Modular Mojo GPU kernel on the GB10.
# output(cols, rows) = transpose(input(rows, cols)), fp32. Mojo 1.2.0.
# Kernel: one thread per output element reading input with a column stride
# (the transposing access). Tiled 2D register staging isn't expressible in
# this pointer-kernel style without smem, so the L2 absorbs the strided side
# — same structure as the phase-1 16x16 padded-smem kernel minus the smem.
from std.math import ceildiv
from max.gpu.host import DeviceContext
from max.gpu import block_dim, block_idx, thread_idx


def transpose_kernel(inp: Pointer[Float32, MutAnyOrigin],
                     dst: Pointer[Float32, MutAnyOrigin],
                     rows: Int32, cols: Int32):
    # output is (cols, rows): oc in [0, cols), or in [0, rows)
    var oc = block_idx.x * block_dim.x + thread_idx.x
    var orow = block_idx.y * block_dim.y + thread_idx.y
    if oc < Int(cols) and orow < Int(rows):
        dst.unsafe_offset(oc * Int(rows) + orow)[] = \
            inp.unsafe_offset(orow * Int(cols) + oc)[]


def main() raises:
    var ctx = DeviceContext()
    # correctness sweep: statement shapes + a non-multiple-of-tile pair
    comptime cases = [(2, 3), (3, 1), (2, 2), (1, 4), (4, 1), (4, 6),
                      (8, 8), (16, 12), (32, 8), (8, 32), (1, 1), (517, 307)]
    var rng_state: UInt64 = 0x453453453
    comptime for si in range(len(cases)):
        comptime rows = cases[si][0]
        comptime cols = cases[si][1]
        var ha = ctx.enqueue_create_host_buffer[DType.float32](rows * cols)
        ctx.synchronize()
        for i in range(rows * cols):
            rng_state = rng_state * 6364136223846793005 + 1442695040888963407
            ha[i] = Float32((rng_state >> 33) % 2000) / 100.0 - 10.0
        var da = ctx.enqueue_create_buffer[DType.float32](rows * cols)
        var db = ctx.enqueue_create_buffer[DType.float32](rows * cols)
        ctx.enqueue_copy(dst_buf=da, src_buf=ha)
        ctx.enqueue_function[transpose_kernel](da, db, Int32(rows), Int32(cols),
            grid_dim=(ceildiv(cols, 16), ceildiv(rows, 16)), block_dim=(16, 16))
        var ho = ctx.enqueue_create_host_buffer[DType.float32](rows * cols)
        ctx.enqueue_copy(dst_buf=ho, src_buf=db)
        ctx.synchronize()
        var worst = Float32(0)
        for r in range(rows):
            for c in range(cols):
                var err = ho[c * rows + r] - ha[r * cols + c]
                if err < 0: err = -err
                if err > worst: worst = err
        print("case ", si, " rows=", rows, " cols=", cols, " ok (worst ", worst, ")")
        if worst > 1e-6:
            print("FAILED")
            return
    print("matrix-transpose mojo: all ok")
