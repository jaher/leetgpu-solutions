#!/usr/bin/env python3
"""Roofline plots for the LeetGPU GB10 efficiency pass — HIGH-RES edition.

Reads:  tools/roofline/roofline-dataset.csv (same directory)
Writes: tools/roofline/out/roofline-main.png, out/roofline-pct.png

High-resolution defaults (dpi=200, larger fonts, two-column pct chart) so the
images stay legible after chat downscaling.

CSV schema (extra columns like basis_commit/refreshed_at are ignored):
slug,category,perf_shape,flops,bytes,ai,measured_ms,achieved_gbps,achieved_gflops,pct_mem,pct_compute,verdict,note
"""
import csv, math, os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "roofline-dataset.csv")
OUT = os.path.join(HERE, "out")
MEM_ROOF_GBPS = 273.0          # GB10 LPDDR5X
FP32_ROOF_GFLOPS = 31000.0     # GB10 FP32 vector ~31 TFLOPS
FP4_ROOF_GFLOPS = 500000.0     # GB10 FP4 tensor ~500 TFLOPS (reference only)
DPI = 200

CAT_COLORS = {
    "memory-bound": "#1f77b4",
    "compute-bound": "#d62728",
    "tensor-core": "#9467bd",
    "launch-bound": "#7f7f7f",
    "latency-bound": "#8c564b",
    "mixed": "#ff7f0e",
}
WIN_VERDICTS = {"WIN-SHIPPED", "FIXED-HYGIENE"}
NOTABLE = {"gemm", "matrix-multiplication", "causal-attention", "dot-product",
           "softmax", "2d-fft", "fast-fourier-transform",
           "batched-matrix-multiplication", "fp4-matmul", "int8-quantized-matmul",
           "prefix-sum", "reduction", "histogramming", "matrix-transpose",
           "sorting", "2d-max-pooling"}

def fnum(s):
    s = (s or "").strip()
    if not s or s.upper() in {"NA", "N/A", "NONE", "NULL", "-"}:
        return None
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None

def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    os.makedirs(OUT, exist_ok=True)

    rows = list(csv.DictReader(open(CSV, newline="")))
    print(f"rows read: {len(rows)}")

    pts, unplottable = [], []
    for r in rows:
        slug = (r.get("slug") or "").strip()
        cat = (r.get("category") or "").strip().lower()
        verdict = (r.get("verdict") or "").strip()
        ai = fnum(r.get("ai"))
        gbps = fnum(r.get("achieved_gbps"))
        gflops = fnum(r.get("achieved_gflops"))
        pm = fnum(r.get("pct_mem"))
        pc = fnum(r.get("pct_compute"))
        if ai and gbps and gflops is None:
            gflops = gbps * ai
        if ai and gflops and gbps is None:
            gbps = gflops / ai
        if pm is None and gbps is not None:
            pm = gbps / MEM_ROOF_GBPS * 100.0
        if pc is None and gflops is not None:
            pc = gflops / FP32_ROOF_GFLOPS * 100.0
        if ai and (gflops or gbps):
            cands = [x for x in (pm, pc) if x is not None]
            pct = max(cands) if cands else None
            pts.append((slug, cat or "mixed", verdict, ai, gflops, gbps, pct, r))
        else:
            unplottable.append((slug, cat, (r.get("note") or "")[:70]))

    print(f"plottable: {len(pts)}  unplottable: {len(unplottable)}")
    for u in unplottable:
        print("  UNPLOTTABLE:", u[0], "|", u[1], "|", u[2])

    # ---------------- main roofline ----------------
    fig, ax = plt.subplots(figsize=(17, 10.5))
    ais = sorted({p[3] for p in pts})
    if ais:
        xlo, xhi = min(ais) / 3, max(ais) * 3
        lx0, lx1 = math.log10(xlo), math.log10(xhi)
        xs = [10 ** (lx0 + i * (lx1 - lx0) / 300) for i in range(301)]
        ax.plot(xs, [MEM_ROOF_GBPS * x for x in xs], "-", color="#1f77b4", lw=2.6,
                label="Memory roof (273 GB/s)")
        ax.axhline(FP32_ROOF_GFLOPS, color="#d62728", lw=2.6, ls="--",
                   label="FP32 vector roof (31 TFLOPS)")
        ax.axhline(FP4_ROOF_GFLOPS, color="#9467bd", lw=1.8, ls=":", alpha=0.8,
                   label="FP4 tensor roof (~500 TFLOPS, ref)")
        ax.fill_between(xs, 0.3, [MEM_ROOF_GBPS * x for x in xs], color="#1f77b4", alpha=0.05)

    drawn = set()
    for (slug, cat, verdict, ai, gflops, gbps, pct, r) in pts:
        y = gflops if gflops else (gbps * ai if gbps else None)
        if not y or y <= 0:
            continue
        color = CAT_COLORS.get(cat, "#ff7f0e")
        win = verdict in WIN_VERDICTS
        ax.scatter(ai, y, s=300 if win else 60, color=color,
                   alpha=0.95 if win else 0.62,
                   edgecolors="k" if win else color,
                   linewidths=1.1 if win else 0.6,
                   marker="*" if win else "o", zorder=4 if win else 2,
                   label=cat if cat not in drawn else None)
        drawn.add(cat)
        if win or (pct or 0) > 85 or (pct or 100) < 8 or slug in NOTABLE:
            ax.annotate(slug, (ai, y), textcoords="offset points", xytext=(7, 6),
                        fontsize=9, alpha=0.92,
                        fontweight="bold" if win else "normal")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP / byte)", fontsize=14)
    ax.set_ylabel("Achieved performance (GFLOP/s)", fontsize=14)
    ax.set_title("LeetGPU roofline — GB10 (sm_121), all 147 problems at platform perf shapes",
                 fontsize=16, pad=14)
    ax.tick_params(labelsize=11)
    ax.grid(True, which="both", alpha=0.25)
    leg1 = ax.legend(loc="lower right", fontsize=12, title="bound category / roofs", title_fontsize=12)
    ax.add_artist(leg1)
    leg2 = ax.legend(handles=[
        Line2D([], [], marker="*", color="w", markerfacecolor="black", markersize=15, ls="",
               label="WIN-SHIPPED / FIXED-HYGIENE"),
        Line2D([], [], marker="o", color="w", markerfacecolor="#888888", markersize=8, ls="",
               label="VERIFIED / NO-GO / NEGLIGIBLE")],
        loc="upper left", fontsize=11, framealpha=0.92, title="verdict", title_fontsize=11)
    fig.text(0.012, 0.012,
             f"{len(pts)} plottable · {len(unplottable)} unplottable · roofs per GPU_TECHNIQUES.md "
             f"(273 GB/s, 31 TFLOPS FP32) · points >100% are cache-resident vs the DRAM roof",
             fontsize=9, alpha=0.75)
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    p1 = os.path.join(OUT, "roofline-main.png")
    fig.savefig(p1, dpi=DPI); plt.close(fig)
    print("wrote", p1)

    # ---------------- pct-of-roof, two columns ----------------
    have = sorted([p for p in pts if p[6] is not None], key=lambda p: p[6])
    half = (len(have) + 1) // 2
    panels = [have[:half], have[half:]]
    fig, axes = plt.subplots(1, 2, figsize=(21, 17), sharex=True,
                             gridspec_kw={"wspace": 0.55})
    for ax, panel, offset in ((axes[0], panels[0], 0), (axes[1], panels[1], half)):
        for i, (slug, cat, verdict, ai, gflops, gbps, pct, r) in enumerate(panel):
            color = CAT_COLORS.get(cat, "#ff7f0e")
            win = verdict in WIN_VERDICTS
            ax.barh(i, pct, color=color, alpha=0.95 if win else 0.62,
                    edgecolor="k" if win else "none", linewidth=0.8 if win else 0,
                    height=0.72)
            ax.text(pct + 1.2, i, f"{pct:.0f}%", va="center", fontsize=8,
                    fontweight="bold" if win else "normal")
        labels = [f"{slug}{' ★' if p[2] in WIN_VERDICTS else ''}" for p in panel]
        ax.set_yticks(range(len(panel)), labels, fontsize=9.5)
        ax.set_xlim(0, max(118, max((p[6] for p in panel), default=100) * 1.12))
        ax.grid(True, axis="x", alpha=0.25)
        ax.tick_params(axis="x", labelsize=11)
    axes[0].set_title("Distance to roofline per problem — GB10 efficiency pass\n"
                      "(sorted ascending; ★ = shipped win; left column = lowest % of roof)",
                      fontsize=14)
    med = have[len(have) // 2][6] if have else 0
    for ax in axes:
        ax.axvline(100, color="k", lw=1.4, ls="--")
        ax.axvline(med, color="#2ca02c", lw=1.8, ls=":")
        ax.axvspan(80, min(100, ax.get_xlim()[1]), color="#2ca02c", alpha=0.05)
    axes[1].text(med + 1.5, len(panels[1]) * 0.5, f"median {med:.1f}%", color="#2ca02c",
                 fontsize=12, rotation=90, va="center")
    axes[1].text(88, len(panels[1]) * 0.97, "≥80% of roof", color="#2ca02c", fontsize=11)
    axes[0].set_xlabel("% of the limiting roof (max of memory-roof % and FP32-compute-roof %)",
                       fontsize=13)
    handles = [Patch(color=CAT_COLORS.get(c), alpha=0.75, label=c) for c in
               ["memory-bound", "compute-bound", "tensor-core", "launch-bound",
                "latency-bound", "mixed"]]
    handles.append(Patch(facecolor="w", edgecolor="k", label="WIN-SHIPPED / FIXED-HYGIENE (★)"))
    axes[0].legend(handles=handles, loc="lower right", fontsize=11)
    fig.suptitle("")
    fig.tight_layout(rect=[0, 0.02, 1, 0.97])
    p2 = os.path.join(OUT, "roofline-pct.png")
    fig.savefig(p2, dpi=DPI); plt.close(fig)
    print("wrote", p2)

    # ---------------- summary ----------------
    cats = defaultdict(list)
    for p in pts:
        if p[6] is not None:
            cats[p[1]].append(p[6])
    print("\n== summary (pct of limiting roof) ==")
    for c, v in sorted(cats.items()):
        v.sort()
        print(f"{c:16s} n={len(v):3d}  median={v[len(v)//2]:6.1f}%  "
              f"p90={v[min(len(v)-1, int(len(v)*0.9))]:6.1f}%  max={v[-1]:6.1f}%")
    allv = sorted(x for v in cats.values() for x in v)
    if allv:
        print(f"{'ALL':16s} n={len(allv):3d}  median={allv[len(allv)//2]:6.1f}%")

if __name__ == "__main__":
    main()