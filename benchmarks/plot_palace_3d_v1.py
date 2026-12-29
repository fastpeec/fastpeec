"""Plot True 3D-vs-3D Thick-Metal Benchmark: Fast-PEEC v0.1 vs AWS Palace v0.20.0 (IHP SG13G2).

Reads directly from:
  - benchmarks/w3_palace_3d_sg13g2_20261229.json
  - benchmarks/w3_benchmark_reproducible_20261229.json
  - benchmarks/w3_lossy_q_ranking_20261229.json

Outputs:
  - benchmarks/fig_sg13g2_palace_3d_20261229.png
  - benchmarks/fig_sg13g2_palace_3d_20261229.svg
"""
from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> None:
    with open(os.path.join(HERE, "w3_palace_3d_sg13g2_20261229.json")) as f:
        pal = json.load(f)
    with open(os.path.join(HERE, "w3_benchmark_reproducible_20261229.json")) as f:
        rep = json.load(f)
    with open(os.path.join(HERE, "w3_lossy_q_ranking_20261229.json")) as f:
        oe_q = json.load(f)

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.6), dpi=200)

    # --- Panel (a): Broadband R=32, w=10 um L(f) & Q(f) ---
    ax = axes[0]
    li = rep["cases"]["sg13g2_lossy_inductor_36pt_afs"]
    f_bb = np.array(li["freqs"])
    Q_peec_bb = np.array(li["Q_peec"])
    Q_oe_bb = np.array(li["Q_oe"])
    L_peec_bb = np.array(li["L_peec"])
    L_oe_bb = np.array(li["L_oe"])

    bb_pal = pal["broadband_r32_w10"]["freq_data"]
    f_pal = np.array([10.0, 30.0, 50.0, 70.0, 80.0])
    Q_pal = np.array([bb_pal[f"{int(x)}G"]["Q_palace"] for x in f_pal])
    L_pal = np.array([bb_pal[f"{int(x)}G"]["L_palace"] for x in f_pal])

    l1, = ax.plot(f_bb, Q_peec_bb, color="#1f77b4", lw=2.2, label="Q: Fast-PEEC (3D bar, 68 ms)")
    l2, = ax.plot(f_pal, Q_pal, "o", color="#d62728", ms=6.5, zorder=5, label="Q: AWS Palace 3D FEM (20.8 s)")
    l3, = ax.plot(f_bb, Q_oe_bb, "--", color="#7f7f7f", lw=1.6, label="Q: OpenEMS 2D Sheet (9.5 s)")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Quality Factor Q", color="#1f77b4")
    ax.set_ylim(0, 38)
    ax.set_xlim(8, 84)
    ax.grid(True, alpha=0.28)

    ax2 = ax.twinx()
    l4, = ax2.plot(f_bb, L_peec_bb, color="#2ca02c", lw=1.8, alpha=0.9, label="L: Fast-PEEC (3D bar)")
    l5, = ax2.plot(f_pal, L_pal, "s", color="#117733", ms=5.5, zorder=5, label="L: AWS Palace 3D FEM")
    l6, = ax2.plot(f_bb, L_oe_bb, ":", color="#7f7f7f", lw=1.6, label="L: OpenEMS 2D Sheet (+9% high)")
    ax2.set_ylabel("Inductance L_diff (pH)", color="#117733")
    ax2.set_ylim(95, 145)

    ax.set_title("(a) Broadband R=32, w=10 µm (3D vs 2D Ref)")
    lines = [l1, l2, l3, l4, l5, l6]
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left", frameon=True, framealpha=0.92, fontsize=7.5)
    ax.annotate(
        "Q vs Palace:\n50G: +2.1%\n70G: +8.5%\n80G: +12.2%",
        xy=(70, 27.7), xytext=(53, 2.0),
        fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", fc="#fff8e7", ec="#d9a036", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.0),
    )

    # --- Panel (b): N=9 Lossy SG13G2 Q Scatter vs AWS Palace 3D FEM (@ 50 & 70 GHz) ---
    ax = axes[1]
    cands = pal["candidates"]
    q50_pal = np.array([c["freq_data"]["50G"]["Q_palace"] for c in cands])
    q50_peec = np.array([c["freq_data"]["50G"]["Q_peec"] for c in cands])
    q70_pal = np.array([c["freq_data"]["70G"]["Q_palace"] for c in cands])
    q70_peec = np.array([c["freq_data"]["70G"]["Q_peec"] for c in cands])

    xs = np.linspace(12, 33, 100)
    ax.fill_between(xs, xs * 0.9, xs * 1.1, color="#1f77b4", alpha=0.09, label="±10% band")
    ax.plot(xs, xs, "k--", lw=1.1, alpha=0.65, label="Ideal 1:1")
    ax.scatter(q50_pal, q50_peec, s=55, marker="s", color="#2ca02c", edgecolor="white", lw=0.6,
               label="50 GHz (ρ=0.900, med -5.0%, Top-3 3/3)", zorder=4)
    ax.scatter(q70_pal, q70_peec, s=62, marker="o", color="#d62728", edgecolor="white", lw=0.6,
               label="70 GHz (ρ=0.967, med +0.5%, Top-3 3/3)", zorder=5)

    for c in cands:
        if c["id"] in ("L01", "L06", "L08", "L09"):
            xp = c["freq_data"]["70G"]["Q_palace"]
            yp = c["freq_data"]["70G"]["Q_peec"]
            dx, dy = (0.4, -1.3) if c["id"] == "L09" else ((0.55, -0.5) if c["id"] == "L06" else (0.5, -0.3))
            ax.annotate(c["id"], (xp, yp), xytext=(xp + dx, yp + dy), fontsize=8.0, color="#8b0000", fontweight="bold")

    ax.set_xlim(12, 33)
    ax.set_ylim(12, 33)
    ax.set_xlabel("AWS Palace 3D Thick-Metal FEM  Q_diff")
    ax.set_ylabel("Fast-PEEC v0.1  Q_diff")
    ax.set_title("(b) N=9 Lossy SG13G2 Q vs AWS Palace 3D")
    ax.grid(True, alpha=0.28)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    # --- Panel (c): Median Q & L Error: 2D Sheet (OpenEMS) vs 3D Thick Metal (Palace) ---
    ax = axes[2]
    labels = ["L @ 50G", "L @ 70G", "Q @ 50G", "Q @ 70G"]
    err_oe = [
        oe_q["by_freq"]["50G"]["L"]["rel_err_pct_median"],
        oe_q["by_freq"]["70G"]["L"]["rel_err_pct_median"],
        oe_q["by_freq"]["50G"]["Q"]["rel_err_pct_median"],
        oe_q["by_freq"]["70G"]["Q"]["rel_err_pct_median"],
    ]
    err_pal = [
        pal["by_freq"]["50G"]["L"]["rel_err_pct_median"],
        pal["by_freq"]["70G"]["L"]["rel_err_pct_median"],
        pal["by_freq"]["50G"]["Q"]["rel_err_pct_median"],
        pal["by_freq"]["70G"]["Q"]["rel_err_pct_median"],
    ]

    x = np.arange(len(labels))
    w = 0.35
    b1 = ax.bar(x - w / 2, err_oe, width=w, color="#9e9e9e", edgecolor="#555555", label="vs OpenEMS 2D Sheet (101.7 s)")
    b2 = ax.bar(x + w / 2, err_pal, width=w, color="#1f77b4", edgecolor="#0f3d66", label="vs AWS Palace 3D FEM (138.4 s)")
    ax.axhline(0, color="k", lw=0.9)
    ax.axhspan(-10, 10, color="#2ca02c", alpha=0.07)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.6 if h >= 0 else -0.7
            ax.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.1f}%", ha="center", va=va, fontsize=8.0, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-14, 26)
    ax.set_ylabel("Median Relative Error (N=9, %)")
    ax.set_title("(c) 2D Sheet Artifact vs True 3D Error (379×)")
    ax.grid(True, axis="y", alpha=0.28)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)
    ax.text(
        0.03, 0.56,
        f"N=9 Sweep Wall Time:\nFast-PEEC: {pal['total_peec_warm_ms']/1e3:.2f} s\nOpenEMS 2D: {oe_q['total_openems_ms']/1e3:.1f} s ({oe_q['speedup_sweep_total']:.0f}×)\nAWS Palace 3D: {pal['total_palace_ms']/1e3:.1f} s (379×)",
        transform=ax.transAxes, ha="left", va="center", fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.35", fc="#f0f6fc", ec="#1f77b4", lw=0.8),
    )

    fig.suptitle(
        "Fast-PEEC v0.1 True 3D-vs-3D Validation against AWS Palace v0.20.0 FEM (IHP SG13G2 Lossy TopMetal1, t=2 µm, 50 Ω·cm Si)",
        fontsize=11.5, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    png_path = os.path.join(HERE, "fig_sg13g2_palace_3d_20261229.png")
    svg_path = os.path.join(HERE, "fig_sg13g2_palace_3d_20261229.svg")
    fig.savefig(png_path, dpi=200)
    fig.savefig(svg_path)
    plt.close(fig)
    print(f"Wrote {png_path} and {svg_path}")


if __name__ == "__main__":
    main()
