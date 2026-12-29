"""Reproduce benchmarks/fig_sg13g2_benchmarks_v6_20261229.{png,svg} solely from
benchmarks/w3_benchmark_reproducible_20261229.json."""
from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "w3_benchmark_reproducible_20261229.json")) as f:
        data = json.load(f)

    meta = data["metadata"]
    cases = data["cases"]
    lossy = cases["sg13g2_lossy_inductor_36pt_afs"]
    tf = cases["sg13g2_tf"]
    bal = cases["sg13g2_balun_36pt_afs"]
    ind = cases["sg13g2_inductor"]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=160)
    fig.suptitle(
        f"Fast-PEEC v0.1 (Rust + 2D Bar SIBC + Sommerfeld TE Eddy) vs OpenEMS v0.37.0 on IHP SG13G2\n"
        f"CPU: {meta['cpu']} ({meta['logical_cpus']} thr) | OPENBLAS_NUM_THREADS={meta['openblas_num_threads']} | "
        f"N={meta['n_repeats_peec']} medians (Cold vs Warm)",
        fontsize=11.1, fontweight="bold", y=0.98,
    )

    # (a) Broadband Lossy Inductor L(f) and Q(f)
    ax = axes[0, 0]
    f_l = np.array(lossy["freqs"])
    l1, = ax.plot(f_l, lossy["L_peec"], "b-", lw=2.0, label="Fast-PEEC L (pH)")
    l2, = ax.plot(f_l, lossy["L_oe"], "b--", lw=1.6, label="OpenEMS L (pH)")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Inductance L (pH)", color="b")
    ax.tick_params(axis="y", labelcolor="b")
    ax.set_ylim(95, 135)
    ax.grid(True, alpha=0.3)

    ax2 = ax.twinx()
    q1, = ax2.plot(f_l, lossy["Q_peec"], "r-", lw=2.0, label="Fast-PEEC Q (2D Bar + TE Eddy)")
    q2, = ax2.plot(f_l, lossy["Q_oe"], "r--", lw=1.6, label="OpenEMS Q (2D Sheet)")
    ax2.set_ylabel("Quality Factor Q", color="r")
    ax2.tick_params(axis="y", labelcolor="r")
    ax2.set_ylim(0, 42)
    ax.set_title("(a) Lossy SG13G2 Inductor (TM1 w=10um, 36-pt AFS)")
    ax.legend([l1, l2, q1, q2], [h.get_label() for h in (l1, l2, q1, q2)], loc="lower right", frameon=True)
    ax.text(
        0.02, 0.96,
        "Q vs OpenEMS (2D sheet):\n10G: -1.4% | 30G: -8.7%\n50G: +7.3% | 80G: +22.6%\n(3D bar vs 2D foil + rad)",
        transform=ax.transAxes, va="top", fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eff6ff", edgecolor="#2563eb", alpha=0.93),
    )

    # (b) 4-Port Stacked Transformer Width Sweep
    ax = axes[0, 1]
    ws = [2.0, 4.0, 8.0]
    keys = ["w2", "w4", "w8"]
    ax.plot(ws, [tf[k]["Lp50_peec"] for k in keys], "bo-", lw=2, label="Fast-PEEC Lp")
    ax.plot(ws, [tf[k]["Lp50_oe"] for k in keys], "b^--", lw=1.5, label="OpenEMS Lp")
    ax.plot(ws, [tf[k]["Ls50_peec"] for k in keys], "gs-", lw=2, label="Fast-PEEC Ls")
    ax.plot(ws, [tf[k]["Ls50_oe"] for k in keys], "gv--", lw=1.5, label="OpenEMS Ls")
    ax.set_xlabel("Primary Trace Width w (um)")
    ax.set_ylabel("Inductance @ 50 GHz (pH)")
    ax.set_xticks(ws)
    ax.set_ylim(85, 148)
    ax.grid(True, alpha=0.3)

    ax_k = ax.twinx()
    ax_k.plot(ws, [abs(tf[k]["k50_peec"]) for k in keys], "mD-", lw=1.8, label="Fast-PEEC |k|")
    ax_k.plot(ws, [abs(tf[k]["k50_oe"]) for k in keys], "mx--", lw=1.5, label="OpenEMS |k|")
    ax_k.set_ylabel("|k| Coupling Factor", color="m")
    ax_k.tick_params(axis="y", labelcolor="m")
    ax_k.set_ylim(0.45, 0.65)
    ax.set_title("(b) 4-Port Stacked TF: Lp ±1.0%, |Δk| 0.0004–0.013")
    lines_b = ax.get_legend_handles_labels()
    lines_k = ax_k.get_legend_handles_labels()
    ax.legend(lines_b[0] + lines_k[0], lines_b[1] + lines_k[1], loc="lower left", ncol=2, fontsize=7.6)

    # (c) 3-Port Balun Broadband Sdd21 & Phase Imbalance
    ax = axes[1, 0]
    f_b = np.array(bal["freqs"])
    b1, = ax.plot(f_b, bal["sdd21_peec"], "b-", lw=2.0, label="Fast-PEEC |Sdd21| (dB)")
    b2, = ax.plot(f_b, bal["sdd21_oe"], "b--", lw=1.6, label="OpenEMS |Sdd21| (dB)")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("|Sdd21| (dB)", color="b")
    ax.tick_params(axis="y", labelcolor="b")
    ax.grid(True, alpha=0.3)

    ax_p = ax.twinx()
    p1, = ax_p.plot(f_b, bal["ph_peec"], "r-", lw=1.8, label="Fast-PEEC Phase Imb (deg)")
    p2, = ax_p.plot(f_b, bal["ph_oe"], "r--", lw=1.5, label="OpenEMS Phase Imb (deg)")
    ax_p.set_ylabel("Phase Imbalance (deg)", color="r")
    ax_p.tick_params(axis="y", labelcolor="r")
    ax_p.set_ylim(-4.0, 0.5)
    ax.set_title("(c) 3-Port Balun (10-80 GHz, |ΔSdd21| ≤ 0.36 dB)")
    ax.legend([b1, b2, p1, p2], [h.get_label() for h in (b1, b2, p1, p2)], loc="lower right", fontsize=7.8)

    # (d) Cold vs Warm vs OpenEMS Runtime Comparison (log scale)
    ax = axes[1, 1]
    labels = ["Ind\nw=2", "Ind\nw=5", "Ind\nw=10", "TF\nw=2", "TF\nw=4", "TF\nw=8", "Balun\n36pt", "Lossy\n36pt"]
    warm_ms = [
        ind["w2"]["warm_median_ms"], ind["w5"]["warm_median_ms"], ind["w10"]["warm_median_ms"],
        tf["w2"]["warm_median_ms"], tf["w4"]["warm_median_ms"], tf["w8"]["warm_median_ms"],
        bal["warm_median_ms"], lossy["warm_median_ms"],
    ]
    cold_ms = [
        ind["w2"]["cold_median_ms"], ind["w5"]["cold_median_ms"], ind["w10"]["cold_median_ms"],
        tf["w2"]["cold_median_ms"], tf["w4"]["cold_median_ms"], tf["w8"]["cold_median_ms"],
        bal["cold_median_ms"], lossy["cold_median_ms"],
    ]
    oe_ms = [
        ind["w2"]["openems_ms"], ind["w5"]["openems_ms"], ind["w10"]["openems_ms"],
        tf["w2"]["openems_ms"], tf["w4"]["openems_ms"], tf["w8"]["openems_ms"],
        bal["openems_ms"], lossy["openems_ms"],
    ]
    x = np.arange(len(labels))
    w_bar = 0.27
    ax.bar(x - w_bar, warm_ms, width=w_bar, color="#0ea5e9", label="Fast-PEEC Warm (cached stackup GE/GA)")
    ax.bar(x, cold_ms, width=w_bar, color="#1d4ed8", label="Fast-PEEC Cold (fresh Solver+GE/GA)")
    ax.bar(x + w_bar, oe_ms, width=w_bar, color="#ef4444", label="OpenEMS v0.37.0 FDTD")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.2)
    ax.set_ylabel("Wall Time (ms, log scale)")
    ax.set_ylim(5, 250000)
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.set_title("(d) Wall Time: Cold vs Warm PEEC vs OpenEMS (N=5 med)")
    ax.legend(loc="upper center", ncol=2, fontsize=7.1, frameon=True)

    for i in range(len(labels)):
        sp_c = oe_ms[i] / cold_ms[i]
        sp_w = oe_ms[i] / warm_ms[i]
        ax.text(x[i], oe_ms[i] * 1.18, f"{sp_c:.0f}x\n({sp_w:.0f}x)", ha="center", va="bottom", fontsize=6.9, color="#111827")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "svg"):
        out = os.path.join(here, f"fig_sg13g2_benchmarks_v6_20261229.{ext}")
        fig.savefig(out)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
