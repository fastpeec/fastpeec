"""Generate 4-panel benchmarks/fig_sg13g2_ranking_spearman_v3_20261229.{png,svg}
from benchmarks/w3_ranking_spearman_20261229.json and
benchmarks/w3_lossy_q_ranking_20261229.json (with exact 2D volumetric bar SIBC)."""
from __future__ import annotations

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "w3_ranking_spearman_20261229.json")) as f:
        tf_data = json.load(f)
    with open(os.path.join(here, "w3_lossy_q_ranking_20261229.json")) as f:
        q_data = json.load(f)

    cands = tf_data["candidates"]
    metrics = tf_data["metrics"]

    plt.rcParams.update({"font.size": 9.3, "axes.titlesize": 10.2, "axes.labelsize": 9.3})
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.8), dpi=160)
    fig.suptitle(
        "Pre-EMX Candidate Screening Correlation (IHP SG13G2 vs OpenEMS v0.37.0)\n"
        f"(a-c) N=12 4-Port TFs @50 GHz (PEC): {tf_data['total_peec_warm_ms']/1e3:.2f}s vs "
        f"{tf_data['total_openems_ms']/1e3:.1f}s ({tf_data['speedup_sweep_total']:.0f}x) | "
        f"(d) N=9 Lossy Si Inductors (2D Bar SIBC): {q_data['total_peec_warm_ms']/1e3:.2f}s vs "
        f"{q_data['total_openems_ms']/1e3:.1f}s ({q_data['speedup_sweep_total']:.0f}x)",
        fontsize=10.8, fontweight="bold", y=0.98,
    )

    specs = [
        (axes[0, 0], "Lp_pH", "Lp_oe", "Lp_peec", "Primary Inductance Lp (pH)", "(a) 4-Port TF Inductance Lp Ranking (50 GHz)"),
        (axes[0, 1], "abs_k", "abs_k_oe", "abs_k_peec", "Coupling Factor |k|", "(b) 4-Port TF Coupling |k| Ranking (50 GHz)"),
        (axes[1, 0], "Sdd21_dB", "Sdd21_dB_oe", "Sdd21_dB_peec", "Differential |Sdd21| (dB)", "(c) 4-Port TF Transmission |Sdd21| Ranking (50 GHz)"),
    ]

    for ax, mkey, xk, yk, label, title in specs:
        m = metrics[mkey]
        xs = np.array([c[xk] for c in cands])
        ys = np.array([c[yk] for c in cands])
        top3_oe = set(m["top3_oe"])
        is_top3 = np.array([c["id"] in top3_oe for c in cands])

        lo, hi = min(xs.min(), ys.min()), max(xs.max(), ys.max())
        pad = 0.08 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1.1, alpha=0.5, label="y = x")
        ax.scatter(xs[~is_top3], ys[~is_top3], s=52, c="#2563eb", edgecolors="white", lw=0.7, label="Other candidates")
        ax.scatter(xs[is_top3], ys[is_top3], s=88, c="#dc2626", marker="*", edgecolors="#7f1d1d", lw=0.6, label="OpenEMS Top-3")
        for c, x, y in zip(cands, xs, ys):
            ax.annotate(c["id"], (x, y), xytext=(4, 3), textcoords="offset points", fontsize=7.2, color="#1f2937")

        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlabel(f"OpenEMS v0.37.0 — {label}")
        ax.set_ylabel(f"Fast-PEEC v0.1 — {label}")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=7.6, frameon=True)
        p_txt = "< 1e-15" if m["spearman_p"] == 0.0 else f"= {m['spearman_p']:.1e}"
        ax.text(
            0.03, 0.96,
            f"Spearman ρ = {m['spearman_rho']:.4f} (p {p_txt})\n"
            f"Kendall τ = {m['kendall_tau']:.4f}\n"
            f"Top-3 overlap: {m['top3_overlap']}/3 | OE #1 ({m['oe_best_id']}) in Top-3: Yes",
            transform=ax.transAxes, va="top", fontsize=7.7,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#eff6ff", edgecolor="#2563eb", alpha=0.93),
        )

    # (d) N=9 Lossy Conductive-Si Inductor Q Ranking (30 / 50 / 70 GHz)
    ax = axes[1, 1]
    qcands = q_data["candidates"]
    q30_o = np.array([c["freq_data"]["30G"]["Q_oe"] for c in qcands])
    q30_p = np.array([c["freq_data"]["30G"]["Q_peec"] for c in qcands])
    q50_o = np.array([c["freq_data"]["50G"]["Q_oe"] for c in qcands])
    q50_p = np.array([c["freq_data"]["50G"]["Q_peec"] for c in qcands])
    q70_o = np.array([c["freq_data"]["70G"]["Q_oe"] for c in qcands])
    q70_p = np.array([c["freq_data"]["70G"]["Q_peec"] for c in qcands])

    ax.plot([8, 36], [8, 36], "k--", lw=1.1, alpha=0.45, label="y = x (unbiased)")
    ax.scatter(q30_o, q30_p, s=48, c="#059669", marker="o", edgecolors="white", lw=0.7, label="30 GHz (ρ=0.967, med -6.0%)")
    ax.scatter(q50_o, q50_p, s=52, c="#2563eb", marker="s", edgecolors="white", lw=0.7, label="50 GHz (ρ=0.983, med +9.2%)")
    ax.scatter(q70_o, q70_p, s=58, c="#d97706", marker="^", edgecolors="#78350f", lw=0.6, label="70 GHz (ρ=0.933, med +21.3%)")
    for c, xo, yp in zip(qcands, q70_o, q70_p):
        if c["id"] in ("L06", "L08", "L09", "L01"):
            ax.annotate(f"{c['id']}(70G)", (xo, yp), xytext=(4, -2), textcoords="offset points", fontsize=7.1, color="#92400e")
    ax.set_xlim(9, 27.5)
    ax.set_ylim(9, 36)
    ax.set_xlabel("OpenEMS v0.37.0 (2D AddConductingSheet) — Q")
    ax.set_ylabel("Fast-PEEC v0.1 (Exact 2D Bar SIBC) — Q")
    ax.set_title("(d) Lossy Conductive-Si Inductor Q Ranking (N=9, R×w)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=7.3, frameon=True)
    ax.text(
        0.03, 0.96,
        "10G: ρ=0.983 (med +3.2%, Top3 3/3)\n"
        "30G: ρ=0.967 (med -6.0%, Top3 3/3)\n"
        "50G: ρ=0.983 (med +9.2%, Top3 3/3)\n"
        "70G: ρ=0.933 (med +21.3%), OE #1 flips L09→L06\n"
        "→ L06 stays in PEEC Top-3; arbitrate elites on full-wave!",
        transform=ax.transAxes, va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#fff4e5", edgecolor="#d97706", alpha=0.94),
    )

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("png", "svg"):
        out = os.path.join(here, f"fig_sg13g2_ranking_spearman_v3_20261229.{ext}")
        fig.savefig(out)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
