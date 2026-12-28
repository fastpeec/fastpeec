"""Generate benchmarks/fig_sg13g2_ranking_spearman_20261229.{png,svg}
solely from benchmarks/w3_ranking_spearman_20261229.json."""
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
        data = json.load(f)

    cands = data["candidates"]
    metrics = data["metrics"]

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), dpi=160)
    fig.suptitle(
        f"Candidate Screening Correlation (N={data['n_candidates']} IHP SG13G2 4-Port Transformers @ 50 GHz, PEC Metal)\n"
        f"12-Candidate Sweep: Fast-PEEC {data['total_peec_warm_ms']/1e3:.2f}s vs OpenEMS {data['total_openems_ms']/1e3:.1f}s "
        f"({data['speedup_sweep_total']:.0f}x faster) — Elite Top-K Sent to Full-Wave Arbitration",
        fontsize=11.0, fontweight="bold", y=0.99,
    )

    specs = [
        ("Lp_pH", "Lp_oe", "Lp_peec", "Primary Inductance Lp (pH)", "(a) Inductance Lp Ranking"),
        ("abs_k", "abs_k_oe", "abs_k_peec", "Coupling Factor |k|", "(b) Coupling |k| Ranking"),
        ("Sdd21_dB", "Sdd21_dB_oe", "Sdd21_dB_peec", "Differential |Sdd21| (dB)", "(c) Transmission |Sdd21| Ranking"),
    ]

    for ax, (mkey, xk, yk, label, title) in zip(axes, specs):
        m = metrics[mkey]
        xs = np.array([c[xk] for c in cands])
        ys = np.array([c[yk] for c in cands])
        top3_oe = set(m["top3_oe"])
        is_top3 = np.array([c["id"] in top3_oe for c in cands])

        lo = min(xs.min(), ys.min())
        hi = max(xs.max(), ys.max())
        pad = 0.08 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1.1, alpha=0.5, label="y = x")
        ax.scatter(xs[~is_top3], ys[~is_top3], s=52, c="#2563eb", edgecolors="white", lw=0.7, label="Other candidates")
        ax.scatter(xs[is_top3], ys[is_top3], s=82, c="#dc2626", marker="*", edgecolors="#7f1d1d", lw=0.6, label="OpenEMS Top-3")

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
            f"Top-3 overlap: {m['top3_overlap']}/3\n"
            f"OE #1 ({m['oe_best_id']}) in PEEC Top-3: {'Yes' if m['oe_best_in_peec_top3'] else 'No'}",
            transform=ax.transAxes, va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#eff6ff", edgecolor="#2563eb", alpha=0.93),
        )

    fig.tight_layout(rect=[0, 0, 1, 0.90])
    for ext in ("png", "svg"):
        out = os.path.join(here, f"fig_sg13g2_ranking_spearman_20261229.{ext}")
        fig.savefig(out)
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
