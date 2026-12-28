"""Candidate Ranking Correlation Benchmark (Spearman rho): Fast-PEEC v0.1 vs OpenEMS v0.37.0.

Evaluates 12 diverse 4-port stacked IHP SG13G2 transformer candidates varying
(R_pri, radial offset dr = R_pri - R_sec, W_pri, W_sec) so that inductance (Lp),
coupling (|k|), and transmission (|Sdd21|) vary independently across the design space.

Computes Spearman rank correlation (rho, p-value), Kendall tau, and Top-3 elite hit rate
for Lp, |k|, and |Sdd21| @ 50 GHz. Uses PEC metal (same as Case 3) and explicitly does NOT
claim high-frequency conductive-Si loss/Q ranking.

Outputs: benchmarks/w3_ranking_spearman_20261229.json
"""
from __future__ import annotations

import json
import os
import sys
import time
import numpy as np
from scipy.stats import kendalltau, spearmanr

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fastpeec import Layout, MeshConfig, Mesher, Plate, Port, Solver, Stackup, Trace
from fastpeec.metrics import extract_diff_2port
from bench_openems_sg13g2 import (
    _add_sg13g2_dielectrics,
    _add_trace_boxes,
    _run_openems_multiport,
    _sg13g2_z_lines,
    _snapped_lines,
)

# 12 predetermined candidates spanning R_pri in [20, 32], dr in [0, 6], W_pri/W_sec in [2, 7] um
CANDIDATES = [
    {"id": "C01", "R": 20.0, "dr": 0.0, "wp": 2.0, "ws": 2.0},
    {"id": "C02", "R": 20.0, "dr": 2.0, "wp": 4.0, "ws": 4.0},
    {"id": "C03", "R": 20.0, "dr": 4.0, "wp": 7.0, "ws": 3.0},
    {"id": "C04", "R": 24.0, "dr": 0.0, "wp": 2.0, "ws": 5.0},
    {"id": "C05", "R": 24.0, "dr": 2.0, "wp": 5.0, "ws": 2.0},
    {"id": "C06", "R": 24.0, "dr": 5.0, "wp": 3.0, "ws": 4.0},
    {"id": "C07", "R": 28.0, "dr": 0.0, "wp": 4.0, "ws": 4.0},
    {"id": "C08", "R": 28.0, "dr": 2.0, "wp": 2.0, "ws": 6.0},
    {"id": "C09", "R": 28.0, "dr": 5.0, "wp": 7.0, "ws": 3.0},
    {"id": "C10", "R": 32.0, "dr": 0.0, "wp": 6.0, "ws": 6.0},
    {"id": "C11", "R": 32.0, "dr": 3.0, "wp": 3.0, "ws": 2.0},
    {"id": "C12", "R": 32.0, "dr": 6.0, "wp": 5.0, "ws": 5.0},
]


def _sdd21_db(S4: np.ndarray) -> float:
    # Differential port 1 = (0, 1), Differential port 2 = (2, 3)
    sdd21 = 0.5 * (S4[2, 0] - S4[2, 1] - S4[3, 0] + S4[3, 1])
    return float(20.0 * np.log10(max(abs(sdd21), 1e-12)))


def _eval_candidate(st: Stackup, solver_warm: Solver, cand: dict, freqs: np.ndarray) -> dict:
    ro = cand["R"]
    ri = ro - cand["dr"]
    wp = cand["wp"]
    ws = cand["ws"]
    xf = ro + 16.0
    yg = 8.0 if ro <= 20.0 else 10.0

    p_pts = [
        (-xf, yg), (-ro, yg), (-ro, ro), (ro, ro), (ro, -ro),
        (-ro, -ro), (-ro, -yg), (-xf, -yg),
    ]
    s_pts = [
        (xf, yg), (ri, yg), (ri, ri), (-ri, ri), (-ri, -ri),
        (ri, -ri), (ri, -yg), (xf, -yg),
    ]
    gnd_w = (-xf - 8.0, -xf + 8.0, -yg - 8.0, yg + 8.0)
    gnd_e = (xf - 8.0, xf + 8.0, -yg - 8.0, yg + 8.0)

    layout = Layout(
        traces=[
            Trace(p_pts, width=wp, layer="TopMetal2", net="PRI"),
            Trace(s_pts, width=ws, layer="TopMetal1", net="SEC"),
        ],
        plates=[
            Plate(gnd_w, "Metal1", net="GND_W", nx=2, ny=3),
            Plate(gnd_e, "Metal1", net="GND_E", nx=2, ny=3),
        ],
        ports=[
            Port("P1p", (-xf, yg), "TopMetal2", ref=(-xf, yg), ref_layer="Metal1"),
            Port("P1m", (-xf, -yg), "TopMetal2", ref=(-xf, -yg), ref_layer="Metal1"),
            Port("P2p", (xf, yg), "TopMetal1", ref=(xf, yg), ref_layer="Metal1"),
            Port("P2m", (xf, -yg), "TopMetal1", ref=(xf, -yg), ref_layer="Metal1"),
        ],
    )

    cfg = MeshConfig(lmax_um=16.0, wmax_um=3.5, max_nw=3, include_sidewalls=True)
    t0 = time.perf_counter()
    mesh = Mesher(st, cfg).build(layout)
    res = solver_warm.solve(mesh, freqs, include_loss=False)
    peec_warm_ms = (time.perf_counter() - t0) * 1e3

    c_m1 = st.conductors["Metal1"]
    c_tm1 = st.conductors["TopMetal1"]
    c_tm2 = st.conductors["TopMetal2"]

    def build_tf(FDTD, CSX, ep):
        grid = CSX.GetGrid()
        grid.SetDeltaUnit(1e-6)
        _add_sg13g2_dielectrics(CSX, xy_pad=170.0)
        m_tm2 = CSX.AddMetal("TM2")
        _add_trace_boxes(m_tm2, p_pts, wp, c_tm2.z_bot, c_tm2.z_top, priority=10)
        m_tm1 = CSX.AddMetal("TM1")
        _add_trace_boxes(m_tm1, s_pts, ws, c_tm1.z_bot, c_tm1.z_top, priority=10)
        m_gnd = CSX.AddMetal("M1_GND")
        m_gnd.AddBox([gnd_w[0], gnd_w[2], c_m1.z_bot], [gnd_w[1], gnd_w[3], c_m1.z_top], priority=10)
        m_gnd.AddBox([gnd_e[0], gnd_e[2], c_m1.z_bot], [gnd_e[1], gnd_e[3], c_m1.z_top], priority=10)
        hwp = 0.5 * wp
        hws = 0.5 * ws
        p1p = FDTD.AddLumpedPort(1, 50.0, [-xf - 1.0, yg - hwp, c_m1.z_top], [-xf + 1.0, yg + hwp, c_tm2.z_bot],
                                 "z", excite=1.0 if ep == 0 else 0.0, priority=100)
        p1m = FDTD.AddLumpedPort(2, 50.0, [-xf - 1.0, -yg - hwp, c_m1.z_top], [-xf + 1.0, -yg + hwp, c_tm2.z_bot],
                                 "z", excite=1.0 if ep == 1 else 0.0, priority=100)
        p2p = FDTD.AddLumpedPort(3, 50.0, [xf - 1.0, yg - hws, c_m1.z_top], [xf + 1.0, yg + hws, c_tm1.z_bot],
                                 "z", excite=1.0 if ep == 2 else 0.0, priority=100)
        p2m = FDTD.AddLumpedPort(4, 50.0, [xf - 1.0, -yg - hws, c_m1.z_top], [xf + 1.0, -yg + hws, c_tm1.z_bot],
                                 "z", excite=1.0 if ep == 3 else 0.0, priority=100)
        ex_x = [
            gnd_w[0], -xf - 1.0, -xf, -xf + 1.0, gnd_w[1],
            -ro - hwp, -ro, -ro + hwp, -ri - hws, -ri, -ri + hws,
            ri - hws, ri, ri + hws, ro - hwp, ro, ro + hwp,
            gnd_e[0], xf - 1.0, xf, xf + 1.0, gnd_e[1],
        ]
        ex_y = [
            -ro - hwp, -ro, -ro + hwp, -ri - hws, -ri, -ri + hws,
            gnd_w[2], -yg - hwp, -yg - hws, -yg, -yg + hws, -yg + hwp,
            yg - hwp, yg - hws, yg, yg + hws, yg + hwp, gnd_w[3],
            ri - hws, ri, ri + hws, ro - hwp, ro, ro + hwp,
        ]
        grid.SetLines("x", _snapped_lines(gnd_w[0], gnd_e[1], 4.0, ex_x, pad=170.0))
        grid.SetLines("y", _snapped_lines(-ro - hwp - 4.0, ro + hwp + 4.0, 4.0, ex_y, pad=170.0))
        grid.SetLines("z", _sg13g2_z_lines())
        return [p1p, p1m, p2p, p2m]

    S_cols, dt_oe = _run_openems_multiport(build_tf, 4, [0, 2], freqs, nr_ts=160000)
    S_oe = np.zeros((len(freqs), 4, 4), dtype=complex)
    c0, c2 = S_cols[0], S_cols[2]
    S_oe[:, :, 0] = c0
    S_oe[:, :, 1] = c0[:, [1, 0, 3, 2]]
    S_oe[:, :, 2] = c2
    S_oe[:, :, 3] = c2[:, [1, 0, 3, 2]]
    S_oe = 0.5 * (S_oe + np.swapaxes(S_oe, 1, 2))
    I4 = np.eye(4, dtype=complex)
    Z_oe = np.array([50.0 * (I4 + S_oe[i]) @ np.linalg.inv(I4 - S_oe[i]) for i in range(len(freqs))])

    idx = 2  # 50 GHz
    mp = extract_diff_2port(res.Z[idx], 50.0)
    mo = extract_diff_2port(Z_oe[idx], 50.0)
    s21_p = _sdd21_db(res.S[idx])
    s21_o = _sdd21_db(S_oe[idx])

    row = {
        **cand,
        "Nn": mesh.Nn,
        "Nb": mesh.Nb,
        "peec_warm_ms": round(peec_warm_ms, 2),
        "openems_ms": round(dt_oe, 1),
        "Lp_peec": round(float(mp["Lp_pH"]), 2),
        "Lp_oe": round(float(mo["Lp_pH"]), 2),
        "Ls_peec": round(float(mp["Ls_pH"]), 2),
        "Ls_oe": round(float(mo["Ls_pH"]), 2),
        "abs_k_peec": round(abs(float(mp["k"])), 4),
        "abs_k_oe": round(abs(float(mo["k"])), 4),
        "Sdd21_dB_peec": round(s21_p, 3),
        "Sdd21_dB_oe": round(s21_o, 3),
        "passivity_max": float(res.passivity_max),
        "P_eigmin": float(res.P_eigmin),
    }
    print(
        f"  {cand['id']} (R={ro:2.0f},dr={cand['dr']:.0f},wp={wp:.0f},ws={ws:.0f}) | "
        f"PEEC={peec_warm_ms:5.1f}ms vs OE={dt_oe:5.0f}ms | "
        f"Lp={row['Lp_peec']:5.1f}/{row['Lp_oe']:5.1f} | "
        f"|k|={row['abs_k_peec']:.3f}/{row['abs_k_oe']:.3f} | "
        f"Sdd21={row['Sdd21_dB_peec']:+6.2f}/{row['Sdd21_dB_oe']:+6.2f} dB",
        flush=True,
    )
    return row


def _rank_stats(p_vals: list[float], o_vals: list[float], ids: list[str]) -> dict:
    rho, p_rho = spearmanr(p_vals, o_vals)
    tau, p_tau = kendalltau(p_vals, o_vals)
    top3_p = set(ids[i] for i in np.argsort(p_vals)[::-1][:3])
    top3_o = set(ids[i] for i in np.argsort(o_vals)[::-1][:3])
    best_o = ids[int(np.argmax(o_vals))]
    return {
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(f"{p_rho:.3e}"),
        "kendall_tau": round(float(tau), 4),
        "kendall_p": float(f"{p_tau:.3e}"),
        "top3_peec": sorted(top3_p),
        "top3_oe": sorted(top3_o),
        "top3_overlap": len(top3_p & top3_o),
        "oe_best_in_peec_top3": best_o in top3_p,
        "oe_best_id": best_o,
    }


def main() -> None:
    st = Stackup.ihp_sg13g2_open()
    freqs = np.array([10.0, 30.0, 50.0, 70.0])
    solver_warm = Solver(st)
    # Warm up stackup Green's table once (realistic agent sweep)
    warm_lay = Layout(
        traces=[Trace([(0.0, 0.0), (20.0, 0.0)], 4.0, "TopMetal2", "W")],
        ports=[Port("P1", (0.0, 0.0), "TopMetal2"), Port("P2", (20.0, 0.0), "TopMetal2")],
    )
    solver_warm.solve(Mesher(st, MeshConfig()).build(warm_lay), freqs, include_loss=False)

    print("=== SG13G2 12-Candidate 4-Port Transformer Ranking Benchmark (50 GHz) ===", flush=True)
    rows = [_eval_candidate(st, solver_warm, c, freqs) for c in CANDIDATES]
    ids = [r["id"] for r in rows]

    summary = {
        "n_candidates": len(rows),
        "freq_ghz": 50.0,
        "metal_model": "PEC (lossless metal; conductive-Si high-freq Q ranking is NOT claimed)",
        "total_peec_warm_ms": round(sum(r["peec_warm_ms"] for r in rows), 1),
        "total_openems_ms": round(sum(r["openems_ms"] for r in rows), 1),
        "speedup_sweep_total": round(sum(r["openems_ms"] for r in rows) / sum(r["peec_warm_ms"] for r in rows), 1),
        "metrics": {
            "Lp_pH": _rank_stats([r["Lp_peec"] for r in rows], [r["Lp_oe"] for r in rows], ids),
            "Ls_pH": _rank_stats([r["Ls_peec"] for r in rows], [r["Ls_oe"] for r in rows], ids),
            "abs_k": _rank_stats([r["abs_k_peec"] for r in rows], [r["abs_k_oe"] for r in rows], ids),
            "Sdd21_dB": _rank_stats([r["Sdd21_dB_peec"] for r in rows], [r["Sdd21_dB_oe"] for r in rows], ids),
        },
        "candidates": rows,
    }

    print("\n=== Ranking Correlation Summary (N=12 SG13G2 4-Port Transformers @ 50 GHz) ===")
    for k, m in summary["metrics"].items():
        print(
            f"  {k:9s}: Spearman rho={m['spearman_rho']:+.4f} (p={m['spearman_p']:.2e}) | "
            f"Kendall tau={m['kendall_tau']:+.4f} | Top-3 overlap={m['top3_overlap']}/3 | "
            f"OE #1 ({m['oe_best_id']}) in PEEC Top-3: {m['oe_best_in_peec_top3']}"
        )
    print(
        f"  Total sweep time (12 candidates): PEEC={summary['total_peec_warm_ms']:.0f}ms vs "
        f"OpenEMS={summary['total_openems_ms']:.0f}ms ({summary['speedup_sweep_total']:.1f}x faster)"
    )

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "w3_ranking_spearman_20261229.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
