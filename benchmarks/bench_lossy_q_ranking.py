"""Lossy Conductive-Si Q & L Candidate Ranking Benchmark (N=9 IHP SG13G2 Inductors).

Tests whether Fast-PEEC v0.1 preserves *relative* Q and L ranking across 9 distinct
lossy TopMetal1 inductors (R in {20, 28, 36} um x w in {3, 6, 10} um) over 50 Ohm-cm
conductive Si at 10, 30, 50, and 70 GHz against OpenEMS v0.37.0 (AddConductingSheet).

Reports exact Spearman rho, Kendall tau, Top-3 overlap, and absolute Q error at every
frequency — honestly exposing where relative Q ranking holds vs where it degrades.

Outputs: benchmarks/w3_lossy_q_ranking_20261229.json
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
from fastpeec.metrics import extract_inductor_2port
from bench_openems_sg13g2 import (
    _add_sg13g2_dielectrics,
    _run_openems_multiport,
    _sg13g2_z_lines,
    _snapped_lines,
)


def _add_conducting_sheet_trace(cs_prop, pts, w, z_plane, priority=10):
    hw = 0.5 * w
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        cs_prop.AddBox(
            [min(x1, x2) - hw, min(y1, y2) - hw, z_plane],
            [max(x1, x2) + hw, max(y1, y2) + hw, z_plane],
            priority=priority,
        )

CANDIDATES = [
    {"id": f"L{idx:02d}", "R": r, "w": w}
    for idx, (r, w) in enumerate(
        [(r, w) for r in (20.0, 28.0, 36.0) for w in (3.0, 6.0, 10.0)], 1
    )
]
EVAL_FREQS = [10.0, 30.0, 50.0, 70.0]


def _rank_stats(p_vals: list[float], o_vals: list[float], ids: list[str]) -> dict:
    rho, p_rho = spearmanr(p_vals, o_vals)
    tau, p_tau = kendalltau(p_vals, o_vals)
    top3_p = set(ids[i] for i in np.argsort(p_vals)[::-1][:3])
    top3_o = set(ids[i] for i in np.argsort(o_vals)[::-1][:3])
    best_o = ids[int(np.argmax(o_vals))]
    rel_errs = [100.0 * (p / o - 1.0) for p, o in zip(p_vals, o_vals)]
    return {
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(f"{p_rho:.3e}"),
        "kendall_tau": round(float(tau), 4),
        "top3_peec": sorted(top3_p),
        "top3_oe": sorted(top3_o),
        "top3_overlap": len(top3_p & top3_o),
        "oe_best_in_peec_top3": best_o in top3_p,
        "oe_best_id": best_o,
        "rel_err_pct_min": round(float(min(rel_errs)), 1),
        "rel_err_pct_max": round(float(max(rel_errs)), 1),
    }


def main() -> None:
    st = Stackup.ihp_sg13g2_open()
    c_m1 = st.conductors["Metal1"]
    c_tm1 = st.conductors["TopMetal1"]
    freqs = np.array(EVAL_FREQS, dtype=float)

    solver_warm = Solver(st)
    # Warm up stackup Green's table once
    warm_lay = Layout(
        traces=[Trace([(0.0, 0.0), (20.0, 0.0)], 5.0, "TopMetal1", "W")],
        ports=[Port("P1", (0.0, 0.0), "TopMetal1"), Port("P2", (20.0, 0.0), "TopMetal1")],
    )
    solver_warm.solve(Mesher(st, MeshConfig()).build(warm_lay), freqs, include_loss=True)

    print("=== N=9 Lossy SG13G2 Inductor Q & L Ranking Benchmark (10/30/50/70 GHz) ===", flush=True)
    rows = []
    for cand in CANDIDATES:
        ro = cand["R"]
        w = cand["w"]
        yg = 8.0 if ro <= 20.0 else 10.0
        pts = [(-ro, yg), (-ro, ro), (ro, ro), (ro, -ro), (-ro, -ro), (-ro, -yg)]
        gnd_rect = (-ro - 12.0, -ro + 10.0, -yg - 8.0, yg + 8.0)

        layout = Layout(
            traces=[Trace(pts, width=w, layer="TopMetal1", net="IND")],
            plates=[Plate(gnd_rect, "Metal1", net="GND", nx=3, ny=4)],
            ports=[
                Port("P1", (-ro, yg), "TopMetal1", ref=(-ro, yg), ref_layer="Metal1"),
                Port("P2", (-ro, -yg), "TopMetal1", ref=(-ro, -yg), ref_layer="Metal1"),
            ],
        )
        cfg = MeshConfig(lmax_um=16.0, wmax_um=3.5, max_nw=4, include_sidewalls=True)
        t0 = time.perf_counter()
        mesh = Mesher(st, cfg).build(layout)
        res_p = solver_warm.solve(mesh, freqs, include_loss=True, afs=False)
        peec_ms = (time.perf_counter() - t0) * 1e3

        def build_lossy(FDTD, CSX, ep):
            grid = CSX.GetGrid()
            grid.SetDeltaUnit(1e-6)
            _add_sg13g2_dielectrics(CSX, xy_pad=160.0)
            cs_tm1 = CSX.AddConductingSheet("TM1_SIBC", conductivity=c_tm1.sigma, thickness=c_tm1.thickness * 1e-6)
            _add_conducting_sheet_trace(cs_tm1, pts, w, c_tm1.z_center, priority=10)
            cs_m1 = CSX.AddConductingSheet("M1_SIBC", conductivity=c_m1.sigma, thickness=c_m1.thickness * 1e-6)
            cs_m1.AddBox([gnd_rect[0], gnd_rect[2], c_m1.z_center], [gnd_rect[1], gnd_rect[3], c_m1.z_center], priority=10)
            hw = 0.5 * w
            p1 = FDTD.AddLumpedPort(1, 50.0, [-ro - hw, yg - 1.0, c_m1.z_center], [-ro + hw, yg + 1.0, c_tm1.z_center],
                                    "z", excite=1.0 if ep == 0 else 0.0, priority=100)
            p2 = FDTD.AddLumpedPort(2, 50.0, [-ro - hw, -yg - 1.0, c_m1.z_center], [-ro + hw, -yg + 1.0, c_tm1.z_center],
                                    "z", excite=1.0 if ep == 1 else 0.0, priority=100)
            ex_x = [gnd_rect[0], -ro - hw, -ro, -ro + hw, gnd_rect[1], ro - hw, ro, ro + hw]
            ex_y = [-ro - hw, -ro, -ro + hw, gnd_rect[2], -yg - 1.0, -yg, -yg + 1.0,
                    yg - 1.0, yg, yg + 1.0, gnd_rect[3], ro - hw, ro, ro + hw]
            grid.SetLines("x", _snapped_lines(gnd_rect[0], ro + hw + 4.0, 3.0, ex_x, pad=160.0))
            grid.SetLines("y", _snapped_lines(-ro - hw - 4.0, ro + hw + 4.0, 3.0, ex_y, pad=160.0))
            grid.SetLines("z", np.unique(np.concatenate([_sg13g2_z_lines(), [c_m1.z_center, c_tm1.z_center]])))
            return [p1, p2]

        S_cols, dt_oe = _run_openems_multiport(build_lossy, 2, [0], freqs, nr_ts=160000)
        S_oe = np.zeros((len(freqs), 2, 2), dtype=complex)
        S_oe[:, 0, 0] = S_oe[:, 1, 1] = S_cols[0][:, 0]
        S_oe[:, 1, 0] = S_oe[:, 0, 1] = S_cols[0][:, 1]
        I2 = np.eye(2, dtype=complex)
        Z_oe = np.array([50.0 * (I2 + S_oe[i]) @ np.linalg.inv(I2 - S_oe[i]) for i in range(len(freqs))])

        per_f = {}
        for i, fg in enumerate(EVAL_FREQS):
            mp = extract_inductor_2port(res_p.Z[i], fg)
            mo = extract_inductor_2port(Z_oe[i], fg)
            per_f[f"{int(fg)}G"] = {
                "L_peec": round(float(mp["L_diff_pH"]), 2),
                "L_oe": round(float(mo["L_diff_pH"]), 2),
                "Q_peec": round(float(mp["Q_diff"]), 2),
                "Q_oe": round(float(mo["Q_diff"]), 2),
                "R_peec": round(float(mp["R_diff_ohm"]), 3),
                "R_oe": round(float(mo["R_diff_ohm"]), 3),
            }
        row = {
            **cand,
            "Nn": mesh.Nn,
            "Nb": mesh.Nb,
            "peec_warm_ms": round(peec_ms, 2),
            "openems_ms": round(dt_oe, 1),
            "freq_data": per_f,
        }
        rows.append(row)
        print(
            f"  {cand['id']} (R={ro:2.0f},w={w:2.0f}) | PEEC={peec_ms:4.1f}ms vs OE={dt_oe:5.0f}ms | "
            f"Q@10/30/50/70G = {per_f['10G']['Q_peec']:4.1f}/{per_f['30G']['Q_peec']:4.1f}/{per_f['50G']['Q_peec']:4.1f}/{per_f['70G']['Q_peec']:4.1f} "
            f"vs OE {per_f['10G']['Q_oe']:4.1f}/{per_f['30G']['Q_oe']:4.1f}/{per_f['50G']['Q_oe']:4.1f}/{per_f['70G']['Q_oe']:4.1f}",
            flush=True,
        )

    ids = [r["id"] for r in rows]
    by_freq = {}
    print("\n=== Lossy Q & L Ranking Correlation Summary (N=9 SG13G2 Inductors) ===")
    for fg in EVAL_FREQS:
        fk = f"{int(fg)}G"
        q_st = _rank_stats([r["freq_data"][fk]["Q_peec"] for r in rows],
                           [r["freq_data"][fk]["Q_oe"] for r in rows], ids)
        l_st = _rank_stats([r["freq_data"][fk]["L_peec"] for r in rows],
                           [r["freq_data"][fk]["L_oe"] for r in rows], ids)
        by_freq[fk] = {"Q": q_st, "L": l_st}
        print(
            f"  @{fk:3s} | Q: rho={q_st['spearman_rho']:+.4f} (p={q_st['spearman_p']:.2e}), "
            f"Top3={q_st['top3_overlap']}/3, OE#1({q_st['oe_best_id']}) in Top3={q_st['oe_best_in_peec_top3']}, "
            f"err=[{q_st['rel_err_pct_min']:+.1f}%, {q_st['rel_err_pct_max']:+.1f}%] | "
            f"L: rho={l_st['spearman_rho']:+.4f} (Top3={l_st['top3_overlap']}/3)"
        )

    out = {
        "n_candidates": len(rows),
        "freqs_ghz": EVAL_FREQS,
        "metal_model": "Lossy TopMetal1 (sigma=2.78e7 S/m, t=2um) over 50 Ohm-cm conductive Si; OpenEMS AddConductingSheet vs Fast-PEEC 3D SIBC",
        "total_peec_warm_ms": round(sum(r["peec_warm_ms"] for r in rows), 1),
        "total_openems_ms": round(sum(r["openems_ms"] for r in rows), 1),
        "speedup_sweep_total": round(sum(r["openems_ms"] for r in rows) / sum(r["peec_warm_ms"] for r in rows), 1),
        "by_freq": by_freq,
        "candidates": rows,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "w3_lossy_q_ranking_20261229.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
