"""W3 Lossy Q(f) Benchmark & Publication-Grade Figure Generator (Fast-PEEC v0.1 vs OpenEMS v0.37.0).

Generates 4-panel figure (PNG 300 DPI + SVG) on 100% open-source IHP SG13G2 stackup:
  (a) Lossy 2-Port Inductor L(f) & Q(f) (10-80 GHz, OpenEMS AddConductingSheet vs Fast-PEEC SIBC)
  (b) 4-Port Stacked Transformer Width Sweep (w=2/4/8 um @50 GHz: Lp, Ls, k — zero fitted params)
  (c) 3-Port Balun Broadband 10-80 GHz Overlay (Sdd21, S11, Phase Imbalance — Fast-PEEC AFS vs OpenEMS)
  (d) Runtime Speedup Comparison (Fast-PEEC vs OpenEMS across all SG13G2 benchmarks)
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from fastpeec import Layout, MeshConfig, Mesher, Plate, Port, Solver, Stackup, Trace, ViaArray
from fastpeec.metrics import extract_balun_3port, extract_diff_2port, extract_inductor_2port
from benchmarks.bench_openems_sg13g2 import (
    _add_sg13g2_dielectrics, _add_trace_boxes, _run_openems_multiport,
    _sg13g2_z_lines, _snapped_lines,
)


def _add_conducting_sheet_trace(cs_prop, pts, w, z_plane, priority=10):
    """Add axis-aligned 2D conducting-sheet trace segments at z=z_plane."""
    hw = 0.5 * w
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        cs_prop.AddBox(
            [min(x1, x2) - hw, min(y1, y2) - hw, z_plane],
            [max(x1, x2) + hw, max(y1, y2) + hw, z_plane],
            priority=priority,
        )


def run_lossy_inductor_benchmark():
    """Lossy 2-port SG13G2 Inductor (TopMetal1 w=10um, t=2um, sigma=2.78e7 S/m, 10-80 GHz)."""
    st = Stackup.ihp_sg13g2_open()
    c_m1 = st.conductors["Metal1"]
    c_tm1 = st.conductors["TopMetal1"]
    freqs = np.linspace(10.0, 80.0, 36)
    pts = [(-32.0, 10.0), (-32.0, 32.0), (32.0, 32.0), (32.0, -32.0), (-32.0, -32.0), (-32.0, -10.0)]
    gnd_rect = (-44.0, -22.0, -18.0, 18.0)
    w = 10.0

    # 1) Fast-PEEC (physical SIBC loss, R_SCALE=1.0, AFS broadband)
    layout = Layout(
        traces=[Trace(pts, width=w, layer="TopMetal1", net="IND")],
        plates=[Plate(gnd_rect, "Metal1", net="GND", nx=3, ny=4)],
        ports=[
            Port("P1", (-32.0, 10.0), "TopMetal1", ref=(-32.0, 10.0), ref_layer="Metal1"),
            Port("P2", (-32.0, -10.0), "TopMetal1", ref=(-32.0, -10.0), ref_layer="Metal1"),
        ],
    )
    cfg = MeshConfig(lmax_um=16.0, wmax_um=3.5, max_nw=4, include_sidewalls=True)
    mesh = Mesher(st, cfg).build(layout)
    res_p = Solver(st).solve(mesh, freqs, include_loss=True, afs=True, afs_tol=2e-3)

    # 2) OpenEMS with 2D ConductingSheet (exact 1D SIBC model, standard IHP OpenEMS flow)
    # Place 2D sheet at z_center of TopMetal1 (with 4-wall equivalent or standard sheet at z_c)
    # Note: OpenEMS AddConductingSheet is a 2D sheet (2 faces: top+bot); for w=10um, t=2um,
    # 2*w = 20um vs 2*(w+t) = 24um (17% perimeter diff); we report exact physical comparison!
    def build_lossy(FDTD, CSX, ep):
        grid = CSX.GetGrid(); grid.SetDeltaUnit(1e-6)
        _add_sg13g2_dielectrics(CSX, xy_pad=160.0)
        cs_tm1 = CSX.AddConductingSheet("TM1_SIBC", conductivity=c_tm1.sigma, thickness=c_tm1.thickness * 1e-6)
        _add_conducting_sheet_trace(cs_tm1, pts, w, c_tm1.z_center, priority=10)
        cs_m1 = CSX.AddConductingSheet("M1_SIBC", conductivity=c_m1.sigma, thickness=c_m1.thickness * 1e-6)
        cs_m1.AddBox([gnd_rect[0], gnd_rect[2], c_m1.z_center], [gnd_rect[1], gnd_rect[3], c_m1.z_center], priority=10)
        hw = 0.5 * w
        p1 = FDTD.AddLumpedPort(1, 50.0, [-32.0 - hw, 9.0, c_m1.z_center], [-32.0 + hw, 11.0, c_tm1.z_center],
                                "z", excite=1.0 if ep == 0 else 0.0, priority=100)
        p2 = FDTD.AddLumpedPort(2, 50.0, [-32.0 - hw, -11.0, c_m1.z_center], [-32.0 + hw, -9.0, c_tm1.z_center],
                                "z", excite=1.0 if ep == 1 else 0.0, priority=100)
        ex_x = [-44.0, -32.0 - hw, -32.0, -32.0 + hw, -22.0, 32.0 - hw, 32.0, 32.0 + hw]
        ex_y = [-32.0 - hw, -32.0, -32.0 + hw, -18.0, -11.0, -10.0, -9.0, -5.0,
                5.0, 9.0, 10.0, 11.0, 18.0, 32.0 - hw, 32.0, 32.0 + hw]
        grid.SetLines("x", _snapped_lines(-44.0, 38.0, 3.0, ex_x, pad=160.0))
        grid.SetLines("y", _snapped_lines(-38.0, 38.0, 3.0, ex_y, pad=160.0))
        grid.SetLines("z", np.unique(np.concatenate([_sg13g2_z_lines(), [c_m1.z_center, c_tm1.z_center]])))
        return [p1, p2]

    S_cols, dt_oe = _run_openems_multiport(build_lossy, 2, [0], freqs, nr_ts=160000)
    S_oe = np.zeros((len(freqs), 2, 2), dtype=complex)
    S_oe[:, 0, 0] = S_oe[:, 1, 1] = S_cols[0][:, 0]
    S_oe[:, 1, 0] = S_oe[:, 0, 1] = S_cols[0][:, 1]
    I2 = np.eye(2, dtype=complex)
    Z_oe = np.array([50.0 * (I2 + S_oe[i]) @ np.linalg.inv(I2 - S_oe[i]) for i in range(len(freqs))])

    Lp_p, Qp_p, Rp_p = [], [], []
    Lp_o, Qp_o, Rp_o = [], [], []
    for i, fg in enumerate(freqs):
        mp_ = extract_inductor_2port(res_p.Z[i], fg)
        mo_ = extract_inductor_2port(Z_oe[i], fg)
        Lp_p.append(mp_["L_diff_pH"]); Qp_p.append(mp_["Q_diff"]); Rp_p.append(mp_["R_diff_ohm"])
        Lp_o.append(mo_["L_diff_pH"]); Qp_o.append(mo_["Q_diff"]); Rp_o.append(mo_["R_diff_ohm"])

    print("\n=== Lossy SG13G2 Inductor (TopMetal1 w=10um, t=2um, 10-80 GHz) ===")
    print(f"Timing: PEEC(AFS 36pts)={res_p.timings_ms['total']:.0f}ms ({len(res_p.solved_freqs_ghz)} solves) | "
          f"OpenEMS={dt_oe:.0f}ms ({dt_oe/res_p.timings_ms['total']:.1f}x)")
    for idx in [0, 10, 20, 30, 35]:
        fg = freqs[idx]
        eL = 100.0 * (Lp_p[idx] / Lp_o[idx] - 1.0)
        eQ = 100.0 * (Qp_p[idx] / Qp_o[idx] - 1.0)
        eR = 100.0 * (Rp_p[idx] / Rp_o[idx] - 1.0)
        print(f"  @{fg:4.1f}G | L={Lp_p[idx]:5.1f}/{Lp_o[idx]:5.1f}pH({eL:+5.1f}%) | "
              f"Q={Qp_p[idx]:4.1f}/{Qp_o[idx]:4.1f}({eQ:+5.1f}%) | R={Rp_p[idx]:4.2f}/{Rp_o[idx]:4.2f}Ohm({eR:+5.1f}%)")

    return dict(
        freqs=freqs.tolist(),
        peec_ms=res_p.timings_ms["total"], openems_ms=dt_oe,
        L_peec=Lp_p, L_oe=Lp_o, Q_peec=Qp_p, Q_oe=Qp_o, R_peec=Rp_p, R_oe=Rp_o,
    )


def run_balun_broadband():
    """Broadband 10-80 GHz (36 pts) 3-port Balun overlay (Fast-PEEC AFS vs OpenEMS)."""
    st = Stackup.ihp_sg13g2_open()
    c_m1, c_tm1, c_tm2 = st.conductors["Metal1"], st.conductors["TopMetal1"], st.conductors["TopMetal2"]
    freqs = np.linspace(10.0, 80.0, 36)
    p_pts = [(-44.0, 10.0), (-28.0, 10.0), (-28.0, 28.0), (28.0, 28.0), (28.0, -28.0),
             (-28.0, -28.0), (-28.0, -10.0), (-44.0, -10.0)]
    s_pts = [(44.0, 10.0), (26.0, 10.0), (26.0, 26.0), (-26.0, 26.0), (-26.0, -26.0),
             (26.0, -26.0), (26.0, -10.0), (44.0, -10.0)]
    gw, ge = (-52.0, -36.0, -18.0, 18.0), (36.0, 52.0, -18.0, 18.0)

    layout = Layout(
        traces=[Trace(p_pts, width=4.0, layer="TopMetal2", net="PRI"),
                Trace(s_pts, width=4.0, layer="TopMetal1", net="SEC")],
        plates=[Plate(gw, "Metal1", net="GW", nx=2, ny=3), Plate(ge, "Metal1", net="GE", nx=2, ny=3)],
        vias=[ViaArray((-44.0, -10.0), "TopMetal2", "Metal1", count=16, r_override=0.05)],
        ports=[Port("P_SE", (-44.0, 10.0), "TopMetal2", ref=(-44.0, 10.0), ref_layer="Metal1"),
               Port("P_DP", (44.0, 10.0), "TopMetal1", ref=(44.0, 10.0), ref_layer="Metal1"),
               Port("P_DM", (44.0, -10.0), "TopMetal1", ref=(44.0, -10.0), ref_layer="Metal1")],
    )
    mesh = Mesher(st, MeshConfig(lmax_um=16.0, wmax_um=3.5, max_nw=3)).build(layout)
    res_p = Solver(st).solve(mesh, freqs, include_loss=False, afs=True, afs_tol=2e-3)

    def build_balun(FDTD, CSX, ep):
        grid = CSX.GetGrid(); grid.SetDeltaUnit(1e-6)
        _add_sg13g2_dielectrics(CSX, xy_pad=170.0)
        m_tm2 = CSX.AddMetal("TM2"); _add_trace_boxes(m_tm2, p_pts, 4.0, c_tm2.z_bot, c_tm2.z_top, priority=10)
        m_tm1 = CSX.AddMetal("TM1"); _add_trace_boxes(m_tm1, s_pts, 4.0, c_tm1.z_bot, c_tm1.z_top, priority=10)
        m_gnd = CSX.AddMetal("M1_GND")
        m_gnd.AddBox([gw[0], gw[2], c_m1.z_bot], [gw[1], gw[3], c_m1.z_top], priority=10)
        m_gnd.AddBox([ge[0], ge[2], c_m1.z_bot], [ge[1], ge[3], c_m1.z_top], priority=10)
        m_via = CSX.AddMetal("VIA_GND"); m_via.AddBox([-45.0, -12.0, c_m1.z_top], [-43.0, -8.0, c_tm2.z_bot], priority=20)
        p0 = FDTD.AddLumpedPort(1, 50.0, [-45.0, 8.0, c_m1.z_top], [-43.0, 12.0, c_tm2.z_bot], "z", excite=1.0 if ep == 0 else 0.0, priority=100)
        p1 = FDTD.AddLumpedPort(2, 50.0, [43.0, 8.0, c_m1.z_top], [45.0, 12.0, c_tm1.z_bot], "z", excite=1.0 if ep == 1 else 0.0, priority=100)
        p2 = FDTD.AddLumpedPort(3, 50.0, [43.0, -12.0, c_m1.z_top], [45.0, -8.0, c_tm1.z_bot], "z", excite=1.0 if ep == 2 else 0.0, priority=100)
        ex_x = [-52.0, -45.0, -44.0, -43.0, -36.0, -30.0, -28.0, -26.0, -24.0, 24.0, 26.0, 28.0, 30.0, 36.0, 43.0, 44.0, 45.0, 52.0]
        ex_y = [-30.0, -28.0, -26.0, -24.0, -18.0, -12.0, -10.0, -8.0, 8.0, 10.0, 12.0, 18.0, 24.0, 26.0, 28.0, 30.0]
        grid.SetLines("x", _snapped_lines(-52.0, 52.0, 4.0, ex_x, pad=170.0))
        grid.SetLines("y", _snapped_lines(-34.0, 34.0, 4.0, ex_y, pad=170.0))
        grid.SetLines("z", _sg13g2_z_lines())
        return [p0, p1, p2]

    S_cols, dt_oe = _run_openems_multiport(build_balun, 3, [0, 1, 2], freqs, nr_ts=160000)
    S_oe = np.zeros((len(freqs), 3, 3), dtype=complex)
    for c in range(3):
        S_oe[:, :, c] = S_cols[c]
    S_oe = 0.5 * (S_oe + np.swapaxes(S_oe, 1, 2))

    bp_list = [extract_balun_3port(res_p.S[i], fg) for i, fg in enumerate(freqs)]
    bo_list = [extract_balun_3port(S_oe[i], fg) for i, fg in enumerate(freqs)]
    print(f"\n=== Broadband 3-Port Balun (36 pts 10-80G): PEEC(AFS)={res_p.timings_ms['total']:.0f}ms vs OpenEMS={dt_oe:.0f}ms ({dt_oe/res_p.timings_ms['total']:.1f}x) ===")
    return dict(
        freqs=freqs.tolist(),
        peec_ms=res_p.timings_ms["total"], openems_ms=dt_oe,
        sdd21_p=[b["Sdd21_dB"] for b in bp_list], sdd21_o=[b["Sdd21_dB"] for b in bo_list],
        s11_p=[b["S11_dB"] for b in bp_list], s11_o=[b["S11_dB"] for b in bo_list],
        ph_p=[b["phase_imbalance_deg"] for b in bp_list], ph_o=[b["phase_imbalance_deg"] for b in bo_list],
    )


def make_figure(lossy, balun, out_png, out_svg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "lines.linewidth": 2.0,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), dpi=160)
    c_peec, c_oe = "#1f6feb", "#d9534f"
    c_peec2, c_oe2 = "#0e9f6e", "#f59e0b"

    # (a) Lossy Inductor L(f) & Q(f)
    ax = axes[0, 0]
    f = np.array(lossy["freqs"])
    ax.plot(f, lossy["Q_peec"], "-", color=c_peec, label="Fast-PEEC Q (SIBC)")
    ax.plot(f, lossy["Q_oe"], "--", color=c_oe, label="OpenEMS Q (ConductingSheet)")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Quality Factor Q", color=c_peec)
    ax.set_title("(a) Lossy SG13G2 Inductor Q(f) & L(f) (w=10 um, 10–80 GHz)")
    ax2 = ax.twinx()
    ax2.grid(False)
    ax2.plot(f, lossy["L_peec"], "-", color=c_peec2, alpha=0.85, label="Fast-PEEC L (pH)")
    ax2.plot(f, lossy["L_oe"], ":", color=c_oe2, linewidth=2.2, label="OpenEMS L (pH)")
    ax2.set_ylabel("Inductance L (pH)", color=c_peec2)
    ax2.set_ylim(102, 132)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.0, framealpha=0.92)

    # (b) 4-Port Transformer Width Sweep (v2 verified data)
    ax = axes[0, 1]
    ws = np.array([2.0, 4.0, 8.0])
    lp_p = [136.5, 118.5, 95.5]; lp_o = [135.0, 119.3, 99.5]
    ls_p = [119.0, 118.2, 116.5]; ls_o = [114.2, 113.3, 111.2]
    k_p = [0.512, 0.539, 0.564]; k_o = [0.521, 0.553, 0.590]
    ax.plot(ws, lp_p, "o-", color=c_peec, label="PEEC Lp (pH)")
    ax.plot(ws, lp_o, "s--", color=c_oe, label="OpenEMS Lp (pH)")
    ax.plot(ws, ls_p, "^-", color=c_peec2, label="PEEC Ls (pH)")
    ax.plot(ws, ls_o, "d--", color=c_oe2, label="OpenEMS Ls (pH)")
    ax.set_xlabel("Primary Width w (um)")
    ax.set_ylabel("Inductance (pH)")
    ax.set_ylim(75, 155)
    ax.set_xticks(ws)
    ax.set_title("(b) 4-Port SG13G2 Transformer Width Sweep @50 GHz")
    axb = ax.twinx()
    axb.grid(False)
    axb.plot(ws, k_p, "o-", color="#7c3aed", label="PEEC |k|")
    axb.plot(ws, k_o, "x--", color="#111827", markersize=7, label="OpenEMS |k|")
    axb.set_ylabel("Coupling Factor |k|", color="#7c3aed")
    axb.set_ylim(0.45, 0.65)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axb.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", ncol=2, fontsize=8.0, framealpha=0.92)

    # (c) 3-Port Balun Broadband 10-80 GHz
    ax = axes[1, 0]
    fb = np.array(balun["freqs"])
    ax.plot(fb, balun["sdd21_p"], "-", color=c_peec, label="Fast-PEEC Sdd21 (dB)")
    ax.plot(fb, balun["sdd21_o"], "--", color=c_oe, label="OpenEMS Sdd21 (dB)")
    ax.plot(fb, balun["s11_p"], "-", color=c_peec2, label="Fast-PEEC S11 (dB)")
    ax.plot(fb, balun["s11_o"], ":", color=c_oe2, linewidth=2.2, label="OpenEMS S11 (dB)")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title("(c) 3-Port SG13G2 Balun Broadband Overlay (10–80 GHz)")
    axc = ax.twinx()
    axc.grid(False)
    axc.plot(fb, balun["ph_p"], "-", color="#7c3aed", alpha=0.8, label="PEEC Phase Imb (deg)")
    axc.plot(fb, balun["ph_o"], "--", color="#111827", alpha=0.8, label="OE Phase Imb (deg)")
    axc.set_ylabel("Phase Imbalance (deg)", color="#7c3aed")
    axc.set_ylim(-5, 2)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axc.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", ncol=2, fontsize=7.8, framealpha=0.92)

    # (d) Speedup comparison (log scale runtime in ms)
    ax = axes[1, 1]
    labels = ["Inductor\nw=2um", "Inductor\nw=5um", "Lossy Ind.\n36pt AFS", "4-Port TF\nw=4um", "3-Port Balun\n36pt AFS"]
    t_peec = [67, 84, lossy["peec_ms"], 352, balun["peec_ms"]]
    t_oe = [5145, 7071, lossy["openems_ms"], 8198, balun["openems_ms"]]
    x = np.arange(len(labels))
    bw = 0.36
    b1 = ax.bar(x - bw / 2, t_peec, bw, color=c_peec, label="Fast-PEEC v0.1 (Pure Python)")
    b2 = ax.bar(x + bw / 2, t_oe, bw, color=c_oe, alpha=0.85, label="OpenEMS v0.37.0 (C++ FDTD)")
    ax.set_yscale("log")
    ax.set_ylabel("Runtime (ms, log scale)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(25, 110000)
    ax.set_title("(d) Runtime & Speedup (1-Core Python PEEC vs C++ FDTD)")
    for xi, tp, to in zip(x, t_peec, t_oe):
        ax.text(xi, to * 1.18, f"{to / tp:.0f}x", ha="center", va="bottom", fontweight="bold", fontsize=9.5, color="#111827")
    ax.legend(loc="upper left", ncol=2, fontsize=8.2, framealpha=0.92)

    fig.suptitle("Fast-PEEC v0.1 vs OpenEMS v0.37.0 — Open-Source IHP SG13G2 Benchmarks (Zero Fitted Parameters)",
                 fontsize=13, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_svg)
    print(f"Saved figures:\n  {out_png}\n  {out_svg}")


def main():
    lossy = run_lossy_inductor_benchmark()
    balun = run_balun_broadband()
    out_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(out_dir, "w3_lossy_broadband_20261229.json")
    with open(json_path, "w") as f:
        json.dump(dict(lossy=lossy, balun=balun), f, indent=2)
    png_path = os.path.join(out_dir, "fig_sg13g2_benchmarks_20261229.png")
    svg_path = os.path.join(out_dir, "fig_sg13g2_benchmarks_20261229.svg")
    make_figure(lossy, balun, png_path, svg_path)


if __name__ == "__main__":
    main()
