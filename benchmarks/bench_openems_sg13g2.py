"""W3 Open-Source Benchmark Suite: Fast-PEEC v0.1 vs OpenEMS 0.37.0 (FDTD) on IHP SG13G2.

100% open-source IHP SG13G2 stackup, zero proprietary data, zero fitted magic numbers.
All OpenEMS FDTD grids explicitly snap to exact conductor and port edges.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from fastpeec import Layout, MeshConfig, Mesher, Plate, Port, Solver, Stackup, Trace, ViaArray
from fastpeec.metrics import (
    extract_balun_3port, extract_diff_2port, extract_inductor_2port, extract_tline_2port,
)


def _add_sg13g2_dielectrics(CSX, xy_pad=160.0):
    sub_h = 200.0
    sub = CSX.AddMaterial("SUB", epsilon=11.9, kappa=2.0)
    sub.AddBox([-xy_pad, -xy_pad, 0.0], [xy_pad, xy_pad, sub_h], priority=1)
    ox = CSX.AddMaterial("OXIDE", epsilon=4.1)
    ox.AddBox([-xy_pad, -xy_pad, sub_h], [xy_pad, xy_pad, sub_h + 14.22], priority=2)
    pas = CSX.AddMaterial("PASS", epsilon=6.6)
    pas.AddBox([-xy_pad, -xy_pad, sub_h + 14.22], [xy_pad, xy_pad, sub_h + 15.72], priority=3)


def _sg13g2_z_lines():
    sub_h = 200.0
    return np.unique(np.round([
        0.0, 40.0, 80.0, 120.0, 155.0, 180.0, 192.0, 197.0, 200.0,
        sub_h + 0.64, sub_h + 1.06,
        sub_h + 3.5,
        sub_h + 6.42, sub_h + 7.42, sub_h + 8.42,
        sub_h + 9.82,
        sub_h + 11.22, sub_h + 12.72, sub_h + 14.22,
        sub_h + 15.72,
        sub_h + 22.0, sub_h + 35.0, sub_h + 60.0, sub_h + 100.0, sub_h + 160.0,
    ], 4))


def _snapped_lines(core_lo, core_hi, base_step, exact_pts, pad=160.0, min_gap=0.45):
    """Build 1D FDTD grid lines explicitly snapping to every exact_pts coordinate."""
    exact = sorted(set(round(float(v), 4) for v in exact_pts))
    base = list(np.arange(core_lo, core_hi + 0.1 * base_step, base_step))
    left = list(-np.geomspace(abs(core_lo) + base_step * 2.0, pad, 6)[::-1])
    right = list(np.geomspace(abs(core_hi) + base_step * 2.0, pad, 6))
    # Keep exact points unconditionally; drop base points too close to an exact point
    merged = list(exact)
    for v in left + base + right:
        if all(abs(v - e) >= min_gap for e in exact):
            merged.append(round(float(v), 4))
    return np.unique(merged)


def _add_trace_boxes(metal_prop, pts, w, z_bot, z_top, priority=10):
    hw = 0.5 * w
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        metal_prop.AddBox(
            [min(x1, x2) - hw, min(y1, y2) - hw, z_bot],
            [max(x1, x2) + hw, max(y1, y2) + hw, z_top],
            priority=priority,
        )


def _run_openems_multiport(build_csx_fn, n_ports, excite_ports, freqs_ghz, nr_ts=150000):
    import CSXCAD
    from openEMS import openEMS

    f_hz = np.asarray(freqs_ghz, dtype=float) * 1e9
    f_lo, f_hi = float(f_hz[0]), float(f_hz[-1])
    f0 = 0.55 * (f_lo + f_hi)
    fc = 0.50 * (f_hi - f_lo) + 0.25 * f_lo
    if f0 <= fc:
        f0 = fc * 1.15

    S_cols = {}
    t_tot_ms = 0.0
    for ep in excite_ports:
        FDTD = openEMS(NrTS=nr_ts, EndCriteria=1e-4)
        FDTD.SetGaussExcite(f0, fc)
        FDTD.SetBoundaryCond(["MUR", "MUR", "MUR", "MUR", "PEC", "MUR"])
        CSX = CSXCAD.ContinuousStructure()
        FDTD.SetCSX(CSX)
        ports = build_csx_fn(FDTD, CSX, ep)
        with tempfile.TemporaryDirectory() as sim_dir:
            t0 = time.perf_counter()
            FDTD.Run(sim_dir, verbose=0)
            t_tot_ms += (time.perf_counter() - t0) * 1e3
            for p in ports:
                p.CalcPort(sim_dir, f_hz)
            inc = ports[ep].uf_inc
            col = np.zeros((len(f_hz), n_ports), dtype=complex)
            for j in range(n_ports):
                col[:, j] = ports[j].uf_ref / inc
            S_cols[ep] = col
    return S_cols, t_tot_ms


# ---------------------------------------------------------------------------
# Case 1: Microstrip
# ---------------------------------------------------------------------------

def bench_microstrip():
    h, eps_r, w, t, L = 10.0, 4.0, 20.0, 0.5, 200.0
    freqs = np.array([5.0, 10.0, 20.0, 30.0])
    st = Stackup.microstrip(h_um=h, eps_r=eps_r, t_um=t, sigma=1e10)
    layout = Layout(
        traces=[Trace([(0.0, 0.0), (L, 0.0)], width=w, layer="SIG", net="MS")],
        ports=[Port("P1", (0.0, 0.0), "SIG"), Port("P2", (L, 0.0), "SIG")],
    )
    mesh = Mesher(st, MeshConfig(lmax_um=20.0, wmax_um=5.0, max_nw=4)).build(layout)
    res = Solver(st).solve(mesh, freqs, include_loss=False)

    def build_ms(FDTD, CSX, ep):
        grid = CSX.GetGrid(); grid.SetDeltaUnit(1e-6)
        sub = CSX.AddMaterial("SUB", epsilon=eps_r)
        sub.AddBox([-100.0, -100.0, 0.0], [L + 100.0, 100.0, h], priority=1)
        metal = CSX.AddMetal("SIG")
        metal.AddBox([0.0, -0.5 * w, h], [L, 0.5 * w, h], priority=10)
        p1 = FDTD.AddLumpedPort(1, 50.0, [0.0, -0.5 * w, 0.0], [0.0, 0.5 * w, h], "z",
                                excite=1.0 if ep == 0 else 0.0, priority=100)
        p2 = FDTD.AddLumpedPort(2, 50.0, [L, -0.5 * w, 0.0], [L, 0.5 * w, h], "z",
                                excite=1.0 if ep == 1 else 0.0, priority=100)
        grid.SetLines("x", np.concatenate([np.linspace(-100, -10, 8), np.linspace(0, L, 41), np.linspace(L + 10, L + 100, 8)]))
        grid.SetLines("y", np.concatenate([np.linspace(-100, -20, 8), np.linspace(-0.5 * w, 0.5 * w, 9), np.linspace(20, 100, 8)]))
        grid.SetLines("z", np.concatenate([np.linspace(0, h, 6), np.linspace(h + 3, h + 100, 10)]))
        grid.SmoothMeshLines("all", 15.0, 1.4)
        return [p1, p2]

    S_cols, dt_oe = _run_openems_multiport(build_ms, 2, [0], freqs, nr_ts=150000)
    S_oe = np.zeros((len(freqs), 2, 2), dtype=complex)
    S_oe[:, 0, 0] = S_oe[:, 1, 1] = S_cols[0][:, 0]
    S_oe[:, 1, 0] = S_oe[:, 0, 1] = S_cols[0][:, 1]
    I2 = np.eye(2, dtype=complex)
    Z_oe = np.array([50.0 * (I2 + S_oe[i]) @ np.linalg.inv(I2 - S_oe[i]) for i in range(len(freqs))])

    print("\n=== [Case 1] Microstrip (h=10, eps=4, w=20, L=200 um) ===")
    print(f"Timing: PEEC={res.timings_ms['total']:.0f}ms | OpenEMS={dt_oe:.0f}ms ({dt_oe/res.timings_ms['total']:.1f}x)")
    rows = []
    for i, fg in enumerate(freqs):
        mp_ = extract_tline_2port(res.Z[i], fg, L)
        mo_ = extract_tline_2port(Z_oe[i], fg, L)
        ds = float(np.max(np.abs(res.S[i] - S_oe[i])))
        print(f"  @{fg:4.1f}G | PEEC Z0={mp_['Z0_re_ohm']:5.2f} eps={mp_['eps_eff']:.3f} | "
              f"OpenEMS Z0={mo_['Z0_re_ohm']:5.2f} eps={mo_['eps_eff']:.3f} | max|dS|={ds:.4f}")
        rows.append(dict(f=float(fg), peec=mp_, openems=mo_, max_dS=ds))
    return dict(peec_ms=res.timings_ms["total"], openems_ms=dt_oe, rows=rows)


# ---------------------------------------------------------------------------
# Case 2: IHP SG13G2 2-Port Square Inductor Width Sweep (w = 2, 5, 10 um)
# ---------------------------------------------------------------------------

def bench_sg13g2_inductor():
    st = Stackup.ihp_sg13g2_open()
    c_m1 = st.conductors["Metal1"]
    c_tm2 = st.conductors["TopMetal2"]
    freqs = np.array([10.0, 30.0, 50.0, 70.0])
    # Wider port gap (y=+-10 um) so w=2/5/10 um feeds never touch each other
    pts = [(-30.0, 10.0), (-30.0, 30.0), (30.0, 30.0), (30.0, -30.0), (-30.0, -30.0), (-30.0, -10.0)]
    gnd_rect = (-42.0, -20.0, -18.0, 18.0)

    print("\n=== [Case 2] IHP SG13G2 2-Port Square Inductor Width Sweep (TopMetal2, w=2/5/10 um) ===")
    results = {}
    for w in [2.0, 5.0, 10.0]:
        layout = Layout(
            traces=[Trace(pts, width=w, layer="TopMetal2", net="IND")],
            plates=[Plate(gnd_rect, "Metal1", net="GND", nx=3, ny=4)],
            ports=[
                Port("P1", (-30.0, 10.0), "TopMetal2", ref=(-30.0, 10.0), ref_layer="Metal1"),
                Port("P2", (-30.0, -10.0), "TopMetal2", ref=(-30.0, -10.0), ref_layer="Metal1"),
            ],
        )
        cfg = MeshConfig(lmax_um=15.0, wmax_um=3.5, max_nw=4, include_sidewalls=True)
        mesh = Mesher(st, cfg).build(layout)
        res = Solver(st).solve(mesh, freqs, include_loss=False)

        def build_ind(FDTD, CSX, ep):
            grid = CSX.GetGrid(); grid.SetDeltaUnit(1e-6)
            _add_sg13g2_dielectrics(CSX, xy_pad=160.0)
            m_tm2 = CSX.AddMetal("TM2")
            _add_trace_boxes(m_tm2, pts, w, c_tm2.z_bot, c_tm2.z_top, priority=10)
            m_gnd = CSX.AddMetal("M1_GND")
            m_gnd.AddBox([gnd_rect[0], gnd_rect[2], c_m1.z_bot], [gnd_rect[1], gnd_rect[3], c_m1.z_top], priority=10)
            hw = 0.5 * w
            p1 = FDTD.AddLumpedPort(1, 50.0, [-30.0 - hw, 9.0, c_m1.z_top], [-30.0 + hw, 11.0, c_tm2.z_bot],
                                    "z", excite=1.0 if ep == 0 else 0.0, priority=100)
            p2 = FDTD.AddLumpedPort(2, 50.0, [-30.0 - hw, -11.0, c_m1.z_top], [-30.0 + hw, -9.0, c_tm2.z_bot],
                                    "z", excite=1.0 if ep == 1 else 0.0, priority=100)
            ex_x = [-42.0, -30.0 - hw, -30.0, -30.0 + hw, -20.0, 30.0 - hw, 30.0, 30.0 + hw]
            ex_y = [-30.0 - hw, -30.0, -30.0 + hw, -18.0, -11.0, -10.0, -10.0 + hw, -9.0,
                    9.0, 10.0 - hw, 10.0, 11.0, 18.0, 30.0 - hw, 30.0, 30.0 + hw]
            grid.SetLines("x", _snapped_lines(-42.0, 36.0, 3.0, ex_x, pad=160.0))
            grid.SetLines("y", _snapped_lines(-36.0, 36.0, 3.0, ex_y, pad=160.0))
            grid.SetLines("z", _sg13g2_z_lines())
            return [p1, p2]

        S_cols, dt_oe = _run_openems_multiport(build_ind, 2, [0], freqs, nr_ts=160000)
        S_oe = np.zeros((len(freqs), 2, 2), dtype=complex)
        S_oe[:, 0, 0] = S_oe[:, 1, 1] = S_cols[0][:, 0]
        S_oe[:, 1, 0] = S_oe[:, 0, 1] = S_cols[0][:, 1]
        I2 = np.eye(2, dtype=complex)
        Z_oe = np.array([50.0 * (I2 + S_oe[i]) @ np.linalg.inv(I2 - S_oe[i]) for i in range(len(freqs))])

        m10_p = extract_inductor_2port(res.Z[0], 10.0)
        m10_o = extract_inductor_2port(Z_oe[0], 10.0)
        m50_p = extract_inductor_2port(res.Z[2], 50.0)
        m50_o = extract_inductor_2port(Z_oe[2], 50.0)
        rms_ds = float(np.sqrt(np.mean(np.abs(res.S[2] - S_oe[2]) ** 2)))
        err_l10 = 100.0 * (m10_p["L_diff_pH"] / m10_o["L_diff_pH"] - 1.0)
        err_l50 = 100.0 * (m50_p["L_diff_pH"] / m50_o["L_diff_pH"] - 1.0)
        err_se50 = 100.0 * (m50_p["L_se_pH"] / m50_o["L_se_pH"] - 1.0)
        print(f"  w={w:4.1f}um | Nn={mesh.Nn:3d} PEEC={res.timings_ms['total']:4.0f}ms vs OE={dt_oe:5.0f}ms | "
              f"@10G Ldiff={m10_p['L_diff_pH']:5.1f}/{m10_o['L_diff_pH']:5.1f}pH({err_l10:+5.1f}%) | "
              f"@50G Ldiff={m50_p['L_diff_pH']:5.1f}/{m50_o['L_diff_pH']:5.1f}pH({err_l50:+5.1f}%), "
              f"Lse={m50_p['L_se_pH']:5.1f}/{m50_o['L_se_pH']:5.1f}pH({err_se50:+5.1f}%), SE_rms={rms_ds:.4f}")
        results[f"w{int(w)}"] = dict(
            Nn=mesh.Nn, Nb=mesh.Nb, peec_ms=res.timings_ms["total"], openems_ms=dt_oe,
            L10_peec=m10_p["L_diff_pH"], L10_oe=m10_o["L_diff_pH"], err_L10_pct=err_l10,
            L50_peec=m50_p["L_diff_pH"], L50_oe=m50_o["L_diff_pH"], err_L50_pct=err_l50,
            Lse50_peec=m50_p["L_se_pH"], Lse50_oe=m50_o["L_se_pH"], err_Lse50_pct=err_se50,
            SE_rms_50G=rms_ds,
        )
    return results


# ---------------------------------------------------------------------------
# Case 3: IHP SG13G2 4-Port Stacked Transformer Width Sweep (w = 2, 4, 8 um)
# ---------------------------------------------------------------------------

def bench_sg13g2_transformer():
    st = Stackup.ihp_sg13g2_open()
    c_m1 = st.conductors["Metal1"]
    c_tm1 = st.conductors["TopMetal1"]
    c_tm2 = st.conductors["TopMetal2"]
    freqs = np.array([10.0, 30.0, 50.0, 70.0])

    # Clean realistic RFIC feed launch: Primary ports exit WEST (x=-44) clear of TM1 coil (x=-26),
    # Secondary ports exit EAST (x=+44) clear of TM2 coil (x=+28). Zero vertical port pierces another coil!
    p_pts = [(-44.0, 10.0), (-28.0, 10.0), (-28.0, 28.0), (28.0, 28.0), (28.0, -28.0),
             (-28.0, -28.0), (-28.0, -10.0), (-44.0, -10.0)]
    s_pts = [(44.0, 10.0), (26.0, 10.0), (26.0, 26.0), (-26.0, 26.0), (-26.0, -26.0),
             (26.0, -26.0), (26.0, -10.0), (44.0, -10.0)]
    gnd_w = (-52.0, -36.0, -18.0, 18.0)
    gnd_e = (36.0, 52.0, -18.0, 18.0)

    print("\n=== [Case 3] IHP SG13G2 4-Port Stacked Transformer Width Sweep (TM2 w=2/4/8 over TM1 w=4) ===")
    results = {}
    for w in [2.0, 4.0, 8.0]:
        layout = Layout(
            traces=[
                Trace(p_pts, width=w, layer="TopMetal2", net="PRI"),
                Trace(s_pts, width=4.0, layer="TopMetal1", net="SEC"),
            ],
            plates=[
                Plate(gnd_w, "Metal1", net="GND_W", nx=2, ny=3),
                Plate(gnd_e, "Metal1", net="GND_E", nx=2, ny=3),
            ],
            ports=[
                Port("P1p", (-44.0, 10.0), "TopMetal2", ref=(-44.0, 10.0), ref_layer="Metal1"),
                Port("P1m", (-44.0, -10.0), "TopMetal2", ref=(-44.0, -10.0), ref_layer="Metal1"),
                Port("P2p", (44.0, 10.0), "TopMetal1", ref=(44.0, 10.0), ref_layer="Metal1"),
                Port("P2m", (44.0, -10.0), "TopMetal1", ref=(44.0, -10.0), ref_layer="Metal1"),
            ],
        )
        cfg = MeshConfig(lmax_um=16.0, wmax_um=3.5, max_nw=3, include_sidewalls=True)
        mesh = Mesher(st, cfg).build(layout)
        res = Solver(st).solve(mesh, freqs, include_loss=False)

        def build_tf(FDTD, CSX, ep):
            grid = CSX.GetGrid(); grid.SetDeltaUnit(1e-6)
            _add_sg13g2_dielectrics(CSX, xy_pad=170.0)
            m_tm2 = CSX.AddMetal("TM2")
            _add_trace_boxes(m_tm2, p_pts, w, c_tm2.z_bot, c_tm2.z_top, priority=10)
            m_tm1 = CSX.AddMetal("TM1")
            _add_trace_boxes(m_tm1, s_pts, 4.0, c_tm1.z_bot, c_tm1.z_top, priority=10)
            m_gnd = CSX.AddMetal("M1_GND")
            m_gnd.AddBox([gnd_w[0], gnd_w[2], c_m1.z_bot], [gnd_w[1], gnd_w[3], c_m1.z_top], priority=10)
            m_gnd.AddBox([gnd_e[0], gnd_e[2], c_m1.z_bot], [gnd_e[1], gnd_e[3], c_m1.z_top], priority=10)
            hw = 0.5 * w
            p1p = FDTD.AddLumpedPort(1, 50.0, [-45.0, 10.0 - hw, c_m1.z_top], [-43.0, 10.0 + hw, c_tm2.z_bot],
                                     "z", excite=1.0 if ep == 0 else 0.0, priority=100)
            p1m = FDTD.AddLumpedPort(2, 50.0, [-45.0, -10.0 - hw, c_m1.z_top], [-43.0, -10.0 + hw, c_tm2.z_bot],
                                     "z", excite=1.0 if ep == 1 else 0.0, priority=100)
            p2p = FDTD.AddLumpedPort(3, 50.0, [43.0, 8.0, c_m1.z_top], [45.0, 12.0, c_tm1.z_bot],
                                     "z", excite=1.0 if ep == 2 else 0.0, priority=100)
            p2m = FDTD.AddLumpedPort(4, 50.0, [43.0, -12.0, c_m1.z_top], [45.0, -8.0, c_tm1.z_bot],
                                     "z", excite=1.0 if ep == 3 else 0.0, priority=100)
            ex_x = [-52.0, -45.0, -44.0, -43.0, -36.0, -28.0 - hw, -28.0, -28.0 + hw, -26.0, -24.0,
                    24.0, 26.0, 28.0 - hw, 28.0, 28.0 + hw, 36.0, 43.0, 44.0, 45.0, 52.0]
            ex_y = [-28.0 - hw, -28.0, -28.0 + hw, -24.0, -18.0, -12.0, -10.0 - hw, -10.0, -10.0 + hw, -8.0,
                    8.0, 10.0 - hw, 10.0, 10.0 + hw, 12.0, 18.0, 24.0, 28.0 - hw, 28.0, 28.0 + hw]
            grid.SetLines("x", _snapped_lines(-52.0, 52.0, 4.0, ex_x, pad=170.0))
            grid.SetLines("y", _snapped_lines(-34.0, 34.0, 4.0, ex_y, pad=170.0))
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

        m50_p = extract_diff_2port(res.Z[2], 50.0)
        m50_o = extract_diff_2port(Z_oe[2], 50.0)
        se_rms = float(np.sqrt(np.mean(np.abs(res.S[2] - S_oe[2]) ** 2)))
        e_lp = 100.0 * (m50_p["Lp_pH"] / m50_o["Lp_pH"] - 1.0)
        e_ls = 100.0 * (m50_p["Ls_pH"] / m50_o["Ls_pH"] - 1.0)
        dk = abs(m50_p["k"] - m50_o["k"])
        print(f"  w={w:3.1f}um | Nn={mesh.Nn:3d} PEEC={res.timings_ms['total']:4.0f}ms vs OE={dt_oe:5.0f}ms | "
              f"@50G Lp={m50_p['Lp_pH']:5.1f}/{m50_o['Lp_pH']:5.1f}({e_lp:+5.1f}%) "
              f"Ls={m50_p['Ls_pH']:5.1f}/{m50_o['Ls_pH']:5.1f}({e_ls:+5.1f}%) "
              f"k={m50_p['k']:+.3f}/{m50_o['k']:+.3f}(dk={dk:.3f}) | SE_rms={se_rms:.4f}")
        results[f"w{int(w)}"] = dict(
            Nn=mesh.Nn, Nb=mesh.Nb, peec_ms=res.timings_ms["total"], openems_ms=dt_oe,
            Lp_peec=m50_p["Lp_pH"], Lp_oe=m50_o["Lp_pH"], err_Lp_pct=e_lp,
            Ls_peec=m50_p["Ls_pH"], Ls_oe=m50_o["Ls_pH"], err_Ls_pct=e_ls,
            k_peec=m50_p["k"], k_oe=m50_o["k"], dk=dk, SE_rms_50G=se_rms,
        )
    return results


# ---------------------------------------------------------------------------
# Case 4: IHP SG13G2 3-Port Balun
# ---------------------------------------------------------------------------

def bench_sg13g2_balun():
    st = Stackup.ihp_sg13g2_open()
    c_m1 = st.conductors["Metal1"]
    c_tm1 = st.conductors["TopMetal1"]
    c_tm2 = st.conductors["TopMetal2"]
    freqs = np.array([10.0, 30.0, 50.0, 70.0])

    p_pts = [(-44.0, 10.0), (-28.0, 10.0), (-28.0, 28.0), (28.0, 28.0), (28.0, -28.0),
             (-28.0, -28.0), (-28.0, -10.0), (-44.0, -10.0)]
    s_pts = [(44.0, 10.0), (26.0, 10.0), (26.0, 26.0), (-26.0, 26.0), (-26.0, -26.0),
             (26.0, -26.0), (26.0, -10.0), (44.0, -10.0)]
    gnd_w = (-52.0, -36.0, -18.0, 18.0)
    gnd_e = (36.0, 52.0, -18.0, 18.0)

    layout = Layout(
        traces=[
            Trace(p_pts, width=4.0, layer="TopMetal2", net="PRI"),
            Trace(s_pts, width=4.0, layer="TopMetal1", net="SEC"),
        ],
        plates=[
            Plate(gnd_w, "Metal1", net="GND_W", nx=2, ny=3),
            Plate(gnd_e, "Metal1", net="GND_E", nx=2, ny=3),
        ],
        vias=[ViaArray((-44.0, -10.0), "TopMetal2", "Metal1", count=16, r_override=0.05)],
        ports=[
            Port("P_SE", (-44.0, 10.0), "TopMetal2", ref=(-44.0, 10.0), ref_layer="Metal1"),
            Port("P_DP", (44.0, 10.0), "TopMetal1", ref=(44.0, 10.0), ref_layer="Metal1"),
            Port("P_DM", (44.0, -10.0), "TopMetal1", ref=(44.0, -10.0), ref_layer="Metal1"),
        ],
    )
    cfg = MeshConfig(lmax_um=16.0, wmax_um=3.5, max_nw=3, include_sidewalls=True)
    mesh = Mesher(st, cfg).build(layout)
    res = Solver(st).solve(mesh, freqs, include_loss=False)

    def build_balun(FDTD, CSX, ep):
        grid = CSX.GetGrid(); grid.SetDeltaUnit(1e-6)
        _add_sg13g2_dielectrics(CSX, xy_pad=170.0)
        m_tm2 = CSX.AddMetal("TM2")
        _add_trace_boxes(m_tm2, p_pts, 4.0, c_tm2.z_bot, c_tm2.z_top, priority=10)
        m_tm1 = CSX.AddMetal("TM1")
        _add_trace_boxes(m_tm1, s_pts, 4.0, c_tm1.z_bot, c_tm1.z_top, priority=10)
        m_gnd = CSX.AddMetal("M1_GND")
        m_gnd.AddBox([gnd_w[0], gnd_w[2], c_m1.z_bot], [gnd_w[1], gnd_w[3], c_m1.z_top], priority=10)
        m_gnd.AddBox([gnd_e[0], gnd_e[2], c_m1.z_bot], [gnd_e[1], gnd_e[3], c_m1.z_top], priority=10)
        m_via = CSX.AddMetal("VIA_GND")
        m_via.AddBox([-45.0, -12.0, c_m1.z_top], [-43.0, -8.0, c_tm2.z_bot], priority=20)
        p0 = FDTD.AddLumpedPort(1, 50.0, [-45.0, 8.0, c_m1.z_top], [-43.0, 12.0, c_tm2.z_bot],
                                "z", excite=1.0 if ep == 0 else 0.0, priority=100)
        p1 = FDTD.AddLumpedPort(2, 50.0, [43.0, 8.0, c_m1.z_top], [45.0, 12.0, c_tm1.z_bot],
                                "z", excite=1.0 if ep == 1 else 0.0, priority=100)
        p2 = FDTD.AddLumpedPort(3, 50.0, [43.0, -12.0, c_m1.z_top], [45.0, -8.0, c_tm1.z_bot],
                                "z", excite=1.0 if ep == 2 else 0.0, priority=100)
        ex_x = [-52.0, -45.0, -44.0, -43.0, -36.0, -30.0, -28.0, -26.0, -24.0,
                24.0, 26.0, 28.0, 30.0, 36.0, 43.0, 44.0, 45.0, 52.0]
        ex_y = [-30.0, -28.0, -26.0, -24.0, -18.0, -12.0, -10.0, -8.0,
                8.0, 10.0, 12.0, 18.0, 24.0, 26.0, 28.0, 30.0]
        grid.SetLines("x", _snapped_lines(-52.0, 52.0, 4.0, ex_x, pad=170.0))
        grid.SetLines("y", _snapped_lines(-34.0, 34.0, 4.0, ex_y, pad=170.0))
        grid.SetLines("z", _sg13g2_z_lines())
        return [p0, p1, p2]

    S_cols, dt_oe = _run_openems_multiport(build_balun, 3, [0, 1, 2], freqs, nr_ts=160000)
    S_oe = np.zeros((len(freqs), 3, 3), dtype=complex)
    for c in range(3):
        S_oe[:, :, c] = S_cols[c]
    S_oe = 0.5 * (S_oe + np.swapaxes(S_oe, 1, 2))

    print("\n=== [Case 4] IHP SG13G2 3-Port Balun (TM2 SE -> TM1 Diff) ===")
    print(f"Timing: PEEC={res.timings_ms['total']:.0f}ms | OpenEMS={dt_oe:.0f}ms ({dt_oe/res.timings_ms['total']:.1f}x)")
    rows = []
    for i, fg in enumerate(freqs):
        bp = extract_balun_3port(res.S[i], fg)
        bo = extract_balun_3port(S_oe[i], fg)
        se_rms = float(np.sqrt(np.mean(np.abs(res.S[i] - S_oe[i]) ** 2)))
        print(f"  @{fg:4.1f}G | PEEC Sdd21={bp['Sdd21_dB']:+6.2f}dB CMRR={bp['CMRR_dB']:4.1f}dB "
              f"amp={bp['amp_imbalance_dB']:+5.2f}dB ph={bp['phase_imbalance_deg']:+5.1f}deg | "
              f"OE Sdd21={bo['Sdd21_dB']:+6.2f}dB CMRR={bo['CMRR_dB']:4.1f}dB "
              f"amp={bo['amp_imbalance_dB']:+5.2f}dB ph={bo['phase_imbalance_deg']:+5.1f}deg | SE_rms={se_rms:.4f}")
        rows.append(dict(f=float(fg), peec=bp, openems=bo, SE_rms=se_rms))
    return dict(Nn=mesh.Nn, Nb=mesh.Nb, peec_ms=res.timings_ms["total"], openems_ms=dt_oe, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", choices=("all", "microstrip", "sg13g2_inductor", "sg13g2_tf", "sg13g2_balun"), default="all")
    ap.add_argument("--out", help="Optional JSON output path")
    args = ap.parse_args()

    out = {}
    if args.case in ("all", "microstrip"):
        out["microstrip"] = bench_microstrip()
    if args.case in ("all", "sg13g2_inductor"):
        out["sg13g2_inductor"] = bench_sg13g2_inductor()
    if args.case in ("all", "sg13g2_tf"):
        out["sg13g2_tf"] = bench_sg13g2_transformer()
    if args.case in ("all", "sg13g2_balun"):
        out["sg13g2_balun"] = bench_sg13g2_balun()

    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved results to {args.out}")


if __name__ == "__main__":
    main()
