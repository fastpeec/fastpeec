"""True 3D Thick-Metal Full-Wave FEM Benchmark: Fast-PEEC v0.1 vs AWS Palace v0.20.0 (IHP SG13G2).

Unlike OpenEMS's 2D zero-thickness AddConductingSheet (which omits 3D sidewalls and
over-estimates straight-bar R_ac by ~36% at 70 GHz), AWS Palace models the exact 3D
thick metal volumes (TopMetal1 t=2.0 um, Metal1 t=0.42 um) cut out of the dielectric stack
with 1-sided surface impedance boundaries on all 6 faces, full conductive 50 Ohm-cm Si
substrate (sigma=2.0 S/m), oxide/passivation tan(delta), and full-wave radiation.

Evaluates:
  1) N=9 Lossy SG13G2 Inductors (R in {20, 28, 36} um x w in {3, 6, 10} um) @ 10/30/50/70 GHz
  2) Broadband Lossy SG13G2 Inductor (R=32, w=10 um) @ 10/30/50/70/80 GHz

Outputs: benchmarks/w3_palace_3d_sg13g2_20261229.json
"""
from __future__ import annotations

import json
import math
import os, shutil
import subprocess
import sys
import tempfile
import time
import numpy as np
from scipy.stats import kendalltau, spearmanr
import gmsh

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from fastpeec import Layout, MeshConfig, Mesher, Plate, Port, Solver, Stackup, Trace
from fastpeec.metrics import extract_inductor_2port

PALACE_BIN = os.environ.get("PALACE_BIN") or shutil.which("palace") or "palace"
PALACE_NP = "8"

CANDIDATES = [
    {"id": f"L{idx:02d}", "R": r, "w": w}
    for idx, (r, w) in enumerate(
        [(r, w) for r in (20.0, 28.0, 36.0) for w in (3.0, 6.0, 10.0)], 1
    )
]


def _add_xz_rect(occ, x0: float, x1: float, y: float, z0: float, z1: float) -> int:
    pts = [
        occ.addPoint(x0, y, z0),
        occ.addPoint(x1, y, z0),
        occ.addPoint(x1, y, z1),
        occ.addPoint(x0, y, z1),
    ]
    ls = [occ.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]
    return occ.addPlaneSurface([occ.addCurveLoop(ls)])


def run_palace_3d_inductor(ro: float, w: float, freqs_ghz: list[float], st: Stackup) -> tuple[dict, float]:
    """Build 3D thick-metal SG13G2 Gmsh mesh and solve with AWS Palace v0.20.0 Driven FEM."""
    yg = 8.0 if ro <= 20.0 else 10.0
    pts = [(-ro, yg), (-ro, ro), (ro, ro), (ro, -ro), (-ro, -ro), (-ro, -yg)]
    gnd_rect = (-ro - 12.0, -ro + 10.0, -yg - 8.0, yg + 8.0)
    c_m1 = st.conductors["Metal1"]
    c_tm1 = st.conductors["TopMetal1"]

    xy_pad = 150.0
    z_sub, z_ox, z_pas, z_top = 200.0, 214.22, 215.72, 330.0
    hw = 0.5 * w

    with tempfile.TemporaryDirectory(prefix="palace_sg13g2_") as tmpdir:
        msh_path = os.path.join(tmpdir, "ind3d.msh")
        out_dir = os.path.join(tmpdir, "out")

        t0_all = time.perf_counter()
        gmsh.initialize()
        gmsh.option.setNumber("General.Verbosity", 1)
        gmsh.model.add("sg13g2_ind3d")
        occ = gmsh.model.occ

        # 1) Dielectric boxes
        v_sub = occ.addBox(-xy_pad, -xy_pad, 0.0, 2 * xy_pad, 2 * xy_pad, z_sub)
        v_ox = occ.addBox(-xy_pad, -xy_pad, z_sub, 2 * xy_pad, 2 * xy_pad, z_ox - z_sub)
        v_pas = occ.addBox(-xy_pad, -xy_pad, z_ox, 2 * xy_pad, 2 * xy_pad, z_pas - z_ox)
        v_air = occ.addBox(-xy_pad, -xy_pad, z_pas, 2 * xy_pad, 2 * xy_pad, z_top - z_pas)

        # 2) 3D Thick TopMetal1 inductor (fused 3D bars, [z_bot, z_top])
        seg_boxes = []
        for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
            bx0, bx1 = min(x1, x2) - hw, max(x1, x2) + hw
            by0, by1 = min(y1, y2) - hw, max(y1, y2) + hw
            seg_boxes.append((3, occ.addBox(bx0, by0, c_tm1.z_bot, bx1 - bx0, by1 - by0, c_tm1.thickness)))
        if len(seg_boxes) > 1:
            tm1_fused, _ = occ.fuse([seg_boxes[0]], seg_boxes[1:])
        else:
            tm1_fused = seg_boxes

        # 3) 3D Thick Metal1 ground pad
        m1_box = [(3, occ.addBox(
            gnd_rect[0], gnd_rect[2], c_m1.z_bot,
            gnd_rect[1] - gnd_rect[0], gnd_rect[3] - gnd_rect[2], c_m1.thickness,
        ))]

        # Cut 3D thick metals out of oxide volume so all 6 faces become SIBC walls
        ox_cut, _ = occ.cut([(3, v_ox)], tm1_fused + m1_box)

        # 4) Vertical lumped port sheets at y = +yg and y = -yg spanning [M1.z_top, TM1.z_bot]
        s_p1 = _add_xz_rect(occ, -ro - hw, -ro + hw, yg, c_m1.z_top, c_tm1.z_bot)
        s_p2 = _add_xz_rect(occ, -ro - hw, -ro + hw, -yg, c_m1.z_top, c_tm1.z_bot)

        # Conformal boolean fragment of all dielectric volumes + port sheets
        occ.fragment([(3, v_sub), (3, v_pas), (3, v_air)] + ox_cut, [(2, s_p1), (2, s_p2)])
        occ.synchronize()

        # Classify volumes by z-center
        sub_v, ox_v, pas_v, air_v = [], [], [], []
        for _, vt in gmsh.model.getEntities(3):
            _, _, z0, _, _, z1 = gmsh.model.getBoundingBox(3, vt)
            zc = 0.5 * (z0 + z1)
            if zc < z_sub:
                sub_v.append(vt)
            elif zc < z_ox:
                ox_v.append(vt)
            elif zc < z_pas:
                pas_v.append(vt)
            else:
                air_v.append(vt)

        gmsh.model.addPhysicalGroup(3, sub_v, tag=1, name="SUB")
        gmsh.model.addPhysicalGroup(3, ox_v, tag=2, name="OX")
        gmsh.model.addPhysicalGroup(3, pas_v, tag=3, name="PAS")
        gmsh.model.addPhysicalGroup(3, air_v, tag=4, name="AIR")

        # Classify surfaces: PEC bottom, ABC outer, Port 1/2, TM1 cavity walls, M1 cavity walls
        pec_s, abc_s, p1_s, p2_s, tm1_s, m1_s = [], [], [], [], [], []
        for _, st_id in gmsh.model.getEntities(2):
            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(2, st_id)
            if abs(zmin) < 1e-3 and abs(zmax) < 1e-3:
                pec_s.append(st_id)
            elif (abs(xmin + xy_pad) < 1e-2 and abs(xmax + xy_pad) < 1e-2) or \
                 (abs(xmin - xy_pad) < 1e-2 and abs(xmax - xy_pad) < 1e-2) or \
                 (abs(ymin + xy_pad) < 1e-2 and abs(ymax + xy_pad) < 1e-2) or \
                 (abs(ymin - xy_pad) < 1e-2 and abs(ymax - xy_pad) < 1e-2) or \
                 (abs(zmin - z_top) < 1e-2 and abs(zmax - z_top) < 1e-2):
                abc_s.append(st_id)
            elif abs(ymin - yg) < 1e-2 and abs(ymax - yg) < 1e-2 and \
                 xmin >= -ro - hw - 0.1 and xmax <= -ro + hw + 0.1 and \
                 zmin >= c_m1.z_top - 0.1 and zmax <= c_tm1.z_bot + 0.1:
                p1_s.append(st_id)
            elif abs(ymin + yg) < 1e-2 and abs(ymax + yg) < 1e-2 and \
                 xmin >= -ro - hw - 0.1 and xmax <= -ro + hw + 0.1 and \
                 zmin >= c_m1.z_top - 0.1 and zmax <= c_tm1.z_bot + 0.1:
                p2_s.append(st_id)
            else:
                # Cavity boundary surfaces have ONLY 1 adjacent volume (inside OX)
                adj_v, _ = gmsh.model.getAdjacencies(2, st_id)
                if len(adj_v) == 1:
                    zc = 0.5 * (zmin + zmax)
                    if c_tm1.z_bot - 0.1 <= zc <= c_tm1.z_top + 0.1:
                        tm1_s.append(st_id)
                    elif c_m1.z_bot - 0.1 <= zc <= c_m1.z_top + 0.1:
                        m1_s.append(st_id)

        assert len(p1_s) >= 1 and len(p2_s) >= 1, f"Missing ports: P1={p1_s}, P2={p2_s}"
        assert len(tm1_s) >= 6 and len(m1_s) >= 6, f"Missing 3D metal walls: TM1={len(tm1_s)}, M1={len(m1_s)}"

        gmsh.model.addPhysicalGroup(2, pec_s, tag=10, name="PEC")
        gmsh.model.addPhysicalGroup(2, abc_s, tag=11, name="ABC")
        gmsh.model.addPhysicalGroup(2, tm1_s, tag=12, name="TM1_SIBC")
        gmsh.model.addPhysicalGroup(2, m1_s, tag=13, name="M1_SIBC")
        gmsh.model.addPhysicalGroup(2, p1_s, tag=14, name="PORT1")
        gmsh.model.addPhysicalGroup(2, p2_s, tag=15, name="PORT2")

        # Local tetrahedral refinement around the 3D inductor & ground pad
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "SurfacesList", tm1_s + m1_s + p1_s + p2_s)
        f_th = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_th, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_th, "SizeMin", min(1.5, 0.45 * w))
        gmsh.model.mesh.field.setNumber(f_th, "SizeMax", 35.0)
        gmsh.model.mesh.field.setNumber(f_th, "DistMin", 3.0)
        gmsh.model.mesh.field.setNumber(f_th, "DistMax", 70.0)
        gmsh.model.mesh.field.setAsBackgroundMesh(f_th)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)

        gmsh.model.mesh.generate(3)
        gmsh.write(msh_path)
        gmsh.finalize()

        cfg = {
            "Problem": {"Type": "Driven", "Verbose": 0, "Output": out_dir},
            "Model": {"Mesh": msh_path, "L0": 1.0e-6},
            "Domains": {
                "Materials": [
                    {"Attributes": [1], "Permittivity": 11.9, "Permeability": 1.0, "Conductivity": 2.0},
                    {"Attributes": [2], "Permittivity": 4.1, "Permeability": 1.0, "LossTan": 0.002},
                    {"Attributes": [3], "Permittivity": 6.6, "Permeability": 1.0, "LossTan": 0.004},
                    {"Attributes": [4], "Permittivity": 1.0, "Permeability": 1.0},
                ]
            },
            "Boundaries": {
                "PEC": {"Attributes": [10]},
                "Absorbing": {"Attributes": [11], "Order": 1},
                "Conductivity": [
                    {"Attributes": [12], "Conductivity": c_tm1.sigma, "Thickness": c_tm1.thickness},
                    {"Attributes": [13], "Conductivity": c_m1.sigma, "Thickness": c_m1.thickness},
                ],
                "LumpedPort": [
                    {"Index": 1, "Attributes": [14], "R": 50.0, "Direction": "+Z", "Excitation": True},
                    {"Index": 2, "Attributes": [15], "R": 50.0, "Direction": "+Z", "Excitation": False},
                ],
            },
            "Solver": {
                "Order": 1,
                "Driven": {"Samples": [{"Type": "Point", "Freq": freqs_ghz}]},
                "Linear": {"Type": "MUMPS", "Tol": 1e-8},
            },
        }
        cfg_path = os.path.join(tmpdir, "palace.json")
        with open(cfg_path, "w") as f:
            json.dump(cfg, f)

        proc = subprocess.run([PALACE_BIN, "-np", PALACE_NP, cfg_path], capture_output=True, text=True)
        wall_ms = (time.perf_counter() - t0_all) * 1e3
        if proc.returncode != 0:
            raise RuntimeError(f"Palace failed: {proc.stdout[-400:]}\n{proc.stderr[-400:]}")

        arr = np.atleast_2d(np.loadtxt(os.path.join(out_dir, "port-S.csv"), delimiter=",", skiprows=1))
        out = {}
        for row in arr:
            fg = float(row[0])
            s11 = 10.0 ** (row[1] / 20.0) * np.exp(1j * np.deg2rad(row[2]))
            s21 = 10.0 ** (row[3] / 20.0) * np.exp(1j * np.deg2rad(row[4]))
            S = np.array([[s11, s21], [s21, s11]], dtype=complex)
            Z = 50.0 * (np.eye(2) + S) @ np.linalg.inv(np.eye(2) - S)
            m = extract_inductor_2port(Z, fg)
            out[f"{int(round(fg))}G"] = {
                "L_palace": round(float(m["L_diff_pH"]), 2),
                "Q_palace": round(float(m["Q_diff"]), 2),
                "R_palace": round(float(m["R_diff_ohm"]), 3),
            }
        return out, wall_ms


def _rank_stats(pv: list[float], ov: list[float], ids: list[str]) -> dict:
    rho, pr = spearmanr(pv, ov)
    tau, _ = kendalltau(pv, ov)
    t3p = set(ids[i] for i in np.argsort(pv)[::-1][:3])
    t3o = set(ids[i] for i in np.argsort(ov)[::-1][:3])
    bo = ids[int(np.argmax(ov))]
    errs = [100.0 * (p / o - 1.0) for p, o in zip(pv, ov)]
    return {
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(f"{pr:.3e}"),
        "kendall_tau": round(float(tau), 4),
        "top3_peec": sorted(t3p),
        "top3_palace": sorted(t3o),
        "top3_overlap": len(t3p & t3o),
        "palace_best_in_peec_top3": bo in t3p,
        "palace_best_id": bo,
        "rel_err_pct_median": round(float(np.median(errs)), 1),
        "rel_err_pct_min": round(float(min(errs)), 1),
        "rel_err_pct_max": round(float(max(errs)), 1),
    }


def main() -> None:
    st = Stackup.ihp_sg13g2_open()
    freqs4 = [10.0, 30.0, 50.0, 70.0]
    cfg = MeshConfig(lmax_um=16.0, wmax_um=3.5, max_nw=4, include_sidewalls=True)

    sw = Solver(st)
    sw.solve(Mesher(st, MeshConfig()).build(Layout(
        traces=[Trace([(0.0, 0.0), (20.0, 0.0)], 5.0, "TopMetal1", "W")],
        ports=[Port("P1", (0.0, 0.0), "TopMetal1"), Port("P2", (20.0, 0.0), "TopMetal1")],
    )), np.array(freqs4), include_loss=True)

    print("=== True 3D-vs-3D Benchmark: Fast-PEEC v0.1 vs AWS Palace v0.20.0 (IHP SG13G2) ===", flush=True)
    rows = []
    for cand in CANDIDATES:
        ro, w = cand["R"], cand["w"]
        yg = 8.0 if ro <= 20.0 else 10.0
        pts = [(-ro, yg), (-ro, ro), (ro, ro), (ro, -ro), (-ro, -ro), (-ro, -yg)]
        gnd_rect = (-ro - 12.0, -ro + 10.0, -yg - 8.0, yg + 8.0)
        lay = Layout(
            traces=[Trace(pts, width=w, layer="TopMetal1", net="IND")],
            plates=[Plate(gnd_rect, "Metal1", net="GND", nx=3, ny=4)],
            ports=[
                Port("P1", (-ro, yg), "TopMetal1", ref=(-ro, yg), ref_layer="Metal1"),
                Port("P2", (-ro, -yg), "TopMetal1", ref=(-ro, -yg), ref_layer="Metal1"),
            ],
        )
        t0 = time.perf_counter()
        mesh = Mesher(st, cfg).build(lay)
        res_p = sw.solve(mesh, np.array(freqs4), include_loss=True, afs=False)
        peec_ms = (time.perf_counter() - t0) * 1e3

        pal_f, pal_ms = run_palace_3d_inductor(ro, w, freqs4, st)
        fd = {}
        for i, fg in enumerate(freqs4):
            fk = f"{int(fg)}G"
            mp = extract_inductor_2port(res_p.Z[i], fg)
            fd[fk] = {
                "L_peec": round(float(mp["L_diff_pH"]), 2),
                "Q_peec": round(float(mp["Q_diff"]), 2),
                "R_peec": round(float(mp["R_diff_ohm"]), 3),
                **pal_f[fk],
            }
        row = {**cand, "peec_warm_ms": round(peec_ms, 2), "palace_ms": round(pal_ms, 1), "freq_data": fd}
        rows.append(row)
        print(
            f"  {cand['id']} (R={ro:2.0f},w={w:2.0f}) | PEEC={peec_ms:4.1f}ms vs Palace={pal_ms/1e3:5.1f}s | "
            f"Q@10/30/50/70G={fd['10G']['Q_peec']:4.1f}/{fd['30G']['Q_peec']:4.1f}/{fd['50G']['Q_peec']:4.1f}/{fd['70G']['Q_peec']:4.1f} "
            f"vs Palace {fd['10G']['Q_palace']:4.1f}/{fd['30G']['Q_palace']:4.1f}/{fd['50G']['Q_palace']:4.1f}/{fd['70G']['Q_palace']:4.1f} | "
            f"L50={fd['50G']['L_peec']:5.1f}/{fd['50G']['L_palace']:5.1f}",
            flush=True,
        )

    # Also run R=32, w=10 broadband inductor @ 10/30/50/70/80 GHz
    f5 = [10.0, 30.0, 50.0, 70.0, 80.0]
    ro, w, yg = 32.0, 10.0, 10.0
    pts32 = [(-ro, yg), (-ro, ro), (ro, ro), (ro, -ro), (-ro, -ro), (-ro, -yg)]
    lay32 = Layout(
        traces=[Trace(pts32, width=w, layer="TopMetal1", net="IND")],
        plates=[Plate((-ro - 12.0, -ro + 10.0, -yg - 8.0, yg + 8.0), "Metal1", net="GND", nx=3, ny=4)],
        ports=[
            Port("P1", (-ro, yg), "TopMetal1", ref=(-ro, yg), ref_layer="Metal1"),
            Port("P2", (-ro, -yg), "TopMetal1", ref=(-ro, -yg), ref_layer="Metal1"),
        ],
    )
    t0 = time.perf_counter()
    res32 = sw.solve(Mesher(st, cfg).build(lay32), np.array(f5), include_loss=True, afs=False)
    peec32_ms = (time.perf_counter() - t0) * 1e3
    pal32, pal32_ms = run_palace_3d_inductor(ro, w, f5, st)
    bb32 = {"peec_warm_ms": round(peec32_ms, 2), "palace_ms": round(pal32_ms, 1), "freq_data": {}}
    print("\n=== Broadband Lossy Inductor (R=32, w=10, 3D Thick TM1) vs AWS Palace ===")
    for i, fg in enumerate(f5):
        fk = f"{int(fg)}G"
        mp = extract_inductor_2port(res32.Z[i], fg)
        d = {
            "L_peec": round(float(mp["L_diff_pH"]), 2),
            "Q_peec": round(float(mp["Q_diff"]), 2),
            "R_peec": round(float(mp["R_diff_ohm"]), 3),
            **pal32[fk],
        }
        bb32["freq_data"][fk] = d
        eL = 100.0 * (d["L_peec"] / d["L_palace"] - 1.0)
        eQ = 100.0 * (d["Q_peec"] / d["Q_palace"] - 1.0)
        print(f"  @{fk:3s} | L={d['L_peec']:5.1f}/{d['L_palace']:5.1f} pH ({eL:+5.1f}%) | Q={d['Q_peec']:5.2f}/{d['Q_palace']:5.2f} ({eQ:+5.1f}%) | R={d['R_peec']:.2f}/{d['R_palace']:.2f} Ohm")

    ids = [r["id"] for r in rows]
    by_freq = {}
    print("\n=== N=9 Lossy SG13G2 Inductors: Fast-PEEC vs AWS Palace 3D Thick-Metal FEM ===")
    tot_p = sum(r["peec_warm_ms"] for r in rows)
    tot_pal = sum(r["palace_ms"] for r in rows)
    print(f"  Total 9-cand sweep: PEEC={tot_p:.0f}ms vs Palace={tot_pal/1e3:.1f}s ({tot_pal/tot_p:.0f}x faster)")
    for fg in freqs4:
        fk = f"{int(fg)}G"
        qs = _rank_stats([r["freq_data"][fk]["Q_peec"] for r in rows], [r["freq_data"][fk]["Q_palace"] for r in rows], ids)
        ls = _rank_stats([r["freq_data"][fk]["L_peec"] for r in rows], [r["freq_data"][fk]["L_palace"] for r in rows], ids)
        by_freq[fk] = {"Q": qs, "L": ls}
        print(
            f"  @{fk:3s} | Q: rho={qs['spearman_rho']:+.4f}, Top3={qs['top3_overlap']}/3, "
            f"Pal#1({qs['palace_best_id']}) in Top3={qs['palace_best_in_peec_top3']}, "
            f"med={qs['rel_err_pct_median']:+.1f}% [{qs['rel_err_pct_min']:+.1f}%, {qs['rel_err_pct_max']:+.1f}%] | "
            f"L: rho={ls['spearman_rho']:+.4f}, med={ls['rel_err_pct_median']:+.1f}% [{ls['rel_err_pct_min']:+.1f}%, {ls['rel_err_pct_max']:+.1f}%]"
        )

    out_json = {
        "reference_solver": "AWS Palace v0.20.0 (3D Driven FEM, Order=1, MUMPS, 3D thick-metal SIBC)",
        "n_candidates": len(rows),
        "freqs_ghz": freqs4,
        "total_peec_warm_ms": round(tot_p, 1),
        "total_palace_ms": round(tot_pal, 1),
        "speedup_sweep_total": round(tot_pal / tot_p, 1),
        "by_freq": by_freq,
        "candidates": rows,
        "broadband_r32_w10": bb32,
    }
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "w3_palace_3d_sg13g2_20261229.json")
    with open(out_path, "w") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
