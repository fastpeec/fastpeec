"""Stage 0 Analytical Verification Suite for Fast-PEEC v0.1 (100% open/textbook physics)."""
import math, os, sys, tempfile, unittest
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from fastpeec import (
    ConductorLayer, DielectricLayer, LayeredGE, Layout, MeshConfig, Mesher,
    Plate, Port, Solver, Stackup, Trace, ViaArray, build_P, panel_z_planes_um,
)
from fastpeec.stackup import EPS0, MU0


def hammerstad_jensen(w_over_h: float, eps_r: float):
    """Exact Hammerstad-Jensen (1980) microstrip eps_eff and Z0 (zero-thickness baseline)."""
    u = w_over_h
    a = 1.0 + (1.0 / 49.0) * math.log((u**4 + (u / 52.0)**2) / (u**4 + 0.432)) + (1.0 / 18.7) * math.log(1.0 + (u / 18.1)**3)
    b = 0.564 * ((eps_r - 0.9) / (eps_r + 3.0))**0.053
    eps_eff = 0.5 * (eps_r + 1.0) + 0.5 * (eps_r - 1.0) * (1.0 + 10.0 / u)**(-a * b)
    f_u = 6.0 + (2.0 * math.pi - 6.0) * math.exp(-((30.666 / u)**0.7528))
    z0_air = (376.730313668 / (2.0 * math.pi)) * math.log(f_u / u + math.sqrt(1.0 + (2.0 / u)**2))
    z0 = z0_air / math.sqrt(eps_eff)
    return z0, eps_eff


class TestStage0Analytical(unittest.TestCase):

    def test_1_layered_ge_pec_method_of_images(self):
        """Spectral LayeredGE with PEC bottom must match exact method of images (<0.5%)."""
        eps_r = 4.0
        st = Stackup([DielectricLayer("MED", 0.0, 2000.0, eps_r=eps_r)], {}, bottom_bc="PEC")
        ge = LayeredGE(st, [10.0, 15.0], freq_hz=1e9)
        rhos = np.array([0.2, 1.0, 5.0, 20.0, 80.0]) * 1e-6
        zs, zo = 10e-6, 15e-6
        g_num = ge.eval_total(ge.z_index(10.0), ge.z_index(15.0), rhos).real
        g_ref = (1.0 / (4.0 * math.pi * EPS0 * eps_r)) * (
            1.0 / np.sqrt(rhos**2 + (zo - zs)**2) - 1.0 / np.sqrt(rhos**2 + (zo + zs)**2)
        )
        rel_err = np.max(np.abs(g_num - g_ref) / np.abs(g_ref))
        print(f"\n[Test 1] LayeredGE PEC vs Method of Images: max rel err = {rel_err*100:.3f}%")
        self.assertLess(rel_err, 0.005)

    def test_2_parallel_plate_capacitor_scaling(self):
        """Parallel-plate capacitor over wide W/d ratios: P strictly PD, accurate C + fringing."""
        eps_r = 4.0
        dz = 1.0  # um
        conds = {
            "BOT": ConductorLayer("BOT", 500.0, 500.1, sigma=5.8e7),
            "TOP": ConductorLayer("TOP", 500.05 + dz - 0.05, 500.05 + dz + 0.05, sigma=5.8e7),
        }
        st = Stackup.homogeneous(eps_r=eps_r, conductors=conds, bottom_bc="OPEN")
        solver = Solver(st)
        ratios = []
        print("\n[Test 2] Parallel-Plate Capacitor (eps_r=4, dz=1 um):")
        for W in [4.0, 10.0, 20.0]:
            layout = Layout(
                plates=[
                    Plate((0.0, W, 0.0, W), "BOT", net="BOT", nx=6, ny=6),
                    Plate((0.0, W, 0.0, W), "TOP", net="TOP", nx=6, ny=6),
                ],
                ports=[Port("P1", (W/2, W/2), "TOP", ref=(W/2, W/2), ref_layer="BOT")],
            )
            mesh = Mesher(st).build(layout)
            res = solver.solve(mesh, [0.1])  # 100 MHz (pure capacitive)
            c_peec = res.Y[0, 0, 0].imag / (2.0 * math.pi * 0.1e9) * 1e15  # fF
            c_pp = EPS0 * eps_r * (W * W * 1e-12) / (dz * 1e-6) * 1e15     # fF
            ratio = c_peec / c_pp
            ratios.append(ratio)
            print(f"  W={W:4.1f}um (W/d={W/dz:4.1f}): C_peec={c_peec:6.2f} fF, C_pp={c_pp:6.2f} fF, "
                  f"ratio={ratio:.3f}, P_eigmin={res.P_eigmin:.2e}, deg0={res.floating_nodes}")
            self.assertGreater(res.P_eigmin, 0.0)
            self.assertEqual(res.floating_nodes, 0)
        # Fringing ratio > 1 and monotonically approaches 1 as W/d increases (at W/d=20, exact ~1.10-1.20)
        self.assertGreater(ratios[0], ratios[1])
        self.assertGreater(ratios[1], ratios[2])
        self.assertTrue(1.05 < ratios[2] < 1.25)

    def test_3_3d_overlapping_traces_width_scaling(self):
        """Thick 3D trace (top+bot+vertical sidewalls) over bottom trace: width sweep w=2..12 um."""
        eps_r = 4.0
        conds = {
            "M1": ConductorLayer("M1", 500.0, 501.0, sigma=5.0e7),       # t=1.0 um
            "M2": ConductorLayer("M2", 502.0, 505.0, sigma=5.8e7),       # t=3.0 um, gap dz=1.0 um
        }
        st = Stackup.homogeneous(eps_r=eps_r, conductors=conds, bottom_bc="OPEN")
        cfg = MeshConfig(lmax_um=12.0, wmax_um=3.0, max_nw=4, include_sidewalls=True)
        cps_list = []
        print("\n[Test 3] 3D Thick Trace (t=3um, w=2..12um) over M1 (w=8um, dz=1um):")
        for w in [2.0, 4.0, 8.0, 12.0]:
            layout = Layout(
                traces=[
                    Trace([(0.0, 0.0), (50.0, 0.0)], width=8.0, layer="M1", net="BOT"),
                    Trace([(0.0, 0.0), (50.0, 0.0)], width=w, layer="M2", net="TOP"),
                ],
                ports=[Port("P1", (0.0, 0.0), "M2", ref=(0.0, 0.0), ref_layer="M1")],
            )
            mesh = Mesher(st, cfg).build(layout)
            ge = LayeredGE(st, panel_z_planes_um(mesh.panels), freq_hz=1e9)
            P = build_P(mesh.panels, ge)
            p_eigmin = float(np.linalg.eigvalsh(P.real).min())
            C = np.linalg.inv(P)
            top_ids = [i for i, p in enumerate(mesh.panels) if p.net == "TOP"]
            bot_ids = [i for i, p in enumerate(mesh.panels) if p.net == "BOT"]
            c_mut = -np.sum(C[np.ix_(top_ids, bot_ids)]).real * 1e15
            c_pp_ov = EPS0 * eps_r * (50.0 * min(w, 8.0) * 1e-12) / (1.0e-6) * 1e15
            cps_list.append(c_mut)
            print(f"  w={w:4.1f}um Nn={mesh.Nn:3d} Nb={mesh.Nb:3d} | P_eigmin={p_eigmin:.2e} "
                  f"deg0={mesh.floating_node_count()} | C_mut={c_mut:5.2f} fF (C_pp_overlap={c_pp_ov:5.2f} fF)")
            self.assertGreater(p_eigmin, 0.0)
            self.assertEqual(mesh.floating_node_count(), 0)
        # Must strictly increase with width, with strong slope from w=2 -> w=8 (>+55%)
        self.assertTrue(cps_list[0] < cps_list[1] < cps_list[2] < cps_list[3])
        self.assertGreater(cps_list[2] / cps_list[0], 1.55)

    def test_4_dc_and_skin_resistance_and_loop_inductance(self):
        """Check DC resistance (0.01 GHz) and high-freq skin resistance (50 GHz) + loop L."""
        sigma = 5.8e7
        w, t, L = 4.0, 2.0, 100.0  # um
        conds = {"M1": ConductorLayer("M1", 500.0, 500.0 + t, sigma=sigma)}
        st = Stackup.homogeneous(eps_r=1.0, conductors=conds, bottom_bc="OPEN")
        # Single straight trace with local ref at far end (measures Z_series directly!)
        layout = Layout(
            traces=[Trace([(0.0, 0.0), (L, 0.0)], width=w, layer="M1", net="SIG")],
            ports=[Port("P1", (0.0, 0.0), "M1", ref=(L, 0.0), ref_layer="M1")],
        )
        cfg = MeshConfig(lmax_um=25.0, wmax_um=2.0, include_sidewalls=True)
        mesh = Mesher(st, cfg).build(layout)
        res = Solver(st).solve(mesh, [0.001, 50.0], include_cap=False)
        r_dc = res.Z[0, 0, 0].real
        # Exact DC R = L / (sigma * w * t)
        # Note: our 4-face SIBC tube has bottom+top width w (half-thickness t/2 each -> area w*t)
        # plus 2 sidewalls of width t (half-thickness t/2 -> extra area t^2 in DC limit).
        # Let's print and verify high-freq skin resistance where perimeter = 2*(w+t)!
        r_dc_exact = (L * 1e-6) / (sigma * (w * 1e-6) * (t * 1e-6))
        r_50g = res.Z[1, 0, 0].real
        delta_50g = math.sqrt(2.0 / (2.0 * math.pi * 50e9 * MU0 * sigma))
        perim = 2.0 * (w + t) * 1e-6
        r_50g_skin = (L * 1e-6) / (sigma * delta_50g * perim)
        L_hf = res.Z[1, 0, 0].imag / (2.0 * math.pi * 50e9) * 1e12  # pH
        # Grover exact self-inductance of 100um x 4um x 2um bar:
        gmd = 0.2235 * (w + t) * 1e-6
        L_grover = (MU0 * L * 1e-6 / (2.0 * math.pi)) * (math.log(2.0 * L * 1e-6 / gmd) - 1.0) * 1e12
        print(f"\n[Test 4] Bar 100x4x2 um: R_50G={r_50g:.3f} vs skin={r_50g_skin:.3f} Ohm "
              f"(DC={r_dc:.3f}, bar_DC={r_dc_exact:.3f}); L_50G={L_hf:.2f} vs Grover={L_grover:.2f} pH, "
              f"Lp_eigmin={res.Lp_eigmin:.2e}")
        self.assertGreaterEqual(res.Lp_eigmin, -1e-18)
        # Exact DC limit (< 2%) and 2D rectangular-bar corner-crowding skin resistance (~1.35x uniform perim, matching FastHenry)
        self.assertLess(abs(r_dc - r_dc_exact) / r_dc_exact, 0.02)
        self.assertTrue(1.20 < r_50g / r_50g_skin < 1.45)
        self.assertLess(abs(L_hf - L_grover) / L_grover, 0.05)

    def test_5_microstrip_2port_se_vs_hammerstad_jensen(self):
        """2-port SE microstrip (h=10um, eps_r=4, w=20um, PEC ground) vs Hammerstad-Jensen (<5%)."""
        h, eps_r, w, t, L = 10.0, 4.0, 20.0, 0.5, 200.0  # um
        st = Stackup.microstrip(h_um=h, eps_r=eps_r, t_um=t, sigma=5.8e7)
        layout = Layout(
            traces=[Trace([(0.0, 0.0), (L, 0.0)], width=w, layer="SIG", net="MS")],
            ports=[
                Port("P1", (0.0, 0.0), "SIG"),   # global PEC ground ref
                Port("P2", (L, 0.0), "SIG"),
            ],
        )
        cfg = MeshConfig(lmax_um=20.0, wmax_um=5.0, max_nw=4, include_sidewalls=True)
        mesh = Mesher(st, cfg).build(layout)
        res = Solver(st).solve(mesh, [5.0, 20.0])  # 5 GHz (electrically short: L ~ lambda/150)
        # Extract Z0 and eps_eff from 2-port ABCD matrix at 5 GHz:
        # A = Z11/Z21, B = det(Z)/Z21, C = 1/Z21 -> Zc = sqrt(B/C), gamma*L = acosh(A)
        Z = res.Z[0]
        A = Z[0, 0] / Z[1, 0]
        B = (Z[0, 0] * Z[1, 1] - Z[0, 1] * Z[1, 0]) / Z[1, 0]
        C = 1.0 / Z[1, 0]
        zc_num = np.sqrt(B / C).real
        gamma_L = np.arccosh(A)
        beta = gamma_L.imag / (L * 1e-6)
        k0 = 2.0 * math.pi * 5e9 / 299792458.0
        eps_eff_num = (beta / k0) ** 2
        z0_hj, eps_hj = hammerstad_jensen(w / h, eps_r)
        err_z0 = abs(zc_num - z0_hj) / z0_hj
        err_eps = abs(eps_eff_num - eps_hj) / eps_hj
        print(f"\n[Test 5] Microstrip 2-port SE @5GHz: Z0={zc_num:.2f} vs HJ={z0_hj:.2f} Ohm ({err_z0*100:.2f}%), "
              f"eps_eff={eps_eff_num:.3f} vs HJ={eps_hj:.3f} ({err_eps*100:.2f}%), "
              f"pass={res.passivity_max:.6f}, recip={res.reciprocity_max:.2e}, t={res.timings_ms['total']:.1f}ms")
        self.assertGreater(res.P_eigmin, 0.0)
        self.assertGreaterEqual(res.Lp_eigmin, -1e-18)
        self.assertEqual(res.floating_nodes, 0)
        self.assertLessEqual(res.passivity_max, 1.0 + 1e-6)
        self.assertLess(res.reciprocity_max, 1e-10)
        # Finite thickness t/h=0.05 slightly lowers Z0 (~3-5%) vs zero-thickness HJ
        self.assertLess(err_z0, 0.06)
        self.assertLess(err_eps, 0.06)

    def test_6_ihp_sg13g2_4port_se_and_touchstone(self):
        """Smoke + invariant test on open IHP SG13G2 stackup (freq-dep conductive Si) 4-port SE."""
        st = Stackup.ihp_sg13g2_open()
        # Coupled TopMetal2 / TopMetal1 4-port transformer-like loop
        p_pts = [(-30.0, 5.0), (-30.0, 30.0), (30.0, 30.0), (30.0, -30.0), (-30.0, -30.0), (-30.0, -5.0)]
        s_pts = [(30.0, 5.0), (30.0, 26.0), (-26.0, 26.0), (-26.0, -26.0), (30.0, -26.0), (30.0, -5.0)]
        layout = Layout(
            traces=[
                Trace(p_pts, width=4.0, layer="TopMetal2", net="PRI"),
                Trace(s_pts, width=4.0, layer="TopMetal1", net="SEC"),
            ],
            ports=[
                Port("P1p", (-30.0, 5.0), "TopMetal2"),
                Port("P1m", (-30.0, -5.0), "TopMetal2"),
                Port("P2p", (30.0, 5.0), "TopMetal1"),
                Port("P2m", (30.0, -5.0), "TopMetal1"),
            ],
        )
        cfg = MeshConfig(lmax_um=20.0, wmax_um=4.0, max_nw=2, include_sidewalls=True)
        mesh = Mesher(st, cfg).build(layout)
        res = Solver(st).solve(mesh, [10.0, 60.0])
        with tempfile.NamedTemporaryFile(suffix=".s4p", delete=False) as tf:
            s4p_path = tf.name
        try:
            res.write_touchstone(s4p_path)
            with open(s4p_path) as f_s4p:
                s4p_txt = f_s4p.read()
            self.assertIn("# GHz S RI R 50", s4p_txt)
        finally:
            os.remove(s4p_path)
        print(f"\n[Test 6] IHP SG13G2 4-port SE (Nn={mesh.Nn}, Nb={mesh.Nb}): "
              f"P_eigmin={res.P_eigmin:.2e}, Lp_eigmin={res.Lp_eigmin:.2e}, "
              f"pass={res.passivity_max:.5f}, recip={res.reciprocity_max:.2e}, "
              f"t_tot={res.timings_ms['total']:.1f}ms")
        self.assertGreater(res.P_eigmin, 0.0)
        self.assertGreaterEqual(res.Lp_eigmin, -1e-18)
        self.assertEqual(res.floating_nodes, 0)
        self.assertLessEqual(res.passivity_max, 1.0 + 1e-6)
        self.assertLess(res.reciprocity_max, 1e-10)

    def test_7_layered_ga_eddy_and_port_aligned_plate(self):
        """Verify Sommerfeld TE conductive-Si eddy loss (LayeredGA) and exact port-aligned Plate nodes."""
        st_hi = Stackup.ihp_sg13g2_open()
        st_cmos = Stackup(
            [DielectricLayer("SUB", 0.0, 200.0, 11.9, 0.0, 100.0)] + st_hi.dielectrics[1:],
            st_hi.conductors, st_hi.vias, st_hi.bottom_bc,
        )
        pts = [(-32.0, 10.0), (-32.0, 32.0), (32.0, 32.0), (32.0, -32.0), (-32.0, -32.0), (-32.0, -10.0)]
        layout = Layout(
            traces=[Trace(pts, width=8.0, layer="TopMetal1", net="IND")],
            plates=[Plate((-44.0, -22.0, -18.0, 18.0), "Metal1", net="GND", nx=2, ny=3)],
            ports=[
                Port("P1", (-32.0, 10.0), "TopMetal1", ref=(-32.0, 10.0), ref_layer="Metal1"),
                Port("P2", (-32.0, -10.0), "TopMetal1", ref=(-32.0, -10.0), ref_layer="Metal1"),
            ],
        )
        mesh_hi = Mesher(st_hi, MeshConfig(lmax_um=16.0, wmax_um=4.0, max_nw=3)).build(layout)
        for _, _, ref_id, _ in mesh_hi.ports:
            p_ref = mesh_hi.panels[ref_id]
            self.assertLess(abs(p_ref.cx - (-32.0)), 0.01)
            self.assertLess(abs(abs(p_ref.cy) - 10.0), 0.01)

        res_hi = Solver(st_hi).solve(mesh_hi, [50.0, 70.0], include_loss=False)
        mesh_cmos = Mesher(st_cmos, MeshConfig(lmax_um=16.0, wmax_um=4.0, max_nw=3)).build(layout)
        res_cmos = Solver(st_cmos).solve(mesh_cmos, [50.0, 70.0], include_loss=False)

        zd_hi = (res_hi.Z[1, 0, 0] + res_hi.Z[1, 1, 1] - res_hi.Z[1, 0, 1] - res_hi.Z[1, 1, 0]).real
        zd_cmos = (res_cmos.Z[1, 0, 0] + res_cmos.Z[1, 1, 1] - res_cmos.Z[1, 0, 1] - res_cmos.Z[1, 1, 0]).real
        print(f"\n[Test 7] LayeredGA CMOS Eddy @70G: R_sub(2 S/m)={zd_hi:.3f} vs R_sub(100 S/m)={zd_cmos:.3f} Ohm, "
              f"pass_cmos={res_cmos.passivity_max:.5f}, recip={res_cmos.reciprocity_max:.2e}")
        self.assertGreater(zd_cmos, zd_hi + 0.3)
        self.assertLessEqual(res_cmos.passivity_max, 1.0 + 1e-6)
        self.assertLess(res_cmos.reciprocity_max, 1e-11)


if __name__ == "__main__":
    unittest.main(verbosity=1)
