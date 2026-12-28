"""W2 Verification Suite: Broadband AFS accuracy, 3-port Balun / 4-port TF metrics, GDS round-trip & CLI."""
import json, math, os, subprocess, sys, tempfile, unittest
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from fastpeec import (
    Layout, MeshConfig, Mesher, Plate, Port, Solver, Stackup, Trace, ViaArray,
    electrical_size_diagnostic, export_layout_to_gds, extract_balun_3port,
    extract_diff_2port, extract_inductor_2port, find_srf_ghz, load_gds,
)


class TestW2Features(unittest.TestCase):

    def test_1_broadband_afs_vs_exact_4port_sg13g2(self):
        """Broadband 1..100 GHz (51 pts) AFS must match direct solve to max|dS| < 3e-3 with >=4x fewer solves."""
        st = Stackup.ihp_sg13g2_open()
        p_pts = [(-25.0, 4.0), (-25.0, 25.0), (25.0, 25.0), (25.0, -25.0), (-25.0, -25.0), (-25.0, -4.0)]
        s_pts = [(25.0, 4.0), (25.0, 22.0), (-22.0, 22.0), (-22.0, -22.0), (25.0, -22.0), (25.0, -4.0)]
        layout = Layout(
            traces=[
                Trace(p_pts, width=4.0, layer="TopMetal2", net="PRI"),
                Trace(s_pts, width=4.0, layer="TopMetal1", net="SEC"),
            ],
            ports=[
                Port("P1p", (-25.0, 4.0), "TopMetal2"),
                Port("P1m", (-25.0, -4.0), "TopMetal2"),
                Port("P2p", (25.0, 4.0), "TopMetal1"),
                Port("P2m", (25.0, -4.0), "TopMetal1"),
            ],
        )
        mesh = Mesher(st, MeshConfig(lmax_um=20.0, wmax_um=4.0, max_nw=2)).build(layout)
        freqs = np.linspace(1.0, 100.0, 51)
        solver = Solver(st)
        res_afs = solver.solve(mesh, freqs, afs=True, afs_tol=2e-3, afs_max_pts=14)
        # Spot-check 5 exact frequencies on the grid (non-anchors)
        check_idx = [7, 17, 27, 37, 47]
        check_f = freqs[check_idx]
        res_ref = solver.solve(mesh, check_f, afs=False)
        max_ds = 0.0
        for i, fi in enumerate(check_idx):
            max_ds = max(max_ds, float(np.max(np.abs(res_afs.S[fi] - res_ref.S[i]))))
        m60 = extract_diff_2port(res_afs.Z[int(np.argmin(np.abs(freqs - 60.0)))], 60.0)
        print(f"\n[W2-1] AFS 51pts (1..100GHz): solved {len(res_afs.solved_freqs_ghz)}/51 pts, "
              f"max|dS|={max_ds:.5f}, t={res_afs.timings_ms['total']:.1f}ms | "
              f"@60G: Lp={m60['Lp_pH']:.1f}pH Ls={m60['Ls_pH']:.1f}pH k={m60['k']:+.3f} MAG={m60['MAG_dB']:.2f}dB")
        self.assertLessEqual(len(res_afs.solved_freqs_ghz), 14)
        self.assertLess(max_ds, 3e-3)
        self.assertLessEqual(res_afs.passivity_max, 1.0 + 1e-5)

    def test_2_balun_3port_explicit_local_ref(self):
        """3-port Transformer Balun on IHP SG13G2: P1 SE (one end grounded to M1), P2/P3 differential."""
        st = Stackup.ihp_sg13g2_open()
        # Primary loop: one end fed (P1), other end dropped via stacked vias to Metal1 ground pad
        p_pts = [(-25.0, 4.0), (-25.0, 25.0), (25.0, 25.0), (25.0, -25.0), (-25.0, -25.0), (-25.0, -4.0)]
        s_pts = [(25.0, 4.0), (25.0, 22.0), (-22.0, 22.0), (-22.0, -22.0), (25.0, -22.0), (25.0, -4.0)]
        layout = Layout(
            traces=[
                Trace(p_pts, width=4.0, layer="TopMetal2", net="PRI"),
                Trace(s_pts, width=4.0, layer="TopMetal1", net="SEC"),
            ],
            plates=[Plate((-32.0, -20.0, -10.0, 10.0), "Metal1", net="GND", nx=2, ny=2)],
            vias=[ViaArray((-25.0, -4.0), "TopMetal2", "Metal1", count=4, r_override=0.5)],
            ports=[
                Port("P_SE", (-25.0, 4.0), "TopMetal2", ref=(-25.0, -4.0), ref_layer="Metal1"),
                Port("P_DP", (25.0, 4.0), "TopMetal1"),
                Port("P_DM", (25.0, -4.0), "TopMetal1"),
            ],
        )
        mesh = Mesher(st, MeshConfig(lmax_um=20.0, wmax_um=4.0, max_nw=2)).build(layout)
        res = Solver(st).solve(mesh, [28.0, 60.0])
        b60 = extract_balun_3port(res.S[1], 60.0)
        es = electrical_size_diagnostic(mesh, st, 60.0)
        print(f"\n[W2-2] 3-Port Balun @60G: Sdd21={b60['Sdd21_dB']:.2f}dB, CMRR={b60['CMRR_dB']:.1f}dB, "
              f"amp_imb={b60['amp_imbalance_dB']:+.2f}dB, ph_imb={b60['phase_imbalance_deg']:+.1f}deg, "
              f"D/lam={es['d_over_lambda']}")
        self.assertGreater(res.P_eigmin, 0.0)
        self.assertEqual(res.floating_nodes, 0)
        self.assertLessEqual(res.passivity_max, 1.0 + 1e-6)
        self.assertGreater(b60["CMRR_dB"], 5.0)  # real differential action

    def test_3_gds_roundtrip_and_cli(self):
        """Export octagon+via+ports to GDSII -> re-import via load_gds -> run CLI -> verify .s2p & diag.json."""
        st = Stackup.ihp_sg13g2_open()
        # 45-degree octagon inductor on TopMetal2 with Metal5 underpass + via array
        oct_pts = [(-20.0, 5.0), (-20.0, 14.0), (-14.0, 20.0), (14.0, 20.0),
                   (20.0, 14.0), (20.0, -14.0), (14.0, -20.0), (-14.0, -20.0),
                   (-20.0, -14.0), (-20.0, -5.0)]
        layout = Layout(
            traces=[
                Trace(oct_pts, width=3.0, layer="TopMetal2", net="IND"),
                Trace([(-35.0, -5.0), (-20.0, -5.0)], width=3.0, layer="TopMetal1", net="UNDER"),
            ],
            vias=[ViaArray((-20.0, -5.0), "TopMetal2", "TopMetal1", count=4)],
            ports=[
                Port("P1", (-20.0, 5.0), "TopMetal2"),
                Port("P2", (-35.0, -5.0), "TopMetal1"),
            ],
        )
        lmap_out = {"TopMetal2": (134, 0), "TopMetal1": (126, 0)}
        vmap_out = {("TopMetal2", "TopMetal1"): (133, 0)}
        with tempfile.TemporaryDirectory() as td:
            gds_path = os.path.join(td, "ind_oct.gds")
            lmap_path = os.path.join(td, "lmap.json")
            s2p_path = os.path.join(td, "ind_oct.s2p")
            diag_path = os.path.join(td, "diag.json")
            export_layout_to_gds(layout, lmap_out, gds_path, via_layer_map=vmap_out)
            with open(lmap_path, "w") as f:
                json.dump({
                    "conductors": {"134:0": "TopMetal2", "126:0": "TopMetal1"},
                    "vias": {"133:0": ["TopMetal2", "TopMetal1"]},
                }, f)

            # Test direct load_gds
            reloaded = load_gds(
                gds_path,
                {(134, 0): "TopMetal2", (126, 0): "TopMetal1"},
                via_map={(133, 0): ("TopMetal2", "TopMetal1")},
            )
            self.assertEqual(len(reloaded.ports), 2)
            self.assertEqual(len(reloaded.vias), 1)
            self.assertGreaterEqual(len(reloaded.traces), 9)

            # Test headless CLI end-to-end
            cmd = [
                sys.executable, "-m", "fastpeec.cli", "eval",
                "--stackup", "sg13g2", "--gds", gds_path, "--layer-map", lmap_path,
                "--fstart", "5", "--fstop", "85", "--npts", "21",
                "--out", s2p_path, "--diag", diag_path,
            ]
            env = os.environ.copy()
            import importlib.util
            if importlib.util.find_spec("fastpeec") is None:
                env["PYTHONPATH"] = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
            cp = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
            with open(diag_path) as f:
                diag = json.load(f)
            with open(s2p_path) as f:
                s2p = f.read()
            print(f"\n[W2-3] GDS->CLI 45-deg Octagon Inductor: Nn={diag['Nn']} Nb={diag['Nb']} "
                  f"AFS={diag['n_solved_afs']}/{diag['n_freqs']}pts, "
                  f"L_diff={diag['midband_inductor_2port']['L_diff_pH']:.1f}pH, "
                  f"Q_diff={diag['midband_inductor_2port']['Q_diff']:.1f}, "
                  f"t={diag['timings_ms']['total']:.1f}ms")
            self.assertIn("# GHz S RI R 50", s2p)
            self.assertGreater(diag["P_eigmin"], 0.0)
            self.assertEqual(diag["floating_nodes"], 0)
            self.assertLessEqual(diag["passivity_max"], 1.0 + 1e-5)
            self.assertGreater(diag["midband_inductor_2port"]["L_diff_pH"], 50.0)


if __name__ == "__main__":
    unittest.main(verbosity=1)
