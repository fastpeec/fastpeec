"""GDSII Stress Test Suite: boolean-merged polygons, hollow ground rings, T-junctions, and 2-turn spirals."""
import math, os, sys, tempfile, unittest
import gdstk
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from fastpeec import (
    Layout, MeshConfig, Mesher, Port, Solver, Stackup, Trace,
    extract_inductor_2port, load_gds,
)


def _connected_components(mesh):
    adj = [[] for _ in range(mesh.Nn)]
    for f in mesh.filaments:
        adj[f.n1].append(f.n2)
        adj[f.n2].append(f.n1)
    vis = set()
    comps = []
    for i in range(mesh.Nn):
        if i not in vis:
            q = [i]; vis.add(i); comp = []
            while q:
                u = q.pop(); comp.append(u)
                for v in adj[u]:
                    if v not in vis:
                        vis.add(v); q.append(v)
            comps.append(comp)
    return comps


class TestGDSStress(unittest.TestCase):

    def test_1_boolean_merged_spiral_and_hollow_ground_ring(self):
        """Boolean-merged 1.5-turn spiral on TopMetal2 + hollow Metal1 ground ring (with hole!) + via array."""
        st = Stackup.ihp_sg13g2_open()
        lib = gdstk.Library(unit=1e-6, precision=1e-9)
        cell = lib.new_cell("SPIRAL_MERGED")

        # Build spiral segments as overlapping rectangles and BOOLEAN-MERGE into ONE complex polygon!
        w = 4.0
        segs = [
            ((-42, 8 - w/2), (-26 + w/2, 8 + w/2)),     # west feed
            ((-26 - w/2, 8 - w/2), (-26 + w/2, 28 + w/2)),
            ((-26 - w/2, 28 - w/2), (28 + w/2, 28 + w/2)),
            ((28 - w/2, -28 - w/2), (28 + w/2, 28 + w/2)),
            ((-28 - w/2, -28 - w/2), (28 + w/2, -28 + w/2)),
            ((-28 - w/2, -28 - w/2), (-28 + w/2, -8 + w/2)),
            ((-28 - w/2, -8 - w/2), (-16 + w/2, -8 + w/2)),  # inner stub to via
        ]
        rects = [gdstk.rectangle(a, b, layer=134, datatype=0) for a, b in segs]
        merged_spiral = gdstk.boolean(rects, [], "or", layer=134, datatype=0)
        for p in merged_spiral:
            cell.add(p)

        # Underpass on TopMetal1 from (-16, -8) to (-42, -8) + 2x2 via array at (-16, -8)
        cell.add(gdstk.rectangle((-42, -8 - w/2), (-14, -8 + w/2), layer=126, datatype=0))
        for vx in (-17.0, -15.0):
            for vy in (-9.0, -7.0):
                cell.add(gdstk.rectangle((vx - 0.4, vy - 0.4), (vx + 0.4, vy + 0.4), layer=133, datatype=0))

        # Hollow Metal1 ground ring (outer 100x100 minus inner 70x70 hole!)
        outer = gdstk.rectangle((-50, -50), (50, 50), layer=8, datatype=0)
        inner = gdstk.rectangle((-35, -35), (35, 35), layer=8, datatype=0)
        hollow_ring = gdstk.boolean(outer, inner, "not", layer=8, datatype=0)
        for p in hollow_ring:
            cell.add(p)

        # Port text labels (explicit local :ref to hollow Metal1 ring!)
        cell.add(gdstk.Label("P1", (-42.0, 8.0), layer=134, texttype=0))
        cell.add(gdstk.Label("P1:ref", (-42.0, 8.0), layer=8, texttype=0))
        cell.add(gdstk.Label("P2", (-42.0, -8.0), layer=126, texttype=0))
        cell.add(gdstk.Label("P2:ref", (-42.0, -8.0), layer=8, texttype=0))

        with tempfile.TemporaryDirectory() as td:
            gds_path = os.path.join(td, "spiral_merged.gds")
            lib.write_gds(gds_path)
            layout = load_gds(
                gds_path,
                layer_map={(134, 0): "TopMetal2", (126, 0): "TopMetal1", (8, 0): "Metal1"},
                via_map={(133, 0): ("TopMetal2", "TopMetal1")},
            )
        mesh = Mesher(st, MeshConfig(lmax_um=16.0, wmax_um=4.0, max_nw=3)).build(layout)
        comps = _connected_components(mesh)
        # Must have EXACTLY 2 electrical components: (1) Spiral+Via+Underpass, (2) Hollow Metal1 Ground Ring!
        res = Solver(st).solve(mesh, np.linspace(10.0, 70.0, 21), afs=True)
        m50 = extract_inductor_2port(res.Z[13], float(res.freqs_ghz[13]))
        print(f"\n[GDS-1] Merged Spiral + Hollow Ring: Nn={mesh.Nn} Nb={mesh.Nb} comps={len(comps)} "
              f"P_eigmin={res.P_eigmin:.2e} pass={res.passivity_max:.5f} t={res.timings_ms['total']:.1f}ms | "
              f"@50G L_diff={m50['L_diff_pH']:.1f}pH Q={m50['Q_diff']:.1f}")
        self.assertEqual(len(comps), 2)
        self.assertEqual(res.floating_nodes, 0)
        self.assertGreater(res.P_eigmin, 0.0)
        self.assertLessEqual(res.passivity_max, 1.0 + 1e-5)
        self.assertGreater(m50["L_diff_pH"], 80.0)
        self.assertGreater(m50["Q_diff"], 5.0)

    def test_2_mid_segment_t_junction_auto_stitch(self):
        """A center-tap stub landing mid-segment on a trace must auto-stitch without needing a manual vertex."""
        st = Stackup.ihp_sg13g2_open()
        # Main straight trace from (0, -30) to (0, +30) with NO vertex at (0, 0);
        # Center-tap stub from (0, 0) to (25, 0) lands right in the middle!
        layout = Layout(
            traces=[
                Trace([(0.0, -30.0), (0.0, 30.0)], width=4.0, layer="TopMetal2", net="MAIN"),
                Trace([(0.0, 0.0), (25.0, 0.0)], width=4.0, layer="TopMetal2", net="CT"),
            ],
            ports=[
                Port("P1", (0.0, -30.0), "TopMetal2"),
                Port("P2", (0.0, 30.0), "TopMetal2"),
                Port("PCT", (25.0, 0.0), "TopMetal2"),
            ],
        )
        mesh = Mesher(st, MeshConfig(lmax_um=12.0, wmax_um=4.0)).build(layout)
        comps = _connected_components(mesh)
        res = Solver(st).solve(mesh, [1.0, 50.0])
        # At 1 GHz, DC continuity from P1 to PCT must show low impedance (< 5 Ohm), NOT open circuit!
        z_p1_to_ct = abs(res.Z[0, 0, 0] + res.Z[0, 2, 2] - 2 * res.Z[0, 0, 2])
        print(f"\n[GDS-2] Mid-segment T-junction auto-stitch: comps={len(comps)}, "
              f"|Z_loop(P1-PCT)@1G|={z_p1_to_ct:.3f} Ohm, pass={res.passivity_max:.5f}")
        self.assertEqual(len(comps), 1)
        self.assertLess(z_p1_to_ct, 2.0)


if __name__ == "__main__":
    unittest.main(verbosity=1)
