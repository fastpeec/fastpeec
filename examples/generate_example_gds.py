"""Generate examples/example_inductor_sg13g2.gds for the README CLI Quick Start."""
from __future__ import annotations

import os
from fastpeec.gds_import import export_layout_to_gds
from fastpeec.geometry import Layout, Plate, Port, Trace


def main() -> None:
    ro = 28.0
    xf = 44.0
    yg = 10.0
    pts = [[-xf, yg], [-ro, yg], [-ro, ro], [ro, ro], [ro, -ro], [-ro, -ro], [-ro, -yg], [-xf, -yg]]
    layout = Layout(
        traces=[Trace(points=pts, width=5.0, layer="TopMetal2", net="IND")],
        plates=[Plate(rect=(-xf - 8.0, -xf + 8.0, -yg - 8.0, yg + 8.0), layer="Metal1", net="GND", nx=2, ny=3)],
        ports=[
            Port(name="P1", pos=(-xf, yg), layer="TopMetal2", ref=(-xf, yg), ref_layer="Metal1"),
            Port(name="P2", pos=(-xf, -yg), layer="TopMetal2", ref=(-xf, -yg), ref_layer="Metal1"),
        ],
    )
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "example_inductor_sg13g2.gds")
    lmap = {"Metal1": (8, 0), "TopMetal1": (126, 0), "TopMetal2": (134, 0)}
    export_layout_to_gds(layout, lmap, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
