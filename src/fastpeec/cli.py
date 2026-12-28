"""Headless CLI for Fast-PEEC v0.1 (human- and AI-agent-friendly JSON/Touchstone interface)."""
from __future__ import annotations

import argparse
import json
import sys
import numpy as np

from .gds_import import load_gds
from .geometry import Layout, Plate, Port, Trace, ViaArray
from .mesher import MeshConfig, Mesher
from .metrics import electrical_size_diagnostic, extract_balun_3port, extract_diff_2port, extract_inductor_2port
from .solver import Solver
from .stackup import Stackup


def _load_stackup(spec: str) -> Stackup:
    if spec == "sg13g2":
        return Stackup.ihp_sg13g2_open()
    if spec.startswith("microstrip"):
        return Stackup.microstrip()
    return Stackup.from_json(spec)


def _load_layout_json(path: str) -> Layout:
    with open(path) as f:
        data = json.load(f)
    traces = [Trace(**t) for t in data.get("traces", [])]
    plates = [Plate(rect=tuple(p["rect"]), **{k: v for k, v in p.items() if k != "rect"})
              for p in data.get("plates", [])]
    vias = [ViaArray(xy=tuple(v["xy"]), **{k: val for k, val in v.items() if k != "xy"})
            for v in data.get("vias", [])]
    ports = [Port(pos=tuple(p["pos"]), ref=tuple(p["ref"]) if p.get("ref") else None,
                  **{k: v for k, v in p.items() if k not in ("pos", "ref")})
             for p in data.get("ports", [])]
    return Layout(traces=traces, plates=plates, vias=vias, ports=ports)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fastpeec", description="Fast-PEEC v0.1 N-port EM verifier")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ev = sub.add_parser("eval", help="Evaluate a layout and emit Touchstone .sNp + diagnostics JSON")
    ev.add_argument("--stackup", required=True, help="Path to stackup.json or preset ('sg13g2', 'microstrip')")
    ev.add_argument("--layout", help="Path to layout.json")
    ev.add_argument("--gds", help="Path to layout.gds")
    ev.add_argument("--layer-map", help="JSON mapping 'layer:datatype' -> stackup layer name (for --gds)")
    ev.add_argument("--fstart", type=float, default=1.0)
    ev.add_argument("--fstop", type=float, default=100.0)
    ev.add_argument("--npts", type=int, default=51)
    ev.add_argument("--mode", choices=("fast", "accurate"), default="fast")
    ev.add_argument("--no-afs", action="store_true", help="Disable adaptive frequency sampling")
    ev.add_argument("--out", required=True, help="Output Touchstone .sNp path")
    ev.add_argument("--diag", help="Optional output diagnostics JSON path")

    args = ap.parse_args(argv)
    st = _load_stackup(args.stackup)

    if args.layout:
        layout = _load_layout_json(args.layout)
    elif args.gds:
        if not args.layer_map:
            ap.error("--layer-map is required when using --gds")
        with open(args.layer_map) as f:
            raw_map = json.load(f)
        lmap = {tuple(int(x) for x in k.split(":")): v for k, v in raw_map.get("conductors", raw_map).items()}
        vmap = {tuple(int(x) for x in k.split(":")): tuple(v) for k, v in raw_map.get("vias", {}).items()}
        layout = load_gds(args.gds, lmap, via_map=vmap or None)
    else:
        ap.error("Provide either --layout or --gds")

    cfg = (MeshConfig(lmax_um=18.0, wmax_um=4.0, max_nw=3) if args.mode == "fast"
           else MeshConfig(lmax_um=10.0, wmax_um=2.5, max_nw=5))
    mesh = Mesher(st, cfg).build(layout)
    freqs = np.linspace(args.fstart, args.fstop, args.npts)
    res = Solver(st).solve(mesh, freqs, afs=not args.no_afs)
    res.write_touchstone(args.out)

    diag = {
        "Nn": mesh.Nn,
        "Nb": mesh.Nb,
        "n_ports": len(res.port_names),
        "port_names": res.port_names,
        "n_freqs": len(res.freqs_ghz),
        "n_solved_afs": len(res.solved_freqs_ghz),
        "P_eigmin": res.P_eigmin,
        "Lp_eigmin": res.Lp_eigmin,
        "floating_nodes": res.floating_nodes,
        "passivity_max": res.passivity_max,
        "reciprocity_max": res.reciprocity_max,
        "electrical_size": electrical_size_diagnostic(mesh, st, float(freqs[-1])),
        "timings_ms": res.timings_ms,
    }
    mid = len(freqs) // 2
    if len(res.port_names) == 4:
        diag["midband_diff_4port"] = extract_diff_2port(res.Z[mid], float(freqs[mid]))
    elif len(res.port_names) == 3:
        diag["midband_balun_3port"] = extract_balun_3port(res.S[mid], float(freqs[mid]))
    elif len(res.port_names) == 2:
        diag["midband_inductor_2port"] = extract_inductor_2port(res.Z[mid], float(freqs[mid]))

    if args.diag:
        with open(args.diag, "w") as f:
            json.dump(diag, f, indent=2)
    else:
        print(json.dumps(diag, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
