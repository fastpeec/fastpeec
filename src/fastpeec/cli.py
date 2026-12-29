"""Headless CLI for Fast-PEEC v0.1 (human- and AI-agent-friendly JSON/Touchstone interface)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import numpy as np

from . import __version__
from .gds_import import load_gds
from .geometry import Layout, Plate, Port, Trace, ViaArray
from .mesher import MeshConfig, Mesher
from .metrics import electrical_size_diagnostic, extract_balun_3port, extract_diff_2port, extract_inductor_2port
from .solver import Solver
from .stackup import Stackup


def _make_demo_tf(r_um: float, wp_um: float, ws_um: float) -> dict:
    ro = r_um
    ri = r_um - 2.0
    xf = ro + 16.0
    yg = min(10.0, 0.4 * ro)
    p_pts = [[-xf, yg], [-ro, yg], [-ro, ro], [ro, ro], [ro, -ro], [-ro, -ro], [-ro, -yg], [-xf, -yg]]
    s_pts = [[xf, yg], [ri, yg], [ri, ri], [-ri, ri], [-ri, -ri], [ri, -ri], [ri, -yg], [xf, -yg]]
    return {
        "traces": [
            {"points": p_pts, "width": wp_um, "layer": "TopMetal2", "net": "PRI"},
            {"points": s_pts, "width": ws_um, "layer": "TopMetal1", "net": "SEC"},
        ],
        "plates": [
            {"rect": [-xf - 8.0, -xf + 8.0, -yg - 8.0, yg + 8.0], "layer": "Metal1", "net": "GW", "nx": 2, "ny": 3},
            {"rect": [xf - 8.0, xf + 8.0, -yg - 8.0, yg + 8.0], "layer": "Metal1", "net": "GE", "nx": 2, "ny": 3},
        ],
        "ports": [
            {"name": "P1p", "pos": [-xf, yg], "layer": "TopMetal2", "ref": [-xf, yg], "ref_layer": "Metal1"},
            {"name": "P1m", "pos": [-xf, -yg], "layer": "TopMetal2", "ref": [-xf, -yg], "ref_layer": "Metal1"},
            {"name": "P2p", "pos": [xf, yg], "layer": "TopMetal1", "ref": [xf, yg], "ref_layer": "Metal1"},
            {"name": "P2m", "pos": [xf, -yg], "layer": "TopMetal1", "ref": [xf, -yg], "ref_layer": "Metal1"},
        ],
    }


def _run_demo() -> int:
    """Self-contained 27-candidate SG13G2 4-port transformer MCP screening demo (100% local)."""
    print(f"=== Fast-PEEC v{__version__} | Pre-EMX AI-Agent Screening Demo (MCP JSON-RPC 2.0) ===", flush=True)
    proc = subprocess.Popen(
        [sys.executable, "-m", "fastpeec.mcp_server"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True,
    )

    def rpc(req_id: int, method: str, params: dict | None = None) -> dict:
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}) + "\n")
        proc.stdin.flush()
        return json.loads(proc.stdout.readline())

    try:
        init = rpc(1, "initialize")
        tools = [t["name"] for t in rpc(2, "tools/list")["result"]["tools"]]
        print(f"[1/3] Connected: {init['result']['serverInfo']['name']} v{init['result']['serverInfo']['version']} | tools={tools}", flush=True)

        grid = [(r, wp, ws) for r in (24.0, 28.0, 32.0) for wp in (2.5, 4.5, 7.0) for ws in (3.0, 5.0, 7.0)]
        print(f"[2/3] Screening {len(grid)} 4-port IHP SG13G2 transformer candidates @ 60 GHz (target Lp in [115, 165] pH, maximize |k|)...", flush=True)

        rows = []
        n_trusted = 0
        t0 = time.perf_counter()
        for idx, (r, wp, ws) in enumerate(grid, 1):
            resp = rpc(100 + idx, "tools/call", {
                "name": "run_em_eval",
                "arguments": {
                    "stackup": "sg13g2",
                    "layout": _make_demo_tf(r, wp, ws),
                    "fstart_ghz": 50.0,
                    "fstop_ghz": 70.0,
                    "npts": 5,
                    "report_freq_ghz": 60.0,
                    "mode": "fast",
                    "afs": False,
                },
            })
            data = json.loads(resp["result"]["content"][0]["text"])
            m = data["metrics_diff_4port"]
            es = data["electrical_size"]
            trust_ok = (
                data["P_eigmin"] > 0.0
                and data["floating_nodes"] == 0
                and data["passivity_max"] <= 1.0001
                and data["reciprocity_max"] < 1e-10
                and not es["quasistatic_warning"]
            )
            if trust_ok:
                n_trusted += 1
            feasible = 115.0 <= m["Lp_pH"] <= 165.0
            score = abs(m["k"]) + (0.0 if feasible else -0.5 * abs(m["Lp_pH"] - 140.0) / 140.0)
            rows.append((score, trust_ok, feasible, r, wp, ws, m, es["d_over_lambda"], data["timings_ms"]["total"]))

        wall_s = time.perf_counter() - t0
        rows.sort(key=lambda x: x[0], reverse=True)
        print(
            f"      Done: {len(rows)} candidates in {wall_s:.2f}s ({wall_s/len(rows)*1e3:.1f} ms/eval avg) | "
            f"trust_flags_ok={n_trusted}/{len(rows)}",
            flush=True,
        )

        print("\n[3/3] Top-3 Elite Shortlist -> Hand off to EMX / OpenEMS / Palace for Final Arbitration:", flush=True)
        print(f"{'Rank':>4s} {'R':>4s} {'Wp':>4s} {'Ws':>4s} | {'Lp(pH)':>7s} {'Ls(pH)':>7s} {'|k|':>6s} {'MAG(dB)':>7s} {'D/lam':>6s} {'Trust':>5s} {'ms':>6s}")
        for rank, (_, trust_ok, _, r, wp, ws, m, dlam, ms) in enumerate(rows[:3], 1):
            print(
                f"{rank:4d} {r:4.0f} {wp:4.1f} {ws:4.1f} | "
                f"{m['Lp_pH']:7.1f} {m['Ls_pH']:7.1f} {abs(m['k']):6.3f} {m['MAG_dB']:7.2f} "
                f"{dlam:6.3f} {'PASS' if trust_ok else 'WARN':>5s} {ms:6.1f}"
            )
        print("\nNote: Quasistatic PEEC matches AWS Palace 3D FEM within ~5% median Q @ 50 GHz, but omits >60 GHz radiation.")
        print("      Always arbitrate final Q/loss and tape-out sign-off on EMX / full-wave EM.")
        return 0
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=5)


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
    ap = argparse.ArgumentParser(prog="fastpeec", description=f"Fast-PEEC v{__version__} N-port EM screener")
    ap.add_argument("--version", action="version", version=f"fastpeec {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("demo", help="Run self-contained 27-TF SG13G2 MCP screening demo (~4s, 100% local)")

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
    if args.cmd == "demo":
        return _run_demo()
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
