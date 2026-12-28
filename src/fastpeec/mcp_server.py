"""Zero-dependency stateless MCP (Model Context Protocol) stdio JSON-RPC 2.0 server.

Exposes 3 atomic, caller-agnostic EM verification tools for any AI Agent:
  1. check_geometry : Validate layout (JSON or GDS) + stackup -> mesh size, floating nodes, D/lambda
  2. run_em_eval    : Solve N-port SE S/Y/Z with AFS -> write .sNp + return metrics & diagnostics
  3. extract_metrics: Extract Diff/CM/Balun/Inductor/T-line metrics from an existing Touchstone .sNp

Run as MCP server:
  python -m fastpeec.mcp_server
"""
from __future__ import annotations

import json
import sys
from typing import Any, Dict, List
import numpy as np

from .gds_import import load_gds
from .geometry import Layout, Plate, Port, Trace, ViaArray
from .mesher import MeshConfig, Mesher
from .metrics import (
    electrical_size_diagnostic, extract_balun_3port, extract_diff_2port,
    extract_inductor_2port, extract_tline_2port,
)
from .solver import Solver
from .stackup import Stackup

SERVER_INFO = {"name": "fastpeec-em-verifier", "version": "0.1.0"}

TOOLS = [
    {
        "name": "check_geometry",
        "description": "Validate a planar layout (inline JSON or GDSII path) against a stackup before EM simulation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "stackup": {"type": "string", "description": "'sg13g2', 'microstrip', or path to stackup.json"},
                "layout": {"type": "object", "description": "Inline layout dict {traces, plates, vias, ports}"},
                "gds_path": {"type": "string", "description": "Optional path to .gds file"},
                "layer_map": {"type": "object", "description": "GDS 'layer:datatype' -> conductor name mapping"},
                "max_freq_ghz": {"type": "number", "default": 80.0},
                "mode": {"type": "string", "enum": ["fast", "accurate"], "default": "fast"},
            },
            "required": ["stackup"],
        },
    },
    {
        "name": "run_em_eval",
        "description": "Run fast N-port 3D surface-panel PEEC verification (SE/Diff/Balun) and emit Touchstone .sNp + diagnostics.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "stackup": {"type": "string", "description": "'sg13g2', 'microstrip', or path to stackup.json"},
                "layout": {"type": "object", "description": "Inline layout dict {traces, plates, vias, ports}"},
                "gds_path": {"type": "string", "description": "Optional path to .gds file"},
                "layer_map": {"type": "object", "description": "GDS 'layer:datatype' -> conductor name mapping"},
                "fstart_ghz": {"type": "number", "default": 1.0},
                "fstop_ghz": {"type": "number", "default": 80.0},
                "npts": {"type": "integer", "default": 41},
                "mode": {"type": "string", "enum": ["fast", "accurate"], "default": "fast"},
                "afs": {"type": "boolean", "default": True},
                "out_snp": {"type": "string", "description": "Optional output Touchstone .sNp path"},
                "report_freq_ghz": {"type": "number", "description": "Frequency (GHz) for summary metrics (default midband)"},
            },
            "required": ["stackup"],
        },
    },
    {
        "name": "extract_metrics",
        "description": "Extract RF/mmWave metrics from a Touchstone .sNp file at a target frequency.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "snp_path": {"type": "string"},
                "freq_ghz": {"type": "number"},
                "kind": {"type": "string", "enum": ["diff_4port", "balun_3port", "inductor_2port", "tline_2port"]},
                "length_um": {"type": "number", "description": "Required when kind='tline_2port'"},
            },
            "required": ["snp_path", "freq_ghz", "kind"],
        },
    },
]


def _resolve_stackup(spec: str) -> Stackup:
    if spec == "sg13g2":
        return Stackup.ihp_sg13g2_open()
    if spec == "microstrip":
        return Stackup.microstrip()
    return Stackup.from_json(spec)


def _resolve_layout(args: Dict[str, Any]) -> Layout:
    if args.get("layout"):
        d = args["layout"]
        traces = [Trace(**t) for t in d.get("traces", [])]
        plates = [Plate(rect=tuple(p["rect"]), **{k: v for k, v in p.items() if k != "rect"})
                  for p in d.get("plates", [])]
        vias = [ViaArray(xy=tuple(v["xy"]), **{k: val for k, val in v.items() if k != "xy"})
                for v in d.get("vias", [])]
        ports = [Port(pos=tuple(p["pos"]), ref=tuple(p["ref"]) if p.get("ref") else None,
                      **{k: v for k, v in p.items() if k not in ("pos", "ref")})
                 for p in d.get("ports", [])]
        return Layout(traces=traces, plates=plates, vias=vias, ports=ports)
    if args.get("gds_path"):
        rmap = args.get("layer_map") or {}
        lmap = {tuple(int(x) for x in k.split(":")): v for k, v in rmap.get("conductors", rmap).items()}
        vmap = {tuple(int(x) for x in k.split(":")): tuple(v) for k, v in rmap.get("vias", {}).items()}
        return load_gds(args["gds_path"], lmap, via_map=vmap or None)
    raise ValueError("Provide either 'layout' or 'gds_path'")


def _mesh_cfg(mode: str) -> MeshConfig:
    if mode == "accurate":
        return MeshConfig(lmax_um=10.0, wmax_um=2.5, max_nw=5)
    return MeshConfig(lmax_um=16.0, wmax_um=3.5, max_nw=3)


def _parse_touchstone(path: str):
    raw = open(path).read().splitlines()
    hdr = next(l for l in raw if l.strip().startswith("#")).upper().split()
    f_scale = 1.0 if "GHZ" in hdr else (1e-3 if "MHZ" in hdr else 1e-9)
    fmt = "RI" if "RI" in hdr else ("MA" if "MA" in hdr else "DB")
    z0 = float(hdr[hdr.index("R") + 1]) if "R" in hdr else 50.0
    nums = []
    for l in raw:
        l = l.split("!")[0].strip()
        if not l or l.startswith("#"):
            continue
        nums.extend(float(x) for x in l.split())
    ext = path.lower().rsplit(".", 1)[-1]
    n_ports = int(ext[1:-1]) if (ext.startswith("s") and ext.endswith("p") and ext[1:-1].isdigit()) else 2
    stride = 1 + 2 * n_ports * n_ports
    arr = np.array(nums[: (len(nums) // stride) * stride]).reshape(-1, stride)
    freqs_ghz = arr[:, 0] * f_scale
    raw_s = arr[:, 1:].reshape(-1, n_ports, n_ports, 2)
    if fmt == "RI":
        S = raw_s[:, :, :, 0] + 1j * raw_s[:, :, :, 1]
    elif fmt == "MA":
        S = raw_s[:, :, :, 0] * np.exp(1j * np.deg2rad(raw_s[:, :, :, 1]))
    else:
        S = (10.0 ** (raw_s[:, :, :, 0] / 20.0)) * np.exp(1j * np.deg2rad(raw_s[:, :, :, 1]))
    if n_ports == 2:
        # Touchstone 2-port order is S11, S21, S12, S22
        S = np.stack([np.stack([S[:, 0, 0], S[:, 1, 0]], axis=-1),
                      np.stack([S[:, 0, 1], S[:, 1, 1]], axis=-1)], axis=-2)
    return freqs_ghz, S, z0


_SOLVER_CACHE: Dict[str, Solver] = {}


def _get_solver(spec: str) -> Solver:
    if spec not in _SOLVER_CACHE:
        _SOLVER_CACHE[spec] = Solver(_resolve_stackup(spec))
    return _SOLVER_CACHE[spec]


def handle_tool_call(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "check_geometry":
        st = _resolve_stackup(args["stackup"])
        layout = _resolve_layout(args)
        mesh = Mesher(st, _mesh_cfg(args.get("mode", "fast"))).build(layout)
        return {
            "ok": mesh.floating_node_count() == 0 and len(mesh.ports) > 0,
            "Nn": mesh.Nn,
            "Nb": mesh.Nb,
            "n_ports": len(mesh.ports),
            "floating_nodes": mesh.floating_node_count(),
            "electrical_size": electrical_size_diagnostic(mesh, st, float(args.get("max_freq_ghz", 80.0))),
        }

    if name == "run_em_eval":
        solver = _get_solver(args["stackup"])
        st = solver.stackup
        layout = _resolve_layout(args)
        mesh = Mesher(st, _mesh_cfg(args.get("mode", "fast"))).build(layout)
        freqs = np.linspace(float(args.get("fstart_ghz", 1.0)),
                            float(args.get("fstop_ghz", 80.0)),
                            int(args.get("npts", 41)))
        res = solver.solve(mesh, freqs, afs=bool(args.get("afs", True)))
        if args.get("out_snp"):
            res.write_touchstone(args["out_snp"])
        f_rep = float(args.get("report_freq_ghz", 0.5 * (freqs[0] + freqs[-1])))
        fi = int(np.argmin(np.abs(freqs - f_rep)))
        out = {
            "Nn": mesh.Nn,
            "Nb": mesh.Nb,
            "n_ports": len(res.port_names),
            "port_names": res.port_names,
            "n_freqs": len(freqs),
            "n_solved_afs": len(res.solved_freqs_ghz),
            "P_eigmin": res.P_eigmin,
            "Lp_eigmin": res.Lp_eigmin,
            "floating_nodes": res.floating_nodes,
            "passivity_max": res.passivity_max,
            "reciprocity_max": res.reciprocity_max,
            "electrical_size": electrical_size_diagnostic(mesh, st, float(freqs[-1])),
            "timings_ms": res.timings_ms,
            "report_freq_ghz": float(freqs[fi]),
            "out_snp": args.get("out_snp"),
        }
        if len(res.port_names) == 4:
            out["metrics_diff_4port"] = extract_diff_2port(res.Z[fi], float(freqs[fi]))
        elif len(res.port_names) == 3:
            out["metrics_balun_3port"] = extract_balun_3port(res.S[fi], float(freqs[fi]))
        elif len(res.port_names) == 2:
            out["metrics_inductor_2port"] = extract_inductor_2port(res.Z[fi], float(freqs[fi]))
        return out

    if name == "extract_metrics":
        freqs, S, z0 = _parse_touchstone(args["snp_path"])
        fi = int(np.argmin(np.abs(freqs - float(args["freq_ghz"]))))
        Sf = S[fi]; fg = float(freqs[fi])
        Ip = np.eye(Sf.shape[0], dtype=complex)
        Zf = z0 * (Ip + Sf) @ np.linalg.inv(Ip - Sf)
        kind = args["kind"]
        if kind == "diff_4port":
            return extract_diff_2port(Zf, fg)
        if kind == "balun_3port":
            return extract_balun_3port(Sf, fg)
        if kind == "inductor_2port":
            return extract_inductor_2port(Zf, fg)
        if kind == "tline_2port":
            return extract_tline_2port(Zf, fg, float(args["length_um"]))
        raise ValueError(f"Unknown kind: {kind}")

    raise ValueError(f"Unknown tool: {name}")


def serve_stdio() -> None:
    """Run newline-delimited JSON-RPC 2.0 MCP loop on stdin/stdout."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params") or {}
        try:
            if method == "initialize":
                result = {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": SERVER_INFO,
                    "capabilities": {"tools": {}},
                }
            elif method == "notifications/initialized":
                continue
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                payload = handle_tool_call(params["name"], params.get("arguments") or {})
                result = {"content": [{"type": "text", "text": json.dumps(payload, indent=2)}]}
            else:
                raise ValueError(f"Unsupported method: {method}")
            resp = {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}
        if req_id is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    serve_stdio()
