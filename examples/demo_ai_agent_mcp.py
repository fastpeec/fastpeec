"""60-Second Reproducible AI-Agent MCP Demo: Autonomous mmWave Transformer Design Loop.

Demonstrates an AI Agent (or optimizer client) talking directly to `fastpeec.mcp_server`
over standard MCP JSON-RPC 2.0 stdio to explore 27 candidate 4-port IHP SG13G2 mmWave
transformer geometries (radius x primary_width x secondary_width) in seconds — finding
the optimal design targeting 60 GHz before handing off ONLY the Top-1 winner for sign-off EM.

Run:
    python examples/demo_ai_agent_mcp.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time


def make_tf_layout(r_um: float, w_pri: float, w_sec: float) -> dict:
    """Parametric 4-port stacked TopMetal2/TopMetal1 transformer on IHP SG13G2."""
    ro = r_um
    ri = r_um - 2.0
    xf = ro + 16.0
    yg = min(10.0, 0.4 * ro)
    p_pts = [[-xf, yg], [-ro, yg], [-ro, ro], [ro, ro], [ro, -ro], [-ro, -ro], [-ro, -yg], [-xf, -yg]]
    s_pts = [[xf, yg], [ri, yg], [ri, ri], [-ri, ri], [-ri, -ri], [ri, -ri], [ri, -yg], [xf, -yg]]
    return {
        "traces": [
            {"points": p_pts, "width": w_pri, "layer": "TopMetal2", "net": "PRI"},
            {"points": s_pts, "width": w_sec, "layer": "TopMetal1", "net": "SEC"},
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


def main():
    import importlib.util

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_dir = os.path.join(repo_root, "src")
    env = os.environ.copy()
    if importlib.util.find_spec("fastpeec") is None:
        env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    # Launch persistent stateless MCP server over stdio (just like Claude / Cursor / Antigravity)
    proc = subprocess.Popen(
        [sys.executable, "-m", "fastpeec.mcp_server"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env,
    )

    def rpc(req_id, method, params=None):
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        return json.loads(line)

    try:
        init = rpc(1, "initialize")
        tools = rpc(2, "tools/list")["result"]["tools"]
        print(f"Connected to MCP server: {init['result']['serverInfo']} | Tools: {[t['name'] for t in tools]}")

        # Agent design goal @ 60 GHz: Lp in [115, 160] pH, maximize MAG & |k|
        candidates = []
        rid = 10
        t0 = time.perf_counter()
        grid = [(r, wp, ws) for r in (24.0, 28.0, 32.0) for wp in (2.5, 4.5, 7.0) for ws in (3.0, 5.0, 7.0)]
        for r, wp, ws in grid:
            rid += 1
            resp = rpc(rid, "tools/call", {
                "name": "run_em_eval",
                "arguments": {
                    "stackup": "sg13g2",
                    "layout": make_tf_layout(r, wp, ws),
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
            feasible = 115.0 <= m["Lp_pH"] <= 165.0
            score = m["MAG_dB"] + (0.0 if feasible else -2.0 * abs(m["Lp_pH"] - 140.0) / 140.0)
            candidates.append((score, feasible, r, wp, ws, m, data["timings_ms"]["total"]))

        wall_s = time.perf_counter() - t0
        candidates.sort(key=lambda x: x[0], reverse=True)
        print(f"\nEvaluated {len(candidates)} full 4-port SE+Diff SG13G2 transformers over MCP in {wall_s:.2f}s "
              f"({wall_s/len(candidates)*1e3:.1f} ms/eval avg | est. OpenEMS time ~{len(candidates)*10:.0f}s)")
        print("\nTop-5 Designs @ 60 GHz (Target: Lp in [115, 165] pH, Max MAG):")
        print(f"{'Rank':>4s} {'R':>4s} {'Wp':>4s} {'Ws':>4s} | {'Lp(pH)':>7s} {'Ls(pH)':>7s} {'k':>7s} "
              f"{'Qp':>5s} {'Qs':>5s} {'MAG(dB)':>8s} {'ms':>6s}")
        for rank, (sc, feas, r, wp, ws, m, ms) in enumerate(candidates[:5], 1):
            print(f"{rank:4d} {r:4.0f} {wp:4.1f} {ws:4.1f} | {m['Lp_pH']:7.1f} {m['Ls_pH']:7.1f} "
                  f"{m['k']:+7.3f} {m['Qp']:5.1f} {m['Qs']:5.1f} {m['MAG_dB']:+8.3f} {ms:6.1f}")
    finally:
        proc.stdin.close()
        proc.wait(timeout=5)


if __name__ == "__main__":
    main()
