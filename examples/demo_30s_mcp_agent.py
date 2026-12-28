"""30-Second Terminal Demo: Pre-EMX AI-Agent Screening Loop over MCP JSON-RPC.

Shows the intended Fast-PEEC workflow in one self-contained terminal run:
  1. Connect to stateless `fastpeec.mcp_server` over stdio (MCP JSON-RPC 2.0).
  2. Screen 27 candidate 4-port IHP SG13G2 stacked transformers (~0.12 s/candidate).
  3. Inspect built-in numerical trust flags (P_eigmin, passivity, reciprocity, D/lambda).
  4. Emit ONLY the Top-3 elite shortlist for final EMX / OpenEMS / full-wave arbitration
     (explicitly noting that high-frequency conductive-Si loss/Q must be arbitrated on full-wave).

Run:
    python examples/demo_30s_mcp_agent.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time


def make_candidate(r_um: float, wp_um: float, ws_um: float) -> dict:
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


def main() -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    src_dir = os.path.join(repo_root, "src")
    env = os.environ.copy()
    if importlib.util.find_spec("fastpeec") is None:
        env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    print("=== Fast-PEEC v0.1 | Pre-EMX AI-Agent Screening Demo (MCP JSON-RPC 2.0) ===", flush=True)
    proc = subprocess.Popen(
        [sys.executable, "-m", "fastpeec.mcp_server"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env,
    )

    def rpc(req_id: int, method: str, params: dict | None = None) -> dict:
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
                    "layout": make_candidate(r, wp, ws),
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
            # Screen on Lp target + |k| (do NOT rank purely on conductive-Si Q; send elite to EMX/full-wave!)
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
        print(f"{'Rank':>4s} {'R':>4s} {'Wp':>4s} {'Ws':>4s} | {'Lp(pH)':>7s} {'Ls(pH)':>7s} {'|k|':>6s} {'D/lam':>6s} {'Trust':>5s} {'ms':>6s}")
        for rank, (_, trust_ok, _, r, wp, ws, m, dlam, ms) in enumerate(rows[:3], 1):
            print(
                f"{rank:4d} {r:4.0f} {wp:4.1f} {ws:4.1f} | "
                f"{m['Lp_pH']:7.1f} {m['Ls_pH']:7.1f} {abs(m['k']):6.3f} "
                f"{dlam:6.3f} {'PASS' if trust_ok else 'WARN':>5s} {ms:6.1f}"
            )
        print("\nNote: Quasistatic PEEC matches 3D bar Q well up to ~50 GHz (+8..9% vs OpenEMS), but omits >60 GHz radiation")
        print("      and low-resistivity Si eddy currents. Always arbitrate final Q/loss and tape-out sign-off on EMX / full-wave EM.")
        return 0
    finally:
        proc.stdin.close()
        proc.wait(timeout=5)


if __name__ == "__main__":
    raise SystemExit(main())
