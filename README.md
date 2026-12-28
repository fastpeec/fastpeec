# Fast-PEEC v0.1

> **Status**: Public Evaluation Release (GNU AGPLv3). Fast-PEEC is a **quasistatic pre-sign-off EM screening engine** for rapid layout iteration and AI-agent loops — **not** a foundry tape-out sign-off replacement for EMX, HFSS, RFPro, RaptorX, or OpenEMS.

Sub-second, caller-agnostic **3D surface-panel PEEC (Partial Element Equivalent Circuit)** EM verification engine for multi-port planar RF/mmWave passives (single-ended, differential, inductors, stacked transformers, baluns, transmission lines). Exposes a Python SDK, headless CLI (`fastpeec`), and a zero-dependency MCP JSON-RPC stdio server (`python -m fastpeec.mcp_server`).

---

## Key Capabilities & Verified Diagnostic Scope
- **General N-Port `(pos, ref)` Extraction**: Full $N \times N$ single-ended `.sNp` Touchstone export plus derived Differential, Common-Mode, Balun (CMRR, amplitude/phase imbalance), 2-Port Inductor, and Transmission-Line metrics.
- **3D Non-Overlapping Surface Panels + Layered Green's Function**: Horizontal top/bottom strips + vertical sidewalls with exact 3D analytical $1/R$ integrals, frequency-dependent spectral layered Green's function (`PEC` / `OPEN` backside), and Rust (`PyO3 + rayon`) parallel assembly with automatic pure-Python fallback.
- **Verified Numerical Diagnostics (Within Tested Suite)**: Every `solve()` computes and reports `P_eigmin`, `Lp_eigmin`, `floating_nodes`, `passivity_max` ($\max \sigma(S)$), `reciprocity_max` ($\|S - S^T\|_\infty$), and electrical-size `d_over_lambda`. Across our current 11-test regression/stress suite (`tests/test_stage0_analytical.py`, `tests/test_w2_features.py`, `tests/test_gds_stress.py`) and all SG13G2 benchmarks below, all runs pass `P_eigmin > 0`, `Lp_eigmin >= -1e-24` (numerical zero), `floating_nodes == 0`, `passivity_max <= 1.0`, and `reciprocity_max < 1e-13`. These are **runtime checks verified on our test suite**, not a universal mathematical guarantee for arbitrary malformed or extreme-aspect geometries.
- **Broadband Adaptive Frequency Sampling (AFS)**: AAA rational interpolation on bounded $S(f)$ matrices (`7–8` solves across 10–100 GHz).
- **GDSII & AI-Agent Interface**: `gdstk` Manhattan/45° GDSII importer with automatic via-array clustering, headless CLI, and stateless MCP stdio server.

---

## Reproducible Open-Source Benchmarks (IHP SG13G2 vs OpenEMS v0.37.0)

All plots and tables below are generated directly from [`benchmarks/w3_benchmark_reproducible_20261229.json`](benchmarks/w3_benchmark_reproducible_20261229.json) via [`benchmarks/run_reproducible_benchmarks.py`](benchmarks/run_reproducible_benchmarks.py) and [`benchmarks/plot_reproducible_v4.py`](benchmarks/plot_reproducible_v4.py).

- **Hardware & Threading**: `Intel(R) Core(TM) i7-14700` (14C / 28T), Python 3.12.16, Rust `PyO3 + rayon` core, `OPENBLAS_NUM_THREADS=1` (auto-guarded on import in `fastpeec/__init__.py` — see Note below).
- **Timing Definitions**:
  - **Cold (`N=5` median)**: Fresh `Solver(stackup)` + `Mesher.build()` + spectral Green's table build + matrix assembly + solve.
  - **Warm (`N=5` median)**: Reused `Solver(stackup)` (cached stackup Green's table, representative of an optimization/agent sweep on one PDK) + `Mesher.build()` + matrix assembly + solve.

![Fast-PEEC v0.1 vs OpenEMS v0.37.0 Reproducible Benchmarks](benchmarks/fig_sg13g2_benchmarks_v4_20261229.png)

### Accuracy & Speed Summary (Zero Fitted Parameters)

| Benchmark (IHP SG13G2) | Fast-PEEC Cold (med, N=5) | Fast-PEEC Warm (med, N=5) | OpenEMS v0.37.0 | Cold / Warm Speedup | Accuracy vs OpenEMS |
|---|---:|---:|---:|---:|---|
| 2-Port Inductor (`w=2/5/10 µm`, 4 freqs) | **53.7–80.7 ms** | **14.6–40.1 ms** | 5.15–7.07 s | **78–114× / 156–353×** | `L_diff@50G`: `-0.6%..+2.5%`; `L_se@50G`: `-1.1%..+2.0%` |
| 4-Port Stacked TF (`w=2/4/8 µm`, 4 freqs) | **189.6–285.9 ms** | **102.5–188.7 ms** | 8.20–12.06 s | **32–64× / 49–118×** | `Lp`: `-4.0%..+1.1%`; `Ls`: `+4.2%..+4.7%`; `|Δk|`: `0.008–0.026` |
| 3-Port Balun (`10–80 GHz`, 36-pt AFS, 7 solves) | **291.6 ms** | **219.7 ms** | 10.76 s | **37× / 49×** | `|Sdd21|` within `0.07–0.50 dB`; phase imb within `1.0°` |
| **Lossy Inductor (`TM1 w=10 µm`, 36-pt AFS)** | **94.3 ms** | **58.3 ms** | 9.51 s | **101× / 163×** | `L`: `-7%..-8%` (3D bar vs 2D sheet); **`Q` @10/30/50/80 GHz: `+10.3% / +16.2% / +35.7% / +50.0%`** *(see Limitations!)* |

> **Important Note on High-Frequency Lossy `Q` (+36% to +50% at 50–80 GHz)**: On the conductive 50 Ω·cm Si substrate (`TopMetal1 w=10 µm`), Fast-PEEC `Q` matches OpenEMS within `+10%..+16%` at 10–30 GHz (`10.9/25.2` vs `9.9/21.7`), but **overestimates `Q` by `+35.7%` at 50 GHz (`32.6` vs `24.0`) and `+50.0%` at 80 GHz (`39.0` vs `26.0`)**. This happens because `build_Lp` currently omits magnetic eddy-current loss in the conductive Si substrate (only electric substrate loss enters through `Im(ε)` in `P`), and OpenEMS models the conductor as a 2D `AddConductingSheet` (20 µm perimeter) while Fast-PEEC uses a 3D rectangular bar (24 µm perimeter). Do **not** rely on Fast-PEEC v0.1 for absolute `Q` above ~30–40 GHz on conductive silicon.

### OpenEMS Mesh & EndCriteria Convergence Audit (SG13G2 Inductor `w=5 µm`, N=3 medians)

To verify that OpenEMS was not configured artificially slow, we benchmarked three OpenEMS discretizations on the same `w=5 µm` inductor:

| OpenEMS Config | `base_step` | `EndCriteria` | FDTD Cells | Median Wall Time | `L_diff@50G` | `L_se@50G` | Note |
|---|---:|---:|---:|---:|---:|---:|---|
| `coarse_1e-3` | 5.0 µm | `1e-3` (-30 dB) | 31,775 | 4,212 ms | 108.40 pH | 111.15 pH | `-5.4%` under-converged vs fine |
| `baseline_1e-4` (used) | 3.0 µm | `1e-4` (-40 dB) | 51,700 | 6,759 ms | 114.09 pH | 117.05 pH | Converged (`-0.48%` vs fine) |
| `fine_1e-4` | 2.0 µm | `1e-4` (-40 dB) | 82,600 | 11,003 ms | 114.64 pH | 117.57 pH | Reference (Fast-PEEC = `114.26 pH` in `61.9 ms` cold) |

### OpenBLAS Threading Note (Why We Auto-Guard `OPENBLAS_NUM_THREADS=1`)
On high-core-count CPUs (e.g., 28 logical threads), leaving `OPENBLAS_NUM_THREADS` unset causes OpenBLAS to spawn 28 worker threads on tiny `100×100` to `400×400` dense PEEC solves, resulting in ~9.4× thread-thrashing slowdown (e.g., `tests/test_gds_stress.py` took `5.97 s` without the guard vs **`0.64 s`** with it). `fastpeec/__init__.py` automatically sets `OPENBLAS_NUM_THREADS=1` (and calls `openblas_set_num_threads(1)` via `ctypes`) when the environment variable is unset.

---

## Known Limitations (v0.1)
1. **Quasistatic PEEC (no full-wave retardation $e^{-jkR}$)**: Accuracy degrades once electrical size $D/\lambda_{\text{eff}} \gtrsim 0.12$. Every evaluation emits `electrical_size.quasistatic_warning`.
2. **Conductive-Si Magnetic Eddy Currents Not in `Lp`**: Causes `Q` overestimation of `+36%..+50%` at 50–80 GHz on conductive Si substrates (see benchmark table above).
3. **No Foundry Stackup Parsers Yet**: No `.proc`, `.itf`, or `.ltd` parser in v0.1. Stackups must be provided as JSON (`examples/example_stackup.json`) or via built-in presets (`sg13g2`, `microstrip`).
4. **GDSII Importer Constraints**: Supports **Manhattan and 45° polygons** (`gdstk`) with a **manual JSON layer map** (`examples/example_layer_map.json`) and explicit GDS text labels (`P1` / `P1:ref`) for ports. Arbitrary curved polygons, dummy metal fill, and automatic PDK tech-file mapping are not yet supported.
5. **Packaging / Platforms**: Prebuilt Rust wheel targets **Linux x86_64 (Python 3.12)**; installing from source requires a Rust toolchain (`cargo` + `maturin`). A `Dockerfile` is provided for zero-local-Rust execution on any OS. Pure-Python fallback works automatically if the compiled Rust extension is absent (~1.7–2.5× slower on `example_layout.json`: `218 ms` cold / `135 ms` warm vs `131 ms` / `53 ms` with Rust).

---

## Install

### Option A: Prebuilt Wheel (Linux x86_64, Python 3.12 — No Rust Needed)
```bash
pip install dist/fastpeec-0.1.0-cp312-cp312-manylinux_2_34_x86_64.whl
```
*(Installs `numpy`, `scipy`, and `gdstk` automatically.)*

### Option B: Docker (Any OS — Zero Local Rust/Python Setup)
```bash
docker build -t fastpeec:0.1.0 .
docker run --rm fastpeec:0.1.0 python tests/test_stage0_analytical.py
```

### Option C: Build From Source (Requires Rust `cargo` + `maturin`)
```bash
pip install "maturin>=1.7,<2.0"
maturin build --release
pip install target/wheels/fastpeec-*.whl
```

---

## Quick Start (Verified End-to-End Commands)

All example files referenced below are included in `examples/`:

```bash
# 1. Run regression & GDS stress test suites (11 tests total)
python tests/test_stage0_analytical.py
python tests/test_w2_features.py
python tests/test_gds_stress.py

# 2. Headless CLI: JSON stackup + 4-port transformer JSON -> Touchstone .s4p + diagnostics JSON
fastpeec eval \
  --stackup examples/example_stackup.json \
  --layout examples/example_layout.json \
  --fstart 10 --fstop 80 --npts 15 \
  --out /tmp/tf_sg13g2.s4p

# 3. Headless CLI: GDSII + manual layer map -> Touchstone .s2p + diagnostics JSON
fastpeec eval \
  --stackup sg13g2 \
  --gds examples/example_inductor_sg13g2.gds \
  --layer-map examples/example_layer_map.json \
  --fstart 10 --fstop 80 --npts 15 \
  --out /tmp/ind_sg13g2.s2p

# 4. AI-Agent MCP Demo (evaluates 27 4-port SG13G2 transformers over MCP JSON-RPC stdio)
python examples/demo_ai_agent_mcp.py

# 5. Start stateless MCP stdio server directly (for Claude / Cursor / custom agents)
python -m fastpeec.mcp_server
```

---

## License
Fast-PEEC v0.1 is released for free public evaluation under the **GNU Affero General Public License v3.0 (AGPL-3.0-only)** — see [`LICENSE`](LICENSE) for the full license text and [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md) for current evaluation status and disclaimers.
