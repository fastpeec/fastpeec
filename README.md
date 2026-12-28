# Fast-PEEC v0.1

**Pre-EMX Rapid AI-Agent EM Screening Engine** — built so AI agents and optimization loops can screen **hundreds to thousands of multi-port RF/mmWave passive candidates** in seconds, then hand off only the **Top-K elite designs** to EMX, HFSS, RFPro, Palace, or OpenEMS for full-wave arbitration and sign-off.

> **Scope & Status**: Free public evaluation release under **GNU AGPLv3**. Fast-PEEC does **not** replace EMX or compete with full-wave FEM/FDTD/MoM solvers on physical depth. Its job is the fast inner loop before full-wave EM.

---

## Why Use Fast-PEEC in an Agent / Pre-EMX Loop?
- **`0.1–0.3 s/eval` Inner Loop**: Rust (`PyO3 + rayon`) 3D surface-panel PEEC assembly with frequency-dependent layered Green's function (`PEC`/`OPEN` backside) and AAA broadband AFS (`15–290 ms` warm/cold across SG13G2 inductors, 4-port transformers, and 3-port baluns).
- **General Multi-Port Single-Ended (`.sNp`)**: Explicit `(pos, ref)` $N \times N$ extraction — works on 1/2-port inductors, 3-port baluns, 4-port stacked transformers (SE + Diff + CM), and transmission lines, not differential-only templates.
- **Native MCP Server + Structured JSON Output**: Zero-dependency stateless MCP JSON-RPC 2.0 stdio server (`python -m fastpeec.mcp_server`), headless CLI (`fastpeec eval`), and Python SDK returning structured metrics + `.sNp` Touchstone files.
- **Built-In Numerical Diagnostics & Trust Flags**: Every evaluation reports `P_eigmin`, `Lp_eigmin`, `floating_nodes`, `passivity_max` ($\max \sigma(S)$), `reciprocity_max` ($\|S - S^T\|_\infty$), and `electrical_size.quasistatic_warning` ($D/\lambda_{\text{eff}} > 0.12$) so an agent can automatically reject suspect points or trigger full-wave verification. Across our 11-test suite and all SG13G2 benchmarks below, all runs pass `P_eigmin > 0`, `Lp_eigmin >= -1e-24`, `floating_nodes == 0`, `passivity_max <= 1.0`, and `reciprocity_max < 1e-13` (runtime diagnostics verified on our suite, not a universal proof for arbitrary malformed geometries).

> **Caveat on High-Frequency Loss / `Q` Ranking**: Fast-PEEC uses an exact cosine-graded 2D volumetric rectangular-bar SIBC (matching exact 320-filament FastHenry within `<1%` across DC–100 GHz), bringing SG13G2 lossy inductor `Q` to **`-3.5%..-8.9%` at 10–30 GHz and `+8.1%` at 50 GHz** vs OpenEMS (`+9.2%` median across 9 inductors @ 50 GHz). However, at **70–80 GHz** (`+21%..+25%` vs OpenEMS 2D conducting sheet), quasistatic PEEC still omits full-wave radiation (`~0.17 Ω` on large `R=36 µm` coils near $D/\lambda \approx 0.11$), which can flip `#1` between close elites (`L09` vs `L06`). **High-frequency loss/`Q` ranking (>50 GHz) cannot be fully trusted alone — elite candidates must always be arbitrated by EMX or a full-wave solver.**

---

## Positioning vs Open-Source EM Tools (Factual Comparison)

Fast-PEEC is designed to sit **upstream** of full-wave tools, not replace them:

| Tool | Formulation | Primary Strength | Trade-offs / Differences vs Fast-PEEC v0.1 | Best Role in Flow |
|---|---|---|---|---|
| **Fast-PEEC v0.1** | Quasistatic 3D surface-panel PEEC + exact 2D volumetric bar SIBC + spectral layered Green's function (Rust + Python) | `0.1–0.3 s` multi-port SE `.sNp`, native MCP + JSON diagnostics/trust flags, layered substrate capacitance | Quasistatic only ($D/\lambda \lesssim 0.12$; omits >60 GHz radiation & conductive-Si magnetic eddy in `Lp`); no `.proc`/`.itf` parser yet | **Fast pre-EMX inner loop & AI-agent candidate screening** |
| **RustEMS** | Full-wave 3D FDTD (pure Rust, openEMS/CSXCAD-compatible goal) | Deeper full-wave FDTD physics in pure Rust | CLI-oriented workflow, heavier FDTD setup/runtime, no MCP agent interface | Full-wave FDTD simulation / verification |
| **PyPEEC** | 3D voxelized FFT-accelerated quasi-magnetostatic PEEC (Python) | Mature, well-documented solver for inductive/resistive/magnetic 3D structures | Quasi-magnetostatic only — does not model capacitive effects or layered dielectric substrates | Magnetostatic / busbar / power-electronics & inductive PEEC |
| **gds2palace** (+ AWS Palace) | Full-wave 3D FEM (GDSII + stackup -> Palace FEM) | Full-wave 3D FEM accuracy directly from open-PDK GDSII (including IHP SG13G2) | Full-wave FEM meshing/solve cost makes it unsuitable as a ~100 ms inner loop | **Final open-source full-wave verification / elite arbitration** |
| **OpenEMS** | Full-wave 3D FDTD (C++ / Python CSXCAD) | General-purpose full-wave 3D FDTD reference | Seconds to tens of seconds per multi-port passive; manual mesh snapping | Full-wave reference / elite arbitration |

---

## Key Benchmark 1: Candidate Ranking Correlation (Spearman $\rho$)

For pre-EMX agent screening, **ranking fidelity** matters more than single-point error alone. We ran two reproducible SG13G2 sweeps against OpenEMS v0.37.0:
1. **N=12 4-Port Stacked Transformers @ 50 GHz (PEC metal)**: varying radius `R ∈ [20, 32] µm`, radial offset `dr ∈ [0, 6] µm`, and widths `wp, ws ∈ [2, 7] µm` so `Lp`, `|k|`, and `|Sdd21|` vary independently ([`bench_ranking_spearman.py`](benchmarks/bench_ranking_spearman.py), [`w3_ranking_spearman_20261229.json`](benchmarks/w3_ranking_spearman_20261229.json)).
2. **N=9 Lossy Conductive-Si Inductors (10/30/50/70 GHz)**: `TopMetal1` (`σ=2.78e7 S/m, t=2 µm`) over 50 Ω·cm conductive Si across `R ∈ {20, 28, 36} µm × w ∈ {3, 6, 10} µm` vs OpenEMS `AddConductingSheet` ([`bench_lossy_q_ranking.py`](benchmarks/bench_lossy_q_ranking.py), [`w3_lossy_q_ranking_20261229.json`](benchmarks/w3_lossy_q_ranking_20261229.json)).

![Fast-PEEC v0.1 vs OpenEMS Candidate Ranking Correlation](benchmarks/fig_sg13g2_ranking_spearman_v3_20261229.png)

### 1A. Reactive, Coupling & Transmission Screening (N=12 SG13G2 4-Port TFs @ 50 GHz, PEC)
| Metric | Spearman $\rho$ ($p$-value) | Kendall $\tau$ | Top-3 Overlap | OpenEMS #1 Inside PEEC Top-3? |
|---|---:|---:|---:|:---:|
| **Primary Inductance `Lp`** | **`+0.9650`** (`3.9e-7`) | `+0.8788` | `2 / 3` (`C08/C10` ~3 pH apart) | **Yes (`C11`)** |
| **Secondary Inductance `Ls`** | **`+0.9930`** (`1.3e-10`) | `+0.9697` | `3 / 3` | **Yes (`C11`)** |
| **Coupling Factor `\|k\|`** | **`+0.9580`** (`9.5e-7`) | `+0.8485` | `3 / 3` | **Yes (`C10`)** |
| **Diff. Transmission `\|Sdd21\|`** | **`+1.0000`** (`< 1e-15`) | `+1.0000` | `3 / 3` | **Yes (`C10`)** |

- **12-candidate sweep wall time**: Fast-PEEC **`1.11 s`** (`93 ms/eval` warm avg) vs OpenEMS **`201.8 s`** (**`181×` faster**).

### 1B. Lossy Conductive-Si `Q` & `L` Screening Audit (N=9 SG13G2 Inductors, `R×w`, Exact 2D Bar SIBC)
| Freq | `Q` Spearman $\rho$ ($p$) | `Q` Top-3 Overlap | OE #1 in PEEC Top-3? | Median `Q` Err [Min, Max] vs OE 2D Sheet | `L` Spearman $\rho$ |
|---|---:|---:|:---:|---:|---:|
| **10 GHz** | `+0.9833` (`1.9e-6`) | `3 / 3` | **Yes (`L09`)** | **`+3.2%`** `[-5.4%, +20.7%]` | `+0.9833` |
| **30 GHz** | `+0.9667` (`2.2e-5`) | `3 / 3` | **Yes (`L09`)** | **`-6.0%`** `[-11.8%, +3.1%]` | `+0.9833` |
| **50 GHz** | `+0.9833` (`1.9e-6`) | `3 / 3` | **Yes (`L09`)** | **`+9.2%`** `[-0.7%, +19.9%]` | `+1.0000` |
| **70 GHz** | `+0.9333` (`2.4e-4`) | **`2 / 3`** | **Yes (`L06`, but PEEC ranks `L09` #1)** | **`+21.3%`** `[+8.2%, +36.3%]` | `+1.0000` |

- **9-candidate sweep wall time**: Fast-PEEC **`0.24 s`** (`27 ms/eval`) vs OpenEMS **`101.7 s`** (**`420×` faster**).
- **What this proves about high-frequency loss (3D bar vs 2D sheet benchmark note)**: Replacing 1D planar SIBC with an exact 16×8 cosine-graded 2D volumetric rectangular-bar SIBC matches a converged 640-filament FastHenry 3D bar reference to **`<0.5%`** (`0.598 Ω` vs `0.597 Ω` on a `100×10×2 µm` bar @ 70 GHz) and slashes the 50 GHz median `Q` error down to **`+9.2%`** (`Top-3 3/3`, $\rho = 0.9833$). Note that on that same `100×10×2 µm` straight bar @ 70 GHz, OpenEMS's 2D zero-thickness `AddConductingSheet` gives `0.813 Ω` (`+36%` above the 3D 640-filament bar due to missing sidewalls and 2D edge singularity), which accounts for over half of the apparent `+21..25%` `Q` gap and `-7..10%` `L` offset on lossy cases. At **70 GHz**, however, quasistatic PEEC still omits full-wave radiation (`~0.17 Ω` on `R=36 µm` coil `L09` near $D/\lambda \approx 0.11$), which flips OpenEMS's `#1` from `L09` to `L06` (`L06` still lands inside Fast-PEEC's Top-3) — empirically confirming why high-frequency loss/`Q` elites must be arbitrated on EMX / full-wave EM.

---

## Key Benchmark 2: Single-Point Accuracy, Cold vs Warm Timing & Lossy `Q` Audit

All plots and tables below are generated directly from [`benchmarks/w3_benchmark_reproducible_20261229.json`](benchmarks/w3_benchmark_reproducible_20261229.json) via [`benchmarks/run_reproducible_benchmarks.py`](benchmarks/run_reproducible_benchmarks.py) and [`benchmarks/plot_reproducible_v5.py`](benchmarks/plot_reproducible_v5.py).

- **Hardware & Threading**: `Intel(R) Core(TM) i7-14700` (14C / 28T), Python 3.12.16, Rust `PyO3 + rayon` core, `OPENBLAS_NUM_THREADS=1` (auto-guarded on import in `src/fastpeec/__init__.py` across Conda and PyPI `libscipy_openblas*`).
- **Timing Definitions**: **Cold (`N=5` median)** = fresh `Solver(stackup)` + `Mesher.build()` + spectral Green's table + assembly + solve; **Warm (`N=5` median)** = reused `Solver(stackup)` (cached stackup Green's table for an agent sweep) + `Mesher.build()` + assembly + solve.

![Fast-PEEC v0.1 vs OpenEMS v0.37.0 Reproducible Benchmarks](benchmarks/fig_sg13g2_benchmarks_v5_20261229.png)

| Benchmark (IHP SG13G2) | Fast-PEEC Cold (med, N=5) | Fast-PEEC Warm (med, N=5) | OpenEMS v0.37.0 | Cold / Warm Speedup | Accuracy vs OpenEMS |
|---|---:|---:|---:|---:|---|
| 2-Port Inductor (`w=2/5/10 µm`, 4 freqs) | **53.7–80.7 ms** | **14.6–40.1 ms** | 5.15–7.07 s | **78–114× / 156–353×** | `L_diff@50G`: `-0.6%..+2.5%`; `L_se@50G`: `-1.1%..+2.0%` |
| 4-Port Stacked TF (`w=2/4/8 µm`, 4 freqs) | **189.6–285.9 ms** | **102.5–188.7 ms** | 8.20–12.06 s | **32–64× / 49–118×** | `Lp`: `-4.0%..+1.1%`; `Ls`: `+4.2%..+4.7%`; `|Δk|`: `0.008–0.026` |
| 3-Port Balun (`10–80 GHz`, 36-pt AFS, 7 solves) | **291.6 ms** | **219.7 ms** | 10.76 s | **37× / 49×** | `|Sdd21|` within `0.07–0.50 dB`; phase imb within `1.0°` |
| **Lossy Inductor (`TM1 w=10 µm`, 36-pt AFS)** | **97.4 ms** | **56.8 ms** | 9.51 s | **98× / 167×** | `L`: `-6%..-10%` (3D bar vs 2D sheet); **`Q` @10/30/50/80 GHz: `-3.5% / -8.9% / +8.1% / +24.7%`** *(arbitrate >50 GHz elites on full-wave!)* |

### OpenEMS Convergence Audit (SG13G2 Inductor `w=5 µm`, N=3 medians)

| OpenEMS Config | `base_step` | `EndCriteria` | FDTD Cells | Median Wall Time | `L_diff@50G` | `L_se@50G` | Note |
|---|---:|---:|---:|---:|---:|---:|---|
| `coarse_1e-3` | 5.0 µm | `1e-3` (-30 dB) | 31,775 | 4,212 ms | 108.40 pH | 111.15 pH | `-5.4%` under-converged vs fine |
| `baseline_1e-4` (used) | 3.0 µm | `1e-4` (-40 dB) | 51,700 | 6,759 ms | 114.09 pH | 117.05 pH | Converged (`-0.48%` vs fine) |
| `fine_1e-4` | 2.0 µm | `1e-4` (-40 dB) | 82,600 | 11,003 ms | 114.64 pH | 117.57 pH | Reference (Fast-PEEC = `114.26 pH` in `61.9 ms` cold) |

### OpenBLAS Auto-Guard Note
On high-core-count CPUs (28 logical threads), leaving `OPENBLAS_NUM_THREADS` unset causes OpenBLAS to thrash on tiny `100×100`–`400×400` dense PEEC solves (`~9.4×` slowdown: `5.97–7.40 s` vs `0.63–0.79 s` on `tests/test_gds_stress.py`). `src/fastpeec/__init__.py` automatically locks OpenBLAS to 1 thread when `OPENBLAS_NUM_THREADS` is unset (supporting both system/Conda `libopenblas` and PyPI `numpy.libs`/`scipy.libs` `libscipy_openblas*`).

---

## Known Limitations (v0.1)
1. **Quasistatic PEEC (no retardation $e^{-jkR}$)**: Degrades above $D/\lambda_{\text{eff}} \gtrsim 0.12$; every solve emits `electrical_size.quasistatic_warning`.
2. **High-Frequency Radiation & Substrate Magnetic Eddy Loss (>50–60 GHz)**: While the exact 2D volumetric rectangular-bar SIBC fixes conductor skin/corner crowding (`Q` median `+9.2%` @ 50 GHz vs OpenEMS), quasistatic `Lp` omits full-wave radiation (`~0.17 Ω` on `R=36 µm` coils @ 70 GHz) and magnetic eddy currents on low-resistivity Si (`< 10 Ω·cm`). **Do not trust v0.1 alone for >50 GHz loss/`Q` ranking — arbitrate elite candidates on EMX / full-wave EM.**
3. **No Foundry Stackup Parsers Yet**: No `.proc`, `.itf`, or `.ltd` parser in v0.1; stackups use JSON (`examples/example_stackup.json`) or presets (`sg13g2`, `microstrip`).
4. **GDSII Importer Constraints**: Manhattan and 45° polygons (`gdstk`) with manual JSON layer map (`examples/example_layer_map.json`) and explicit GDS port text labels (`P1` / `P1:ref`). No curved polygons or dummy fill yet.
5. **Packaging & CI**: Prebuilt wheels are automated via GitHub Actions ([`.github/workflows/ci_and_release.yml`](.github/workflows/ci_and_release.yml)) for **Linux x86_64 (Py3.10–3.13)**, **macOS arm64 (Py3.11–3.12)**, and **Windows x64 (Py3.11–3.12)** on `v*` release tags (locally verified on Linux x86_64 Py3.12; macOS/Windows wheels and [`Dockerfile`](Dockerfile) build/smoke-test are verified by CI on GitHub runners). Pure-Python fallback works automatically if the Rust extension is absent (~1.7–2.5× slower).

---

## Install

### Option A: Prebuilt Wheel (No Rust Required)
Download the wheel matching your OS/Python version from GitHub Releases (automated for Linux x86_64 Py3.10–3.13, macOS arm64 Py3.11–3.12, Windows x64 Py3.11–3.12):
```bash
pip install fastpeec-0.1.0-*.whl
```
*(Automatically installs `numpy`, `scipy`, and `gdstk`.)*

### Option B: Docker (Zero Local Rust/Python Setup — CI-Verified on `ubuntu-latest`)
```bash
docker build -t fastpeec:0.1.0 .
docker run --rm fastpeec:0.1.0 python examples/demo_30s_mcp_agent.py
```

### Option C: Build From Source (Requires Rust `cargo` + `maturin`)
```bash
pip install "maturin>=1.7,<2.0"
maturin build --release
pip install target/wheels/fastpeec-*.whl
```

---

## Quick Start (Verified End-to-End Commands)

```bash
# 1. 30-second Pre-EMX AI-Agent MCP screening demo (27 SG13G2 4-port TFs -> Top-3 elite shortlist)
python examples/demo_30s_mcp_agent.py

# 2. Run regression & GDS stress test suites (11 tests total)
python tests/test_stage0_analytical.py
python tests/test_w2_features.py
python tests/test_gds_stress.py

# 3. Headless CLI: JSON stackup + 4-port transformer JSON -> Touchstone .s4p + diagnostics JSON
fastpeec eval \
  --stackup examples/example_stackup.json \
  --layout examples/example_layout.json \
  --fstart 10 --fstop 80 --npts 15 \
  --out /tmp/tf_sg13g2.s4p

# 4. Headless CLI: GDSII + manual layer map -> Touchstone .s2p + diagnostics JSON
fastpeec eval \
  --stackup sg13g2 \
  --gds examples/example_inductor_sg13g2.gds \
  --layer-map examples/example_layer_map.json \
  --fstart 10 --fstop 80 --npts 15 \
  --out /tmp/ind_sg13g2.s2p

# 5. Start stateless MCP stdio server directly (for Claude / Cursor / custom agents)
python -m fastpeec.mcp_server
```

---

## License
Released for free public evaluation under **GNU Affero General Public License v3.0 (AGPL-3.0-only)** — see [`LICENSE`](LICENSE) and [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).
