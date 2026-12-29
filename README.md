# Fast-PEEC v0.1

**Pre-EMX Rapid AI-Agent EM Screening Engine** — built so AI agents and optimization loops can screen **hundreds to thousands of multi-port RF/mmWave passive candidates** in seconds, then hand off only the **Top-K elite designs** to EMX, HFSS, RFPro, Palace, or OpenEMS for full-wave arbitration and sign-off.

> **Scope & Status**: Free public evaluation release under **GNU AGPLv3**. Fast-PEEC does **not** replace EMX or compete with full-wave FEM/FDTD/MoM solvers on physical depth. Its job is the fast inner loop before full-wave EM.

---

## Why Use Fast-PEEC in an Agent / Pre-EMX Loop?
- **`0.1–0.3 s/eval` Inner Loop**: Rust (`PyO3 + rayon`) 3D surface-panel PEEC assembly with frequency-dependent spectral layered Green's functions (`LayeredGE` electrostatic + `LayeredGA` Sommerfeld TE conductive-substrate eddy currents, `PEC`/`OPEN` backside), exact 2D volumetric rectangular-bar SIBC, port-aligned plate meshing, and AAA broadband AFS (`16–390 ms` warm/cold across SG13G2 inductors, 4-port transformers, and 3-port baluns).
- **General Multi-Port Single-Ended (`.sNp`)**: Explicit `(pos, ref)` $N \times N$ extraction — works on 1/2-port inductors, 3-port baluns, 4-port stacked transformers (SE + Diff + CM), and transmission lines, not differential-only templates.
- **Native MCP Server + Structured JSON Output**: Zero-dependency stateless MCP JSON-RPC 2.0 stdio server (`python -m fastpeec.mcp_server`), headless CLI (`fastpeec eval`), and Python SDK returning structured metrics + `.sNp` Touchstone files.
- **Built-In Numerical Diagnostics & Trust Flags**: Every evaluation reports `P_eigmin`, `Lp_eigmin`, `floating_nodes`, `passivity_max` ($\max \sigma(S)$), `reciprocity_max` ($\|S - S^T\|_\infty$), and `electrical_size.quasistatic_warning` ($D/\lambda_{\text{eff}} > 0.12$) so an agent can automatically reject suspect points or trigger full-wave verification. Across our 11-test suite and all SG13G2 benchmarks below, all runs pass `P_eigmin > 0`, `Lp_eigmin >= -1e-24`, `floating_nodes == 0`, `passivity_max <= 1.0`, and `reciprocity_max < 1e-13` (runtime diagnostics verified on our suite, not a universal proof for arbitrary malformed geometries).

> **Caveat on High-Frequency Loss / `Q` Ranking**: Fast-PEEC uses an exact cosine-graded 2D volumetric rectangular-bar SIBC (matching a 640-filament FastHenry 3D bar within `<0.5%`) plus an exact Sommerfeld TE conductive-substrate eddy-current kernel (`LayeredGA`), bringing SG13G2 lossy inductor `Q` to **`-1.4% / -8.7% / +7.3%` at 10/30/50 GHz** (`+8.2%` median across 9 inductors @ 50 GHz) and capturing bulk CMOS conductive-Si eddy loss (`1–10 Ω·cm`). However, at **70–80 GHz** (`+19.6%..+22.6%` vs OpenEMS 2D conducting sheet), quasistatic PEEC still omits full-wave radiation (`~0.17 Ω` on large `R=36 µm` coils near $D/\lambda \approx 0.11$), which can flip `#1` between close elites (`L09` vs `L06`). **High-frequency loss/`Q` ranking (>50–60 GHz) cannot be fully trusted alone — elite candidates must always be arbitrated by EMX or a full-wave solver.**

---

## Key Benchmark 1: Candidate Ranking Correlation (Spearman $\rho$)

For pre-EMX agent screening, **ranking fidelity** matters more than single-point error alone. We ran two reproducible SG13G2 sweeps against OpenEMS v0.37.0:
1. **N=12 4-Port Stacked Transformers @ 50 GHz (PEC metal)**: varying radius `R ∈ [20, 32] µm`, radial offset `dr ∈ [0, 6] µm`, and widths `wp, ws ∈ [2, 7] µm` so `Lp`, `|k|`, and `|Sdd21|` vary independently ([`bench_ranking_spearman.py`](benchmarks/bench_ranking_spearman.py), [`w3_ranking_spearman_20261229.json`](benchmarks/w3_ranking_spearman_20261229.json)).
2. **N=9 Lossy Conductive-Si Inductors (10/30/50/70 GHz)**: `TopMetal1` (`σ=2.78e7 S/m, t=2 µm`) over 50 Ω·cm conductive Si across `R ∈ {20, 28, 36} µm × w ∈ {3, 6, 10} µm` vs OpenEMS `AddConductingSheet` ([`bench_lossy_q_ranking.py`](benchmarks/bench_lossy_q_ranking.py), [`w3_lossy_q_ranking_20261229.json`](benchmarks/w3_lossy_q_ranking_20261229.json)).

![Fast-PEEC v0.1 vs OpenEMS Candidate Ranking Correlation](benchmarks/fig_sg13g2_ranking_spearman_v4_20261229.png)

### 1A. Reactive, Coupling & Transmission Screening (N=12 SG13G2 4-Port TFs @ 50 GHz, PEC)
| Metric | Spearman $\rho$ ($p$-value) | Kendall $\tau$ | Top-3 Overlap | OpenEMS #1 Inside PEEC Top-3? |
|---|---:|---:|---:|:---:|
| **Primary Inductance `Lp`** | **`+0.9650`** (`3.9e-7`) | `+0.8788` | `2 / 3` (median err `0.0%`, max `3.0%`) | **Yes (`C11`)** |
| **Secondary Inductance `Ls`** | **`+1.0000`** (`< 1e-15`) | `+1.0000` | `3 / 3` | **Yes (`C11`)** |
| **Coupling Factor `\|k\|`** | **`+0.9580`** (`9.5e-7`) | `+0.8485` | `3 / 3` (median `\|Δk\| = 0.008`) | **Yes (`C10`)** |
| **Diff. Transmission `\|Sdd21\|`** | **`+1.0000`** (`< 1e-15`) | `+1.0000` | `3 / 3` (median `\|ΔS21\| = 0.08 dB`) | **Yes (`C10`)** |

- **12-candidate sweep wall time**: Fast-PEEC **`1.38 s`** (`115 ms/eval` warm avg) vs OpenEMS **`201.8 s`** (**`147×` faster**).

### 1B. Lossy Conductive-Si `Q` & `L` Screening Audit (N=9 SG13G2 Inductors, `R×w`, 2D Bar SIBC + TE Eddy)
| Freq | `Q` Spearman $\rho$ ($p$) | `Q` Top-3 Overlap | OE #1 in PEEC Top-3? | Median `Q` Err [Min, Max] vs OE 2D Sheet | `L` Spearman $\rho$ |
|---|---:|---:|:---:|---:|---:|
| **10 GHz** | `+0.9833` (`1.9e-6`) | `3 / 3` | **Yes (`L09`)** | **`+2.4%`** `[-5.2%, +23.0%]` | `+0.9833` |
| **30 GHz** | `+0.9833` (`1.9e-6`) | `3 / 3` | **Yes (`L09`)** | **`-5.7%`** `[-10.8%, +1.7%]` | `+0.9833` |
| **50 GHz** | `+0.9833` (`1.9e-6`) | `3 / 3` | **Yes (`L09`)** | **`+8.2%`** `[+0.2%, +19.0%]` | `+1.0000` |
| **70 GHz** | `+0.9667` (`2.2e-5`) | **`2 / 3`** | **Yes (`L06`, but PEEC ranks `L09` #1)** | **`+19.6%`** `[+9.0%, +34.4%]` | `+1.0000` |

- **9-candidate sweep wall time**: Fast-PEEC **`0.29 s`** (`33 ms/eval`) vs OpenEMS **`101.7 s`** (**`346×` faster**).
- **What this proves about high-frequency loss (3D bar vs 2D sheet benchmark note)**: Replacing 1D planar SIBC with an exact 16×8 cosine-graded 2D volumetric rectangular-bar SIBC matches a converged 640-filament FastHenry 3D bar reference to **`<0.5%`** (`0.598 Ω` vs `0.597 Ω` on a `100×10×2 µm` bar @ 70 GHz) and slashes the 50 GHz median `Q` error down to **`+9.2%`** (`Top-3 3/3`, $\rho = 0.9833$). Note that on that same `100×10×2 µm` straight bar @ 70 GHz, OpenEMS's 2D zero-thickness `AddConductingSheet` gives `0.813 Ω` (`+36%` above the 3D 640-filament bar due to missing sidewalls and 2D edge singularity), which accounts for over half of the apparent `+21..25%` `Q` gap and `-7..10%` `L` offset on lossy cases. At **70 GHz**, however, quasistatic PEEC still omits full-wave radiation (`~0.17 Ω` on `R=36 µm` coil `L09` near $D/\lambda \approx 0.11$), which flips OpenEMS's `#1` from `L09` to `L06` (`L06` still lands inside Fast-PEEC's Top-3) — empirically confirming why high-frequency loss/`Q` elites must be arbitrated on EMX / full-wave EM.

---

## Key Benchmark 2: Single-Point Accuracy, Cold vs Warm Timing & Lossy `Q` Audit

All plots and tables below are generated directly from [`benchmarks/w3_benchmark_reproducible_20261229.json`](benchmarks/w3_benchmark_reproducible_20261229.json) via [`benchmarks/run_reproducible_benchmarks.py`](benchmarks/run_reproducible_benchmarks.py) and [`benchmarks/plot_reproducible_v6.py`](benchmarks/plot_reproducible_v6.py).

- **Hardware & Threading**: `Intel(R) Core(TM) i7-14700` (14C / 28T), Python 3.12.16, Rust `PyO3 + rayon` core, `OPENBLAS_NUM_THREADS=1` (auto-guarded on import in `src/fastpeec/__init__.py` across Conda and PyPI `libscipy_openblas*`).
- **Timing Definitions**: **Cold (`N=5` median)** = fresh `Solver(stackup)` + `Mesher.build()` + spectral Green's tables (`GE`/`GA`) + assembly + solve; **Warm (`N=5` median)** = reused `Solver(stackup)` (cached stackup Green's tables for an agent sweep) + `Mesher.build()` + assembly + solve.

![Fast-PEEC v0.1 vs OpenEMS v0.37.0 Reproducible Benchmarks](benchmarks/fig_sg13g2_benchmarks_v6_20261229.png)

| Benchmark (IHP SG13G2) | Fast-PEEC Cold (med, N=5) | Fast-PEEC Warm (med, N=5) | OpenEMS v0.37.0 | Cold / Warm Speedup | Accuracy vs OpenEMS |
|---|---:|---:|---:|---:|---|
| 2-Port Inductor (`w=2/5/10 µm`, 4 freqs) | **57.3–86.6 ms** | **15.5–44.9 ms** | 5.15–7.07 s | **72–104× / 140–332×** | `L_diff@50G`: **`-1.4%..+0.2%`**; `L_se@50G`: **`-2.0%..-0.4%`** |
| 4-Port Stacked TF (`w=2/4/8 µm`, 4 freqs) | **210.4–352.6 ms** | **125.0–275.4 ms** | 8.20–12.06 s | **26–57× / 34–97×** | `Lp`: **`-0.6%..+1.0%`**; `Ls`: **`+3.0%..+3.4%`**; `|Δk|`: **`0.0004–0.013`** |
| 3-Port Balun (`10–80 GHz`, 36-pt AFS, 7 solves) | **391.5 ms** | **308.6 ms** | 10.76 s | **28× / 35×** | `|Sdd21|` within **`0.00–0.36 dB`**; phase imb within `0.98°` |
| **Lossy Inductor (`TM1 w=10 µm`, 36-pt AFS)** | **111.1 ms** | **68.3 ms** | 9.51 s | **86× / 139×** | `L`: `-6%..-10%` (3D bar vs 2D sheet); **`Q` @10/30/50/80 GHz: `-1.4% / -8.7% / +7.3% / +22.6%`** *(arbitrate >50 GHz elites on full-wave!)* |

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
2. **High-Frequency Radiation (>60 GHz)**: While the exact 2D volumetric rectangular-bar SIBC and Sommerfeld TE `LayeredGA` kernel capture conductor corner crowding (`Q` median `+8.2%` @ 50 GHz vs OpenEMS) and conductive-Si eddy currents (`1–50 Ω·cm`), quasistatic PEEC still omits full-wave radiation (`~0.17 Ω` on `R=36 µm` coils @ 70 GHz). **Do not trust v0.1 alone for >60 GHz loss/`Q` ranking — arbitrate elite candidates on EMX / full-wave EM.**
3. **No Foundry Stackup Parsers Yet**: No `.proc`, `.itf`, or `.ltd` parser in v0.1; stackups use JSON (`examples/example_stackup.json`) or presets (`sg13g2`, `microstrip`).
4. **GDSII Importer Constraints**: Manhattan and 45° polygons (`gdstk`) with manual JSON layer map (`examples/example_layer_map.json`) and explicit GDS port text labels (`P1` / `P1:ref`). No curved polygons or dummy fill yet.
5. **Packaging & CI**: Prebuilt wheels are published on GitHub Releases via GitHub Actions ([`.github/workflows/ci_and_release.yml`](.github/workflows/ci_and_release.yml)) for **Linux x86_64 (Py3.10–3.13)** and **Windows x64 (Py3.11–3.12)**, plus source tarball (`sdist`) and CI-verified [`Dockerfile`](Dockerfile) (`docker build` + full tests/CLI/MCP smoke-test on `ubuntu-latest`). macOS users can run via Docker or build from source (`cargo` + `maturin`); pure-Python fallback works automatically if the Rust extension is absent (~1.7–2.5× slower).

---

## Install

### Option A: Prebuilt Wheel (No Rust Required)
Download the wheel matching your OS/Python version from [GitHub Releases](https://github.com/fastpeec/fastpeec/releases) (**Linux x86_64 Py3.10–3.13** and **Windows x64 Py3.11–3.12**):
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
