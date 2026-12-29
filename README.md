# Fast-PEEC v0.1

**Pre-EMX Rapid AI-Agent EM Screening Engine** — built so AI agents and optimization loops can screen **hundreds to thousands of multi-port RF/mmWave passive candidates** in seconds, then hand off only the **Top-K elite designs** to EMX, HFSS, RFPro, Palace, or OpenEMS for full-wave arbitration and sign-off.

> **Scope & Status**: Free public evaluation release under **GNU AGPLv3**. Fast-PEEC does **not** replace EMX or compete with full-wave FEM/FDTD/MoM solvers on physical depth. Its job is the fast inner loop before full-wave EM.

---

## Why Use Fast-PEEC in an Agent / Pre-EMX Loop?
- **`0.1–0.3 s/eval` Inner Loop**: Rust (`PyO3 + rayon`) 3D surface-panel PEEC assembly with frequency-dependent spectral layered Green's functions (`LayeredGE` electrostatic + `LayeredGA` Sommerfeld TE conductive-substrate eddy currents, `PEC`/`OPEN` backside), exact 2D volumetric rectangular-bar SIBC, port-aligned plate meshing, and AAA broadband AFS (`16–390 ms` warm/cold across SG13G2 inductors, 4-port transformers, and 3-port baluns).
- **General Multi-Port Single-Ended (`.sNp`)**: Explicit `(pos, ref)` $N \times N$ extraction — works on 1/2-port inductors, 3-port baluns, 4-port stacked transformers (SE + Diff + CM), and transmission lines, not differential-only templates.
- **Native MCP Server + Structured JSON Output**: Zero-dependency stateless MCP JSON-RPC 2.0 stdio server (`python -m fastpeec.mcp_server`), headless CLI (`fastpeec eval`), and Python SDK returning structured metrics + `.sNp` Touchstone files.
- **Built-In Numerical Diagnostics & Trust Flags**: Every evaluation reports `P_eigmin`, `Lp_eigmin`, `floating_nodes`, `passivity_max` ($\max \sigma(S)$), `reciprocity_max` ($\|S - S^T\|_\infty$), and `electrical_size.quasistatic_warning` ($D/\lambda_{\text{eff}} > 0.12$) so an agent can automatically reject suspect points or trigger full-wave verification. Across our 12-test suite and all SG13G2 benchmarks below, all runs pass `P_eigmin > 0`, `Lp_eigmin >= -1e-24`, `floating_nodes == 0`, `passivity_max <= 1.0`, and `reciprocity_max < 1e-13` (runtime diagnostics verified on our suite, not a universal proof for arbitrary malformed geometries).

> **Caveat on High-Frequency Loss / `Q` Ranking**: Fast-PEEC uses an exact cosine-graded 2D volumetric rectangular-bar SIBC (matching a 640-filament FastHenry 3D bar within `<0.5%`) plus an exact Sommerfeld TE conductive-substrate eddy-current kernel (`LayeredGA`). Against a **true 3D thick-metal full-wave FEM reference (AWS Palace v0.20.0)** on 9 lossy SG13G2 inductors, `Q` tracks within **`-5.0%` median @ 50 GHz** and **`+0.5%` median (`-9.6%..+10.4%`, Top-3 `3/3`, `#1` match) @ 70 GHz** (`L` within `-3.9%..+0.7%`, $\rho = 1.000$), while on wide broadband coils (`R=32, w=10 µm`) `Q` tracks **`+2.1% / +8.5% / +12.2%` at 50/70/80 GHz** (proving over half of the earlier `+19.6%` 70 GHz gap vs OpenEMS was OpenEMS's 2D zero-thickness conducting-sheet artifact). Above **60 GHz**, however, quasistatic PEEC still omits full-wave radiation / substrate surface-wave loss (`~8–12%` on large wide coils near $D/\lambda \approx 0.11$). **High-frequency loss/`Q` ranking (>60 GHz) cannot be fully trusted alone — elite candidates must always be arbitrated by EMX or a full-wave solver.**

---

## Key Benchmark 1: Candidate Ranking Correlation (Spearman $\rho$)

For pre-EMX agent screening, **ranking fidelity** matters more than single-point error alone. We ran two reproducible SG13G2 sweeps against OpenEMS v0.37.0:
1. **N=12 4-Port Stacked Transformers @ 50 GHz (PEC metal)**: varying radius `R ∈ [20, 32] µm`, radial offset `dr ∈ [0, 6] µm`, and widths `wp, ws ∈ [2, 7] µm` so `Lp`, `|k|`, and `|Sdd21|` vary independently ([`bench_ranking_spearman.py`](benchmarks/bench_ranking_spearman.py), [`w3_ranking_spearman_20261229.json`](benchmarks/w3_ranking_spearman_20261229.json)).
2. **N=9 Lossy Conductive-Si Inductors (10/30/50/70 GHz)**: `TopMetal1` (`σ=2.78e7 S/m, t=2 µm`) over 50 Ω·cm conductive Si across `R ∈ {20, 28, 36} µm × w ∈ {3, 6, 10} µm` vs OpenEMS `AddConductingSheet` ([`bench_lossy_q_ranking.py`](benchmarks/bench_lossy_q_ranking.py), [`w3_lossy_q_ranking_20261229.json`](benchmarks/w3_lossy_q_ranking_20261229.json)).

![Fast-PEEC v0.1 vs OpenEMS Candidate Ranking Correlation](https://raw.githubusercontent.com/fastpeec/fastpeec/main/benchmarks/fig_sg13g2_ranking_spearman_v4_20261229.png)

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
- **2D sheet artifact note**: OpenEMS models lossy thin metal via 2D zero-thickness `AddConductingSheet`, which omits the 3D `t=2 µm` sidewalls and inflates straight-bar `R_ac` by `+36%` (`0.813` vs `0.597 Ω` vs a 640-filament FastHenry 3D bar @ 70 GHz) and inflates `L` by `+8..15%`. To measure the **true 3D-vs-3D error**, we cross-validated the exact same N=9 lossy inductors + broadband `R=32, w=10 µm` coil against **AWS Palace v0.20.0 3D Driven FEM** below.

### 1C. True 3D-vs-3D Thick-Metal Validation vs AWS Palace v0.20.0 FEM (IHP SG13G2)

In AWS Palace v0.20.0 (`Order=1`, MUMPS, [`bench_palace_3d_sg13g2.py`](benchmarks/bench_palace_3d_sg13g2.py), [`w3_palace_3d_sg13g2_20261229.json`](benchmarks/w3_palace_3d_sg13g2_20261229.json)), the exact 3D `TopMetal1` (`t=2.0 µm`) and `Metal1` (`t=0.42 µm`) volumes are cut out of the dielectric stack with 1-sided SIBC on all 6 faces, conductive 50 Ω·cm Si (`σ=2.0 S/m`), oxide/passivation $\tan\delta$, and full-wave radiation.

![Fast-PEEC v0.1 vs AWS Palace v0.20.0 3D Thick-Metal FEM](https://raw.githubusercontent.com/fastpeec/fastpeec/main/benchmarks/fig_sg13g2_palace_3d_20261229.png)

| N=9 Lossy SG13G2 vs AWS Palace 3D FEM | `Q` Spearman $\rho$ | `Q` Top-3 Overlap | Palace #1 (`L09`) Match? | Median `Q` Err [Min, Max] | `L` Spearman $\rho$ | Median `L` Err [Min, Max] |
|---|---:|:---:|:---:|---:|---:|---:|
| **10 GHz** *(see SIBC note)* | `+0.8500` | `3 / 3` | **Yes (`#1`)** | `-12.8%` `[-27.2%, -1.0%]` | **`+1.0000`** | **`-0.7%`** `[-3.4%, +0.7%]` |
| **30 GHz** *(see SIBC note)* | `+0.9000` | `3 / 3` | **Yes (`#1`)** | `-10.9%` `[-21.2%, +1.2%]` | **`+1.0000`** | **`-1.3%`** `[-3.6%, +0.1%]` |
| **50 GHz** ($\delta = 0.43\,\mu\text{m} \ll t/2$) | `+0.9000` | **`3 / 3`** | **Yes (`#1`)** | **`-5.0%`** `[-14.2%, +6.8%]` | **`+1.0000`** | **`-1.7%`** `[-3.8%, -0.0%]` |
| **70 GHz** ($\delta = 0.36\,\mu\text{m} \ll t/2$) | **`+0.9667`** | **`3 / 3`** | **Yes (`#1`)** | **`+0.5%`** `[-9.6%, +10.4%]` | **`+1.0000`** | **`-2.4%`** `[-3.9%, -0.3%]` |

- **9-candidate sweep wall time**: Fast-PEEC **`0.37 s`** (`366 ms`) vs AWS Palace 3D FEM **`138.4 s`** (**`379×` faster**).
- **Broadband `R=32, w=10 µm` vs AWS Palace 3D FEM**: `L` tracks within **`+0.5% / -0.4% / -0.9% / -1.8% / -2.3%`** at `10/30/50/70/80 GHz`; `Q` tracks within **`-7.6% / -5.0% / +2.1% / +8.5% / +12.2%`** (`25.8 vs 25.2` @ 50G, `30.1 vs 27.7` @ 70G, `31.9 vs 28.4` @ 80G).
- **Honest physics notes on both ends**:
  - **At 50–70 GHz** ($\delta \le 0.43\,\mu\text{m} \ll t/2 = 1\,\mu\text{m}$), 3D cavity SIBC is physically valid: Fast-PEEC's 2D bar SIBC + TE eddy kernel eliminates the `L` offset (`-1.7%..-2.4%` vs `-9.2%..-9.5%` on OpenEMS 2D sheet) and brings `Q` to **`+0.5%` median (`±10%`) @ 70 GHz** with **`3/3` Top-3 overlap** and exact `#1` match (`L09`). The remaining `+8.5% @ 70 GHz` / `+12.2% @ 80 GHz` on wide `w=10 µm` loops is real unmodeled radiation / substrate surface-wave loss (`~0.17–0.27 Ω`).
  - **At 10–30 GHz on narrow `w=3 µm` traces** ($\delta = 0.95\,\mu\text{m} \approx t/2$), Palace's 4-wall hollow-cavity 1D SIBC (`Thickness=2.0 µm` on all 4 faces) under-estimates `R` below true `R_dc` (`0.36` vs `0.60 Ω/100µm` because 4 independent slabs double-count interior metal volume), whereas Fast-PEEC solves the exact 2D volumetric bar cross-section (agreeing with OpenEMS within `+2.4%` median at 10 GHz).

---

## Key Benchmark 2: Single-Point Accuracy, Cold vs Warm Timing & Lossy `Q` Audit

All plots and tables below are generated directly from [`benchmarks/w3_benchmark_reproducible_20261229.json`](benchmarks/w3_benchmark_reproducible_20261229.json) via [`benchmarks/run_reproducible_benchmarks.py`](benchmarks/run_reproducible_benchmarks.py) and [`benchmarks/plot_reproducible_v6.py`](benchmarks/plot_reproducible_v6.py).

- **Hardware & Threading**: `Intel(R) Core(TM) i7-14700` (14C / 28T), Python 3.12.16, Rust `PyO3 + rayon` core, `OPENBLAS_NUM_THREADS=1` (auto-guarded on import in `src/fastpeec/__init__.py` across Conda and PyPI `libscipy_openblas*`).
- **Timing Definitions**: **Cold (`N=5` median)** = fresh `Solver(stackup)` + `Mesher.build()` + spectral Green's tables (`GE`/`GA`) + assembly + solve; **Warm (`N=5` median)** = reused `Solver(stackup)` (cached stackup Green's tables for an agent sweep) + `Mesher.build()` + assembly + solve.

![Fast-PEEC v0.1 vs OpenEMS v0.37.0 Reproducible Benchmarks](https://raw.githubusercontent.com/fastpeec/fastpeec/main/benchmarks/fig_sg13g2_benchmarks_v6_20261229.png)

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
2. **High-Frequency Radiation (>60 GHz)**: Against 3D thick-metal FEM (AWS Palace v0.20.0), Fast-PEEC's 2D volumetric bar SIBC + Sommerfeld TE `LayeredGA` kernel holds `Q` to **`-5.0%` median @ 50 GHz** and **`+0.5%` median (`-9.6%..+10.4%`, Top-3 `3/3`) @ 70 GHz**, with `L` within `-3.9%..+0.7%`. However, quasistatic PEEC still omits full-wave radiation / surface-wave loss (`+8.5% @ 70 GHz`, `+12.2% @ 80 GHz` on wide `R=32, w=10 µm` coils). **Do not trust v0.1 alone for >60 GHz loss/`Q` sign-off — arbitrate elite candidates on EMX / full-wave EM.**
3. **No Foundry Stackup Parsers Yet**: No `.proc`, `.itf`, or `.ltd` parser in v0.1; stackups use JSON (`examples/example_stackup.json`) or presets (`sg13g2`, `microstrip`).
4. **GDSII Importer Constraints**: Manhattan and 45° polygons (`gdstk`) with manual JSON layer map (`examples/example_layer_map.json`) and explicit GDS port text labels (`P1` / `P1:ref`). No curved polygons or dummy fill yet.
5. **Packaging & CI**: Prebuilt wheels are published on GitHub Releases via GitHub Actions ([`.github/workflows/ci_and_release.yml`](.github/workflows/ci_and_release.yml)) for **Linux x86_64 (Py3.10–3.13)** and **Windows x64 (Py3.11–3.12)**, plus source tarball (`sdist`) and CI-verified [`Dockerfile`](Dockerfile) (`docker build` + full tests/CLI/MCP smoke-test on `ubuntu-latest`). macOS users can run via Docker or build from source (`cargo` + `maturin`); pure-Python fallback works automatically if the Rust extension is absent (~1.7–2.5× slower).

---

## Install

### Option A: PyPI (Recommended — No Rust Required)
Prebuilt wheels are published on PyPI for **Linux x86_64 (Py3.10–3.13)** and **Windows x64 (Py3.11–3.12)**, plus source tarball (`sdist`):
```bash
pip install fastpeec
```
*(Automatically installs `numpy`, `scipy`, and `gdstk`.)*

### Option B: Prebuilt Wheel from GitHub Releases
Download the `.whl` matching your OS/Python version from [GitHub Releases](https://github.com/fastpeec/fastpeec/releases):
```bash
pip install fastpeec-0.1.4-*.whl
```

### Option C: Docker (Zero Local Rust/Python Setup — CI-Verified on `ubuntu-latest`)
```bash
docker build -t fastpeec:0.1.4 .
docker run --rm fastpeec:0.1.4 fastpeec demo
```

### Option D: Build From Source (Requires Rust `cargo` + `maturin`)
```bash
pip install "maturin>=1.7,<2.0"
maturin build --release
pip install target/wheels/fastpeec-*.whl
```

---

## Quick Start (Verified End-to-End Commands)

```bash
# 1. Instant 27-TF SG13G2 MCP screening demo (works right after `pip install fastpeec`, no repo clone needed!)
fastpeec demo

# 2. Start stateless MCP stdio server directly (for Claude / Cursor / custom agents)
python -m fastpeec.mcp_server

# 3. Headless CLI (from repo clone): JSON stackup + 4-port transformer JSON -> Touchstone .s4p + diagnostics JSON
fastpeec eval \
  --stackup examples/example_stackup.json \
  --layout examples/example_layout.json \
  --fstart 10 --fstop 80 --npts 15 \
  --out /tmp/tf_sg13g2.s4p

# 4. Headless CLI (from repo clone): GDSII + manual layer map -> Touchstone .s2p + diagnostics JSON
fastpeec eval \
  --stackup sg13g2 \
  --gds examples/example_inductor_sg13g2.gds \
  --layer-map examples/example_layer_map.json \
  --fstart 10 --fstop 80 --npts 15 \
  --out /tmp/ind_sg13g2.s2p

# 5. Run regression & GDS stress test suites (from repo clone, 12 tests total)
python tests/test_stage0_analytical.py
python tests/test_w2_features.py
python tests/test_gds_stress.py
```

---

## Privacy & Local-Only Execution
Fast-PEEC runs **100% locally** on your machine (CLI, Python SDK, or local stdio MCP server). It makes **zero network calls**, sends **zero telemetry**, and never uploads layouts, GDSII files, or foundry stackup data.

---

## Citation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25764535.svg)](https://doi.org/10.5281/zenodo.25764535)
If Fast-PEEC helps pre-screen passive candidates in your research, you can cite it via GitHub's **"Cite this repository"** button ([`CITATION.cff`](CITATION.cff)), Zenodo (all versions: [`10.5281/zenodo.25764535`](https://doi.org/10.5281/zenodo.25764535), v0.1.4: [`10.5281/zenodo.25764670`](https://doi.org/10.5281/zenodo.25764670)), or the BibTeX entry below:

```bibtex
@software{fastpeec2026,
  author       = {{Fast-PEEC Authors}},
  title        = {{Fast-PEEC}: Sub-Second Quasistatic 3D PEEC Screener for Pre-EMX RF/mmWave Passive Optimization},
  version      = {0.1.4},
  year         = {2026},
  publisher    = {Zenodo},
  url          = {https://github.com/fastpeec/fastpeec},
  doi          = {10.5281/zenodo.25764535},
  note         = {Open-source pre-EMX screening tool (AGPL-3.0-only)}
}
```

**Suggested drop-in Methods sentence (pre-screening + full-wave sign-off):**
> *Initial passive candidate geometries were pre-screened using Fast-PEEC v0.1.4 [X] (a quasistatic 3D PEEC solver with layered Green's functions), and top-ranked candidates were subsequently verified and signed off using full-wave electromagnetic simulation (EMX / HFSS / Palace).*

---

## License
Released for free public evaluation under **GNU Affero General Public License v3.0 (AGPL-3.0-only)** — see [`LICENSE`](LICENSE) and [`COMMERCIAL_LICENSE.md`](COMMERCIAL_LICENSE.md).
