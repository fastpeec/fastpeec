"""Frequency-dependent spectral layered electrostatic Green's function.

Supports exact PEC or OPEN bottom boundary, embedded z planes (including
interior quadrature z planes of vertical panels), and complex eps(omega).
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy.special import j0

from .stackup import EPS0, Stackup


class LayeredGE:
    """Tabulated layered electrostatic Green's function G_E(rho; z_i, z_j) at freq_hz.

    Decomposes G_E into an analytical singular asymptote:
        G_asym(rho; z_i, z_j) = c_asym / (2*pi * sqrt(rho^2 + dz^2))
    plus a smooth tabulated remainder G_smooth(rho; z_i, z_j) for accurate
    near-field 3D panel integration.
    """

    def __init__(
        self,
        stackup: Stackup,
        z_planes_um: Sequence[float],
        freq_hz: float = 1e9,
        rho_min_um: float = 0.02,
        rho_max_um: float = 1000.0,
        n_rho: int = 300,
    ):
        self.stackup = stackup
        self.freq_hz = float(freq_hz)
        self.z_planes = np.array(sorted(set(round(float(z), 5) for z in z_planes_um)))
        self.rhos = np.geomspace(rho_min_um * 1e-6, rho_max_um * 1e-6, n_rho)
        self.log_rhos = np.log(self.rhos)
        self.tables: Dict[Tuple[int, int], np.ndarray] = {}
        self.smooth_tables: Dict[Tuple[int, int], np.ndarray] = {}
        self.c_asym: Dict[Tuple[int, int], complex] = {}
        self.dz_map: Dict[Tuple[int, int], float] = {}
        self._build()

    @staticmethod
    def _lam_quad() -> Tuple[np.ndarray, np.ndarray]:
        edges = np.concatenate([
            np.array([0.0]),
            np.geomspace(1.0, 2.0e4, 14),
            np.linspace(2.0e4, 1.5e6, 100)[1:],
            np.geomspace(1.5e6, 5.0e7, 28)[1:],
        ])
        gx, gw = np.polynomial.legendre.leggauss(10)
        lams = [0.5 * (a + b) + 0.5 * (b - a) * gx for a, b in zip(edges[:-1], edges[1:])]
        ws = [0.5 * (b - a) * gw for a, b in zip(edges[:-1], edges[1:])]
        return np.concatenate(lams), np.concatenate(ws)

    def _spectral(self, lam: np.ndarray, z_src_um: float, z_obs_um: float) -> Tuple[np.ndarray, complex, float]:
        z_lo, z_hi = min(z_src_um, z_obs_um), max(z_src_um, z_obs_um)
        # Build piecewise-constant dielectric intervals, adding air above z_max if needed
        diels = [(d.z_bot, d.z_top, d.eps_complex(self.freq_hz)) for d in self.stackup.dielectrics]
        if not diels:
            diels = [(0.0, max(z_hi + 10.0, 10.0), EPS0 + 0j)]
        if z_hi > diels[-1][1] - 1e-9:
            diels.append((diels[-1][1], z_hi + 1.0, EPS0 + 0j))
        if z_lo < diels[0][0] + 1e-9 and self.stackup.bottom_bc == "OPEN":
            diels.insert(0, (z_lo - 1.0, diels[0][0], EPS0 + 0j))

        layers = []
        for zb, zt, eps_c in diels:
            cuts = sorted(set([zb, zt] + [z for z in (z_lo, z_hi) if zb + 1e-9 < z < zt - 1e-9]))
            for a, b in zip(cuts[:-1], cuts[1:]):
                layers.append((a * 1e-6, b * 1e-6, eps_c))

        bounds = np.array([layers[0][0]] + [x[1] for x in layers])
        idx_lo = int(np.argmin(np.abs(bounds - z_lo * 1e-6)))
        idx_hi = int(np.argmin(np.abs(bounds - z_hi * 1e-6)))
        M = len(layers)

        # Downward admittance Yd[m] looking down from boundary m (exact PEC or OPEN at m=0)
        Yd = [None] * (M + 1)
        if self.stackup.bottom_bc == "PEC":
            Yd[0] = None  # infinite admittance (phi = 0 at z = bounds[0])
            for m in range(M):
                d = layers[m][1] - layers[m][0]
                eps_m = layers[m][2]
                x = lam * d
                if m == 0:
                    # Yd[1] = lam * eps_m * coth(lam * d) -> eps_m / d as lam -> 0 (exact!)
                    small = x < 1e-4
                    coth_over_x = np.empty_like(x)
                    xs = x[small]
                    coth_over_x[small] = (1.0 / np.maximum(xs, 1e-30) + xs / 3.0) / np.maximum(xs, 1e-30)
                    # Better: compute lam * coth(lam*d) directly:
                    lam_coth = np.empty_like(x)
                    lam_coth[small] = (1.0 / d) * (1.0 + (xs * xs) / 3.0 - (xs ** 4) / 45.0)
                    xl = x[~small]
                    e2 = np.exp(-2.0 * np.minimum(xl, 300.0))
                    lam_coth[~small] = lam[~small] * (1.0 + e2) / (1.0 - e2)
                    Yd[1] = eps_m * lam_coth
                else:
                    Y0 = lam * eps_m
                    e2 = np.exp(-2.0 * np.minimum(x, 300.0))
                    th = (1.0 - e2) / (1.0 + e2)
                    Yd[m + 1] = Y0 * (Yd[m] + Y0 * th) / (Y0 + Yd[m] * th)
        else:
            Yd[0] = lam * EPS0 + 0j
            for m in range(M):
                d = layers[m][1] - layers[m][0]
                Y0 = lam * layers[m][2]
                e2 = np.exp(-2.0 * np.minimum(lam * d, 300.0))
                th = (1.0 - e2) / (1.0 + e2)
                Yd[m + 1] = Y0 * (Yd[m] + Y0 * th) / (Y0 + Yd[m] * th)

        # Upward admittance Yu[m] looking up from boundary m (semi-infinite air above M)
        Yu = [None] * (M + 1)
        Yu[M] = lam * EPS0 + 0j
        for m in range(M - 1, -1, -1):
            d = layers[m][1] - layers[m][0]
            Y0 = lam * layers[m][2]
            e2 = np.exp(-2.0 * np.minimum(lam * d, 300.0))
            th = (1.0 - e2) / (1.0 + e2)
            Yu[m] = Y0 * (Yu[m + 1] + Y0 * th) / (Y0 + Yu[m + 1] * th)

        dz = abs(z_hi - z_lo) * 1e-6
        if self.stackup.bottom_bc == "PEC" and idx_lo == 0:
            return np.zeros_like(lam, dtype=complex), 0j, dz

        G = 1.0 / (Yd[idx_hi] + Yu[idx_hi])
        T = np.ones_like(lam, dtype=complex)
        for m in range(idx_hi - 1, idx_lo - 1, -1):
            d = layers[m][1] - layers[m][0]
            Y0 = lam * layers[m][2]
            e1 = np.exp(-np.minimum(lam * d, 300.0))
            e2 = e1 * e1
            if m == 0 and self.stackup.bottom_bc == "PEC":
                T *= 0.0
            else:
                T *= (2.0 * Y0 * e1) / ((Y0 + Yd[m]) + (Y0 - Yd[m]) * e2)

        # Large-lambda asymptotic coefficient c_asym (exact for non-zero thicknesses)
        eps_b = layers[idx_hi - 1][2] if idx_hi > 0 else EPS0
        eps_a = layers[idx_hi][2] if idx_hi < M else EPS0
        ca = 1.0 / (eps_b + eps_a)
        for m in range(idx_hi - 1, idx_lo - 1, -1):
            eps_m = layers[m][2]
            eps_below = layers[m - 1][2] if m > 0 else EPS0
            ca *= (2.0 * eps_m) / (eps_m + eps_below)
        return G * T, complex(ca), dz

    def _build(self) -> None:
        lam, w_lam = self._lam_quad()
        J0m = j0(np.outer(self.rhos, lam))
        for i, zi in enumerate(self.z_planes):
            for j in range(i, len(self.z_planes)):
                Gt, ca, dz = self._spectral(lam, float(zi), float(self.z_planes[j]))
                self.c_asym[(i, j)] = self.c_asym[(j, i)] = ca
                self.dz_map[(i, j)] = self.dz_map[(j, i)] = dz
                asym = (ca / lam) * np.exp(-np.minimum(lam * dz, 300.0))
                rem = (Gt - asym) * lam * w_lam / (2.0 * np.pi)
                G_sm = J0m @ rem
                self.smooth_tables[(i, j)] = self.smooth_tables[(j, i)] = G_sm
                self.tables[(i, j)] = self.tables[(j, i)] = (
                    G_sm + ca / (2.0 * np.pi * np.sqrt(self.rhos ** 2 + dz ** 2))
                )

    def z_index(self, z_um: float) -> int:
        idx = int(np.argmin(np.abs(self.z_planes - z_um)))
        if abs(self.z_planes[idx] - z_um) > 0.02:
            raise ValueError(f"z={z_um:.4f} um not in GE z_planes {self.z_planes}")
        return idx

    def _eval(self, tab: np.ndarray, rho_m: np.ndarray) -> np.ndarray:
        lr = np.log(np.clip(rho_m, self.rhos[0], self.rhos[-1]))
        return np.interp(lr, self.log_rhos, tab.real) + 1j * np.interp(lr, self.log_rhos, tab.imag)

    def eval_total(self, i: int, j: int, rho_m: np.ndarray) -> np.ndarray:
        return self._eval(self.tables[(i, j)], rho_m)

    def eval_smooth(self, i: int, j: int, rho_m: np.ndarray) -> np.ndarray:
        return self._eval(self.smooth_tables[(i, j)], rho_m)


class LayeredGA:
    """Exact Sommerfeld TE magnetic vector potential correction for conductive substrates.

    Computes the smooth eddy-current + displacement correction Delta_G_A(rho, z_sum; f)
    relative to the static magnetostatic reference (PEC image at z_min if bottom_bc=='PEC',
    or free space if bottom_bc=='OPEN').

    Uses exact multi-layer TE transmission-line reflection recursion for all dielectric
    layers up to the highest conductive layer (sigma > 0) and a fast 1D log-spaced Hankel
    lookup table per unique z_sum = (z_i - z_sub) + (z_j - z_sub).
    Guaranteed passive (-Im(Delta_Gamma_TE) >= 0 for all lambda >= 0).
    """

    def __init__(
        self,
        stackup: Stackup,
        z_sums_um: Sequence[float],
        freq_hz: float,
        n_rho: int = 96,
        rho_min_um: float = 0.05,
        rho_max_um: float = 2000.0,
        n_quad: int = 64,
    ):
        self.stackup = stackup
        self.freq_hz = float(freq_hz)
        self.rhos = np.geomspace(rho_min_um * 1e-6, rho_max_um * 1e-6, n_rho)
        self.log_rhos = np.log(self.rhos)
        self.z_sums = np.unique(np.round(np.asarray(z_sums_um, dtype=float), 3))
        self.tables: Dict[int, np.ndarray] = {}
        self.active = False

        # Highest conductive dielectric layer defines the reference interface z_sub
        cond_diels = [d for d in stackup.dielectrics if d.sigma > 0.0]
        if not cond_diels:
            return
        self.active = True
        self.z_sub_um = max(d.z_top for d in cond_diels)
        self._build(n_quad)

    def _build(self, n_quad: int) -> None:
        from .stackup import EPS0, MU0

        sub_layers = [d for d in self.stackup.dielectrics if d.z_top <= self.z_sub_um + 1e-9]
        h_tot = max((self.z_sub_um - self.stackup.z_min) * 1e-6, 1e-5)
        om = 2.0 * np.pi * max(self.freq_hz, 1.0)

        # Smooth rational map u in (0, 1) -> lam in (0, inf) scaled to 1/h_tot
        xi, wi = np.polynomial.legendre.leggauss(n_quad)
        u = 0.5 * (xi + 1.0)
        du = 0.5 * wi
        lam_scale = 1.0 / h_tot
        lam = lam_scale * u / np.maximum(1.0 - u, 1e-9)
        dlam = lam_scale * du / np.maximum(1.0 - u, 1e-9) ** 2

        # Exact multi-layer TE admittance recursion from z_min up to z_sub
        # Normalize TE wave admittance Y_i = gamma_i (since mu = mu0 everywhere)
        if self.stackup.bottom_bc == "PEC":
            # PEC at z_min -> Y_in -> infinity (short circuit: Z_in = 0)
            Z_in = np.zeros_like(lam, dtype=complex)
        else:
            # OPEN air half-space below z_min -> Y_in = lam (Z_in = 1/lam)
            Z_in = 1.0 / np.maximum(lam, 1e-18)

        for d in sub_layers:
            h_m = d.thickness * 1e-6
            k_sq = om * om * MU0 * EPS0 * d.eps_r * (1.0 - 1j * d.tand) - 1j * om * MU0 * d.sigma
            g = np.sqrt(lam * lam - k_sq)
            g = np.where(g.real < 0.0, -g, g)
            th = np.tanh(g * h_m)
            # Transmission line impedance step: Z_new = (Z_in + th/g) / (1 + g*Z_in*th)
            Z_in = (Z_in + th / g) / (1.0 + g * Z_in * th)

        # Reflection coefficient looking down from lossless oxide/air (gamma_0 = lam) into z_sub:
        # Gamma_TE = (lam * Z_in - 1) / (lam * Z_in + 1)
        gamma_te = (lam * Z_in - 1.0) / (lam * Z_in + 1.0)
        gamma_ref = -np.exp(-2.0 * lam * h_tot) if self.stackup.bottom_bc == "PEC" else np.zeros_like(lam)
        d_gamma = gamma_te - gamma_ref

        J0m = j0(np.outer(self.rhos, lam))
        w_base = d_gamma * dlam * (MU0 / (4.0 * np.pi))
        for idx, zs_um in enumerate(self.z_sums):
            zs_m = max(float(zs_um), 1e-4) * 1e-6
            weights = w_base * np.exp(-np.minimum(lam * zs_m, 300.0))
            self.tables[idx] = J0m @ weights

    def eval_pair(self, z_sum_um: float, rho_m: np.ndarray) -> np.ndarray:
        if not self.active:
            return np.zeros_like(rho_m, dtype=complex)
        idx = int(np.argmin(np.abs(self.z_sums - z_sum_um)))
        tab = self.tables[idx]
        lr = np.log(np.clip(rho_m, self.rhos[0], self.rhos[-1]))
        return np.interp(lr, self.log_rhos, tab.real) + 1j * np.interp(lr, self.log_rhos, tab.imag)
