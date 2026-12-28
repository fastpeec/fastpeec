"""Broadband Adaptive Frequency Sampling (AFS) via AAA rational interpolation on Y(f)."""
from __future__ import annotations

from typing import Callable, List, Tuple
import numpy as np
from scipy.interpolate import AAA


def _y_to_s(Y: np.ndarray, inv_sqrt_z0: np.ndarray, sqrt_z0: np.ndarray) -> np.ndarray:
    """Convert port admittance Y (Np x Np) to normalized S-matrix."""
    Np = Y.shape[0]
    Ip = np.eye(Np, dtype=complex)
    Yn = sqrt_z0 @ Y @ sqrt_z0
    return (Ip - Yn) @ np.linalg.inv(Ip + Yn)


def adaptive_frequency_sample(
    freqs_ghz: np.ndarray,
    eval_y_fn: Callable[[float], np.ndarray],
    z0: np.ndarray,
    tol_s: float = 2e-3,
    min_pts: int = 6,
    max_pts: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float]]:
    """Adaptively sample Y(f) over freqs_ghz using AAA rational approximation.

    Returns (Z_all, Y_all, S_all, solved_freqs_ghz).
    If len(freqs_ghz) <= min_pts, evaluates every frequency directly with no interpolation.
    """
    freqs = np.asarray(freqs_ghz, dtype=float)
    Nf = len(freqs)
    Np = len(z0)
    sqrt_z0 = np.diag(np.sqrt(z0))
    inv_sqrt_z0 = np.diag(1.0 / np.sqrt(z0))

    if Nf <= min_pts:
        Y_all = np.zeros((Nf, Np, Np), dtype=complex)
        Z_all = np.zeros((Nf, Np, Np), dtype=complex)
        S_all = np.zeros((Nf, Np, Np), dtype=complex)
        for fi, fg in enumerate(freqs):
            Yp = eval_y_fn(float(fg))
            Yp = 0.5 * (Yp + Yp.T)
            Y_all[fi] = Yp
            Z_all[fi] = np.linalg.inv(Yp)
            S_all[fi] = _y_to_s(Yp, inv_sqrt_z0, sqrt_z0)
        return Z_all, Y_all, S_all, [float(f) for f in freqs]

    # Normalize frequency coordinate to [-1, 1] for numerical stability of AAA
    f_lo, f_hi = float(freqs[0]), float(freqs[-1])
    span = max(f_hi - f_lo, 1e-12)
    def to_u(f): return 2.0 * (f - f_lo) / span - 1.0
    u_all = to_u(freqs)

    # Initial Chebyshev-spaced anchor indices (always include endpoints)
    n0 = min(min_pts, Nf)
    cheb_u = -np.cos(np.pi * np.arange(n0) / (n0 - 1))
    anchor_idx = sorted(set(int(np.argmin(np.abs(u_all - u))) for u in cheb_u))
    # Ensure exact endpoints and exact count
    anchor_idx = sorted(set(anchor_idx + [0, Nf - 1]))
    while len(anchor_idx) < n0:
        # Insert midpoint of widest gap
        gaps = [(anchor_idx[k + 1] - anchor_idx[k], k) for k in range(len(anchor_idx) - 1)]
        _, kmax = max(gaps)
        anchor_idx.append((anchor_idx[kmax] + anchor_idx[kmax + 1]) // 2)
        anchor_idx = sorted(set(anchor_idx))

    s_cache = {}
    for idx in anchor_idx:
        Yp = eval_y_fn(float(freqs[idx]))
        Yp = 0.5 * (Yp + Yp.T)
        s_cache[idx] = _y_to_s(Yp, inv_sqrt_z0, sqrt_z0)

    def _fit_all(idxs: List[int]) -> np.ndarray:
        ua = u_all[idxs]
        S_interp = np.zeros((Nf, Np, Np), dtype=complex)
        for r in range(Np):
            for c in range(r, Np):
                vals = np.array([s_cache[i][r, c] for i in idxs], dtype=complex)
                try:
                    # S(f) is uniformly bounded (|S| <= 1) with no 1/f DC pole -> AAA converges rapidly!
                    rat = AAA(ua, vals, rtol=1e-11, max_terms=min(len(idxs), 12))
                    pred = rat(u_all)
                    if not np.all(np.isfinite(pred)):
                        raise ValueError("Non-finite AAA prediction")
                except Exception:
                    pred = (np.interp(u_all, ua, vals.real)
                            + 1j * np.interp(u_all, ua, vals.imag))
                S_interp[:, r, c] = pred
                S_interp[:, c, r] = pred
        return S_interp

    S_curr = _fit_all(anchor_idx)
    S_prev = None
    while len(anchor_idx) < max_pts:
        if S_prev is not None:
            errs = np.linalg.norm((S_curr - S_prev).reshape(Nf, -1), axis=1)
            errs[anchor_idx] = -1.0
            worst_idx = int(np.argmax(errs))
            if errs[worst_idx] < tol_s:
                break
        else:
            dS = np.linalg.norm((S_curr[1:] - S_curr[:-1]).reshape(Nf - 1, -1), axis=1)
            best_score = -1.0
            worst_idx = -1
            for k in range(len(anchor_idx) - 1):
                i0, i1 = anchor_idx[k], anchor_idx[k + 1]
                if i1 - i0 <= 1:
                    continue
                score = float(np.sum(dS[i0:i1]))
                if score > best_score:
                    best_score = score
                    worst_idx = (i0 + i1) // 2
            if worst_idx < 0:
                break

        S_prev = S_curr
        Yp = eval_y_fn(float(freqs[worst_idx]))
        Yp = 0.5 * (Yp + Yp.T)
        s_cache[worst_idx] = _y_to_s(Yp, inv_sqrt_z0, sqrt_z0)
        anchor_idx = sorted(anchor_idx + [worst_idx])
        S_curr = _fit_all(anchor_idx)

    for idx in anchor_idx:
        S_curr[idx] = s_cache[idx]

    Ip = np.eye(Np, dtype=complex)
    Y_curr = np.zeros((Nf, Np, Np), dtype=complex)
    Z_curr = np.zeros((Nf, Np, Np), dtype=complex)
    for fi in range(Nf):
        Sp = 0.5 * (S_curr[fi] + S_curr[fi].T)
        S_curr[fi] = Sp
        Yn = (Ip - Sp) @ np.linalg.inv(Ip + Sp)
        Yp = inv_sqrt_z0 @ Yn @ inv_sqrt_z0
        Y_curr[fi] = 0.5 * (Yp + Yp.T)
        Z_curr[fi] = np.linalg.inv(Y_curr[fi])
    solved_freqs = [float(freqs[i]) for i in anchor_idx]
    return Z_curr, Y_curr, S_curr, solved_freqs
