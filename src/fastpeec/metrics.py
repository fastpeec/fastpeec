"""Standard RF/mmWave N-port metrics (SE, Diff, CM, Balun, Inductor, T-line) & physics diagnostics."""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple
import numpy as np

from .mesher import Mesh
from .stackup import Stackup

C0 = 299792458.0


def extract_diff_2port(
    Z4: np.ndarray,
    freq_ghz: float,
    port_order: Tuple[int, int, int, int] = (0, 1, 2, 3),
    z_diff_ref: float = 100.0,
    z_load1: Optional[complex] = None,
    z_load2: Optional[complex] = None,
) -> Dict[str, float]:
    """Extract Differential + Common-Mode metrics from a 4-port SE Z-matrix (P1+, P1-, P2+, P2-)."""
    Zp = Z4[np.ix_(port_order, port_order)]
    Td = np.array([[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -1.0]])
    Tc = np.array([[0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.5, 0.5]])
    Zdd = Td @ Zp @ Td.T
    Zcc = Tc @ Zp @ Tc.T
    I2 = np.eye(2, dtype=complex)
    Sdd = (Zdd - z_diff_ref * I2) @ np.linalg.inv(Zdd + z_diff_ref * I2)

    w = 2.0 * math.pi * freq_ghz * 1e9
    Lp = float(Zdd[0, 0].imag / w * 1e12)
    Ls = float(Zdd[1, 1].imag / w * 1e12)
    M = float(Zdd[0, 1].imag / w * 1e12)
    Rp = float(Zdd[0, 0].real)
    Rs = float(Zdd[1, 1].real)
    Qp = float(Zdd[0, 0].imag / Rp) if abs(Rp) > 1e-12 else 0.0
    Qs = float(Zdd[1, 1].imag / Rs) if abs(Rs) > 1e-12 else 0.0
    denom = math.sqrt(max(abs(Zdd[0, 0].imag * Zdd[1, 1].imag), 1e-30))
    k = float(Zdd[0, 1].imag / denom)

    # Maximum Available Gain (MAG / Gmax) from Rollett stability factor K
    s11, s12, s21, s22 = Sdd[0, 0], Sdd[0, 1], Sdd[1, 0], Sdd[1, 1]
    delta = s11 * s22 - s12 * s21
    num_K = 1.0 - abs(s11) ** 2 - abs(s22) ** 2 + abs(delta) ** 2
    den_K = 2.0 * abs(s12 * s21)
    K = num_K / max(den_K, 1e-30)
    if K >= 1.0 and abs(s12) > 1e-15:
        mag_lin = (abs(s21) / abs(s12)) * (K - math.sqrt(max(K * K - 1.0, 0.0)))
    else:
        mag_lin = abs(s21) / max(abs(s12), 1e-15)
    mag_db = 10.0 * math.log10(max(mag_lin, 1e-30))

    # Mixed-mode S-parameters (50 Ohm SE) for CMRR
    I4 = np.eye(4, dtype=complex)
    S4 = (Zp - 50.0 * I4) @ np.linalg.inv(Zp + 50.0 * I4)
    M_mm = (1.0 / math.sqrt(2.0)) * np.array([
        [1.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, -1.0],
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 1.0],
    ])
    Smm = M_mm @ S4 @ M_mm.T
    sdd21 = abs(Smm[1, 0])
    scd21 = abs(Smm[3, 0])
    cmrr_db = 20.0 * math.log10(max(sdd21, 1e-15) / max(scd21, 1e-15))

    out = dict(
        freq_ghz=float(freq_ghz),
        Lp_pH=Lp, Ls_pH=Ls, M_pH=M, k=k,
        Qp=Qp, Qs=Qs, Rp_ohm=Rp, Rs_ohm=Rs,
        MAG_dB=float(mag_db),
        CMRR_dB=float(cmrr_db),
        Zcc11_re=float(Zcc[0, 0].real), Zcc11_im=float(Zcc[0, 0].imag),
        Zcc22_re=float(Zcc[1, 1].real), Zcc22_im=float(Zcc[1, 1].imag),
    )

    if z_load1 is not None and z_load2 is not None:
        # Power-wave transducer gain S21_load with arbitrary complex terminations Z1, Z2
        z1, z2 = complex(z_load1), complex(z_load2)
        denom_t = (Zdd[0, 0] + z1) * (Zdd[1, 1] + z2) - Zdd[0, 1] * Zdd[1, 0]
        s21_load = 2.0 * math.sqrt(max(z1.real * z2.real, 1e-30)) * Zdd[1, 0] / denom_t
        out["S21_load_dB"] = float(20.0 * math.log10(max(abs(s21_load), 1e-30)))
    return out


def extract_balun_3port(
    S3: np.ndarray,
    freq_ghz: float,
    se_port: int = 0,
    diff_ports: Tuple[int, int] = (1, 2),
) -> Dict[str, float]:
    """Extract 3-port Balun metrics: Sdd21, Scd21, CMRR, amplitude/phase imbalance, S11."""
    p0 = se_port
    p1, p2 = diff_ports
    s11 = S3[p0, p0]
    s21 = S3[p1, p0]
    s31 = S3[p2, p0]
    sdd21 = (s21 - s31) / math.sqrt(2.0)
    scd21 = (s21 + s31) / math.sqrt(2.0)
    amp_imb_db = 20.0 * math.log10(max(abs(s21), 1e-15) / max(abs(s31), 1e-15))
    # Phase difference wrapped around 180 deg
    ph_diff = math.degrees(np.angle(s21 / (s31 + 1e-30)))
    ph_imb_deg = ((ph_diff - 180.0 + 180.0) % 360.0) - 180.0
    return dict(
        freq_ghz=float(freq_ghz),
        S11_dB=float(20.0 * math.log10(max(abs(s11), 1e-15))),
        Sdd21_dB=float(20.0 * math.log10(max(abs(sdd21), 1e-15))),
        Scd21_dB=float(20.0 * math.log10(max(abs(scd21), 1e-15))),
        CMRR_dB=float(20.0 * math.log10(max(abs(sdd21), 1e-15) / max(abs(scd21), 1e-15))),
        amp_imbalance_dB=float(amp_imb_db),
        phase_imbalance_deg=float(ph_imb_deg),
    )


def extract_inductor_2port(Z2: np.ndarray, freq_ghz: float) -> Dict[str, float]:
    """Extract differential & single-ended (port-2 grounded) inductor L, Q, R from 2-port Z."""
    w = 2.0 * math.pi * freq_ghz * 1e9
    Zdiff = Z2[0, 0] + Z2[1, 1] - Z2[0, 1] - Z2[1, 0]
    Y2 = np.linalg.inv(Z2)
    Zse1 = 1.0 / Y2[0, 0]
    return dict(
        freq_ghz=float(freq_ghz),
        L_diff_pH=float(Zdiff.imag / w * 1e12),
        R_diff_ohm=float(Zdiff.real),
        Q_diff=float(Zdiff.imag / Zdiff.real) if abs(Zdiff.real) > 1e-12 else 0.0,
        L_se_pH=float(Zse1.imag / w * 1e12),
        R_se_ohm=float(Zse1.real),
        Q_se=float(Zse1.imag / Zse1.real) if abs(Zse1.real) > 1e-12 else 0.0,
    )


def extract_tline_2port(Z2: np.ndarray, freq_ghz: float, length_um: float) -> Dict[str, float]:
    """Extract characteristic impedance Z0, eps_eff, and attenuation alpha (dB/mm) via ABCD."""
    A = Z2[0, 0] / Z2[1, 0]
    B = (Z2[0, 0] * Z2[1, 1] - Z2[0, 1] * Z2[1, 0]) / Z2[1, 0]
    C = 1.0 / Z2[1, 0]
    Zc = np.sqrt(B / C)
    gamma_L = np.arccosh(A)
    L_m = length_um * 1e-6
    alpha_np_m = float(abs(gamma_L.real) / L_m)
    beta = float(abs(gamma_L.imag) / L_m)
    k0 = 2.0 * math.pi * freq_ghz * 1e9 / C0
    eps_eff = (beta / max(k0, 1e-30)) ** 2
    return dict(
        freq_ghz=float(freq_ghz),
        Z0_re_ohm=float(Zc.real),
        Z0_im_ohm=float(Zc.imag),
        eps_eff=float(eps_eff),
        alpha_dB_per_mm=float(alpha_np_m * 8.685889638 * 1e-3),
    )


def find_srf_ghz(freqs_ghz: Sequence[float], imag_z: Sequence[float]) -> Optional[float]:
    """Find first self-resonant frequency (GHz) where Im(Z) crosses zero downward."""
    f = np.asarray(freqs_ghz, dtype=float)
    x = np.asarray(imag_z, dtype=float)
    for i in range(len(f) - 1):
        if x[i] > 0.0 and x[i + 1] <= 0.0:
            frac = x[i] / (x[i] - x[i + 1])
            return float(f[i] + frac * (f[i + 1] - f[i]))
    return None


def electrical_size_diagnostic(mesh: Mesh, stackup: Stackup, max_freq_ghz: float) -> Dict[str, object]:
    """Compute electrical size D / lambda_eff and warn when quasistatic limit (~0.12) is exceeded."""
    if not mesh.panels:
        return dict(max_dim_um=0.0, d_over_lambda=0.0, quasistatic_warning=False)
    xs = [p.cx for p in mesh.panels]
    ys = [p.cy for p in mesh.panels]
    d_um = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
    # Effective dielectric permittivity seen by conductors (use max eps_r among non-air dielectrics)
    eps_max = max((d.eps_r for d in stackup.dielectrics), default=1.0)
    lam_um = (C0 / (max(max_freq_ghz, 1e-3) * 1e9)) / math.sqrt(eps_max) * 1e6
    ratio = d_um / max(lam_um, 1e-9)
    return dict(
        max_dim_um=round(d_um, 2),
        min_wavelength_um=round(lam_um, 2),
        d_over_lambda=round(ratio, 4),
        quasistatic_warning=bool(ratio > 0.12),
    )
