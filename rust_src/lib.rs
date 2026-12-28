//! Native Rust parallel kernels (PyO3 + rayon) for Fast-PEEC v0.1.
//! Bit-exact counterparts to Python `build_P` and `build_Lp` in `fastpeec/kernels.py`.

use numpy::ndarray::Array2;
use numpy::{
    IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::f64::consts::PI;

const MU0: f64 = 4.0 * PI * 1e-7;

// Exact Gauss-Legendre nodes/weights on [-0.5, 0.5]
const GL2_X: [f64; 2] = [-0.28867513459481287, 0.28867513459481287];
const GL2_W: [f64; 2] = [0.5, 0.5];

const GL3_T: [f64; 3] = [0.11270166537925831, 0.5, 0.8872983346207417];
const GL3_W: [f64; 3] = [0.2777777777777778, 0.4444444444444444, 0.2777777777777778];

const GL4_X: [f64; 4] = [
    -0.4305681557970263,
    -0.16999052179242813,
    0.16999052179242813,
    0.4305681557970263,
];
const GL4_W: [f64; 4] = [
    0.1739274225687269,
    0.3260725774312731,
    0.3260725774312731,
    0.1739274225687269,
];

// 6-pt GL on [0, 1] for exact 2D triangular-weight self-panel smooth integral
const GL6_U: [f64; 6] = [
    0.03376524289842399,
    0.16939530676686776,
    0.38069040695840155,
    0.6193095930415985,
    0.8306046932331323,
    0.966234757101576,
];
const GL6_W: [f64; 6] = [
    0.08566224618958517,
    0.1803807865240693,
    0.23395696728634552,
    0.23395696728634552,
    0.1803807865240693,
    0.08566224618958517,
];

#[inline(always)]
fn rect_f(u: f64, v: f64, az: f64) -> f64 {
    let az2 = az * az;
    let r = (u * u + v * v + az2).sqrt();
    let ru = (u * u + az2).sqrt().max(1e-30);
    let rv = (v * v + az2).sqrt().max(1e-30);
    let t3 = if az > 1e-18 {
        az * (u * v).atan2((az * r).max(1e-30))
    } else {
        0.0
    };
    u * (v / ru).asinh() + v * (u / rv).asinh() - t3
}

#[inline(always)]
fn rect_avg_inv_r(x0: f64, y0: f64, z0: f64, a: f64, b: f64) -> f64 {
    let az = z0.abs();
    let xp = 0.5 * a - x0;
    let xm = -0.5 * a - x0;
    let yp = 0.5 * b - y0;
    let ym = -0.5 * b - y0;
    (rect_f(xp, yp, az) - rect_f(xm, yp, az) - rect_f(xp, ym, az) + rect_f(xm, ym, az)) / (a * b)
}

#[inline(always)]
fn self_rect_avg_inv_r(a: f64, b: f64) -> f64 {
    let ab = a * b;
    (2.0 * b * (a / b).asinh() + 2.0 * a * (b / a).asinh()
        - (2.0 / 3.0) * ((a * a + b * b).powf(1.5) - a.powi(3) - b.powi(3)) / ab)
        / ab
}

/// O(1) log-uniform table interpolation (matches np.interp on geomspaced rhos).
#[inline(always)]
fn interp_uniform_log(
    tab: &[f64],
    offset: usize,
    n_rho: usize,
    lr_min: f64,
    inv_dlr: f64,
    rho: f64,
) -> f64 {
    let lr = rho.max(1e-30).ln();
    let pos = (lr - lr_min) * inv_dlr;
    if pos <= 0.0 {
        return tab[offset];
    }
    let last = (n_rho - 1) as f64;
    if pos >= last {
        return tab[offset + n_rho - 1];
    }
    let k = pos as usize;
    let frac = pos - (k as f64);
    let v0 = tab[offset + k];
    let v1 = tab[offset + k + 1];
    v0 + frac * (v1 - v0)
}

#[inline(always)]
fn eval_weighted_tab(
    tab_re: &[f64],
    tab_im: &[f64],
    n_z: usize,
    n_rho: usize,
    lr_min: f64,
    inv_dlr: f64,
    wi_list: &[(usize, f64)],
    wj_list: &[(usize, f64)],
    rho: f64,
) -> (f64, f64) {
    let mut re = 0.0;
    let mut im = 0.0;
    for &(zi, wi) in wi_list {
        for &(zj, wj) in wj_list {
            let w = wi * wj;
            let off = (zi * n_z + zj) * n_rho;
            re += w * interp_uniform_log(tab_re, off, n_rho, lr_min, inv_dlr, rho);
            im += w * interp_uniform_log(tab_im, off, n_rho, lr_min, inv_dlr, rho);
        }
    }
    (re, im)
}

/// Parallel 3D surface-panel potential matrix assembly P = P_re + j*P_im (F^-1).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn build_p_rs<'py>(
    py: Python<'py>,
    c: PyReadonlyArray2<'py, f64>,
    u: PyReadonlyArray2<'py, f64>,
    v: PyReadonlyArray2<'py, f64>,
    n_vec: PyReadonlyArray2<'py, f64>,
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    w_z: PyReadonlyArray2<'py, f64>,
    ca_re: PyReadonlyArray2<'py, f64>,
    ca_im: PyReadonlyArray2<'py, f64>,
    log_rhos: PyReadonlyArray1<'py, f64>,
    tot_re: PyReadonlyArray3<'py, f64>,
    tot_im: PyReadonlyArray3<'py, f64>,
    sm_re: PyReadonlyArray3<'py, f64>,
    sm_im: PyReadonlyArray3<'py, f64>,
    near_ratio: f64,
    n_gl_near: usize,
    n_gl_very_near: usize,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
    let c_s = c.as_slice()?;
    let u_s = u.as_slice()?;
    let v_s = v.as_slice()?;
    let nv_s = n_vec.as_slice()?;
    let a_s = a.as_slice()?;
    let b_s = b.as_slice()?;
    let wz_s = w_z.as_slice()?;
    let care_s = ca_re.as_slice()?;
    let caim_s = ca_im.as_slice()?;
    let lr_s = log_rhos.as_slice()?;
    let tre_s = tot_re.as_slice()?;
    let tim_s = tot_im.as_slice()?;
    let sre_s = sm_re.as_slice()?;
    let sim_s = sm_im.as_slice()?;

    let n = a_s.len();
    let n_z = w_z.shape()[1];
    let n_rho = lr_s.len();
    let lr_min = lr_s[0];
    let rho_min = lr_min.exp();
    let inv_dlr = ((n_rho - 1) as f64) / (lr_s[n_rho - 1] - lr_min);

    // Compact sparse z-weights per panel (1 entry for horizontal, 2 for vertical)
    let z_lists: Vec<Vec<(usize, f64)>> = (0..n)
        .map(|i| {
            let mut list = Vec::with_capacity(2);
            for z in 0..n_z {
                let w = wz_s[i * n_z + z];
                if w > 0.0 {
                    list.push((z, w));
                }
            }
            list
        })
        .collect();

    // Parallel computation of upper-triangle + diagonal per row i
    let rows: Vec<(Vec<f64>, Vec<f64>)> = py.allow_threads(|| {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let mut r_re = vec![0.0f64; n - i];
                let mut r_im = vec![0.0f64; n - i];
                let ci = [c_s[3 * i], c_s[3 * i + 1], c_s[3 * i + 2]];
                let ui = [u_s[3 * i], u_s[3 * i + 1], u_s[3 * i + 2]];
                let vi = [v_s[3 * i], v_s[3 * i + 1], v_s[3 * i + 2]];
                let ai = a_s[i];
                let bi = b_s[i];
                let max_i = ai.max(bi);
                let area_i = ai * bi;
                let wi_list = &z_lists[i];

                // Diagonal self-term (j == i)
                {
                    let avg_r = self_rect_avg_inv_r(ai, bi);
                    let mut ca_r = 0.0;
                    let mut ca_i = 0.0;
                    for &(za, wa) in wi_list {
                        for &(zb, wb) in wi_list {
                            let w = wa * wb;
                            ca_r += w * care_s[za * n_z + zb];
                            ca_i += w * caim_s[za * n_z + zb];
                        }
                    }
                    let mut sm_r = 0.0;
                    let mut sm_i = 0.0;
                    for ku in 0..6 {
                        let uu = GL6_U[ku];
                        let wu = GL6_W[ku];
                        for kv in 0..6 {
                            let vv = GL6_U[kv];
                            let w2 = 4.0 * (1.0 - uu) * (1.0 - vv) * wu * GL6_W[kv];
                            let dx = uu * ai * ui[0] + vv * bi * vi[0];
                            let dy = uu * ai * ui[1] + vv * bi * vi[1];
                            let r_pt = (dx * dx + dy * dy).sqrt().max(rho_min);
                            let (sr, si) = eval_weighted_tab(
                                sre_s, sim_s, n_z, n_rho, lr_min, inv_dlr, wi_list, wi_list, r_pt,
                            );
                            sm_r += w2 * sr;
                            sm_i += w2 * si;
                        }
                    }
                    let inv2pi = 1.0 / (2.0 * PI);
                    r_re[0] = (ca_r * inv2pi) * avg_r + sm_r;
                    r_im[0] = (ca_i * inv2pi) * avg_r + sm_i;
                }

                // Off-diagonal upper triangle (j > i)
                for j in (i + 1)..n {
                    let cj = [c_s[3 * j], c_s[3 * j + 1], c_s[3 * j + 2]];
                    let dx = ci[0] - cj[0];
                    let dy = ci[1] - cj[1];
                    let dz = ci[2] - cj[2];
                    let rho = (dx * dx + dy * dy).sqrt();
                    let dist3 = (rho * rho + dz * dz).sqrt();
                    let aj = a_s[j];
                    let bj = b_s[j];
                    let scale = max_i.max(aj.max(bj));
                    let wj_list = &z_lists[j];

                    if dist3 >= near_ratio * scale {
                        let (tr, ti) = eval_weighted_tab(
                            tre_s, tim_s, n_z, n_rho, lr_min, inv_dlr, wi_list, wj_list, rho,
                        );
                        r_re[j - i] = tr;
                        r_im[j - i] = ti;
                    } else {
                        // Swap so larger panel is the exact analytical target
                        let (s_idx, t_idx) = if area_i > aj * bj { (j, i) } else { (i, j) };
                        let cs = [c_s[3 * s_idx], c_s[3 * s_idx + 1], c_s[3 * s_idx + 2]];
                        let us = [u_s[3 * s_idx], u_s[3 * s_idx + 1], u_s[3 * s_idx + 2]];
                        let vs = [v_s[3 * s_idx], v_s[3 * s_idx + 1], v_s[3 * s_idx + 2]];
                        let a_src = a_s[s_idx];
                        let b_src = b_s[s_idx];

                        let ct = [c_s[3 * t_idx], c_s[3 * t_idx + 1], c_s[3 * t_idx + 2]];
                        let ut = [u_s[3 * t_idx], u_s[3 * t_idx + 1], u_s[3 * t_idx + 2]];
                        let vt = [v_s[3 * t_idx], v_s[3 * t_idx + 1], v_s[3 * t_idx + 2]];
                        let nt = [nv_s[3 * t_idx], nv_s[3 * t_idx + 1], nv_s[3 * t_idx + 2]];
                        let a_tgt = a_s[t_idx];
                        let b_tgt = b_s[t_idx];

                        let ws_l = &z_lists[s_idx];
                        let wt_l = &z_lists[t_idx];
                        let mut ca_r = 0.0;
                        let mut ca_i = 0.0;
                        for &(zs, ws) in ws_l {
                            for &(zt, wt) in wt_l {
                                let w = ws * wt;
                                ca_r += w * care_s[zs * n_z + zt];
                                ca_i += w * caim_s[zs * n_z + zt];
                            }
                        }

                        let n_gl = if dist3 < 1.2 * scale {
                            n_gl_very_near
                        } else {
                            n_gl_near
                        };
                        let (gx, gw): (&[f64], &[f64]) = if n_gl <= 2 {
                            (&GL2_X, &GL2_W)
                        } else {
                            (&GL4_X, &GL4_W)
                        };

                        let mut avg_invr = 0.0;
                        let mut sm_r = 0.0;
                        let mut sm_i = 0.0;
                        for (&su, &wu) in gx.iter().zip(gw.iter()) {
                            let sau = su * a_src;
                            for (&sv, &wv) in gx.iter().zip(gw.iter()) {
                                let sbv = sv * b_src;
                                let wt_q = wu * wv;
                                let px = cs[0] + sau * us[0] + sbv * vs[0] - ct[0];
                                let py = cs[1] + sau * us[1] + sbv * vs[1] - ct[1];
                                let pz = cs[2] + sau * us[2] + sbv * vs[2] - ct[2];
                                let x0 = px * ut[0] + py * ut[1] + pz * ut[2];
                                let y0 = px * vt[0] + py * vt[1] + pz * vt[2];
                                let z0 = px * nt[0] + py * nt[1] + pz * nt[2];
                                avg_invr += wt_q * rect_avg_inv_r(x0, y0, z0, a_tgt, b_tgt);
                                let r_pt = (px * px + py * py).sqrt();
                                let (sr, si) = eval_weighted_tab(
                                    sre_s, sim_s, n_z, n_rho, lr_min, inv_dlr, ws_l, wt_l, r_pt,
                                );
                                sm_r += wt_q * sr;
                                sm_i += wt_q * si;
                            }
                        }
                        let inv2pi = 1.0 / (2.0 * PI);
                        r_re[j - i] = (ca_r * inv2pi) * avg_invr + sm_r;
                        r_im[j - i] = (ca_i * inv2pi) * avg_invr + sm_i;
                    }
                }
                (r_re, r_im)
            })
            .collect()
    });

    let mut out_re = Array2::<f64>::zeros((n, n));
    let mut out_im = Array2::<f64>::zeros((n, n));
    for (i, (r_re, r_im)) in rows.into_iter().enumerate() {
        out_re[[i, i]] = r_re[0];
        out_im[[i, i]] = r_im[0];
        for k in 1..(n - i) {
            let j = i + k;
            out_re[[i, j]] = r_re[k];
            out_re[[j, i]] = r_re[k];
            out_im[[i, j]] = r_im[k];
            out_im[[j, i]] = r_im[k];
        }
    }
    Ok((out_re.into_pyarray_bound(py), out_im.into_pyarray_bound(py)))
}

#[inline(always)]
fn neumann_line_to_line(
    pa1: [f64; 3],
    veca: [f64; 3],
    la: f64,
    pb1: [f64; 3],
    ub: [f64; 3],
    lb: f64,
    gmd_floor: f64,
) -> f64 {
    let g2 = gmd_floor * gmd_floor + 1e-28;
    let mut mn = 0.0;
    for k in 0..3 {
        let tk = GL3_T[k];
        let wk = GL3_W[k];
        let dx = (pa1[0] + tk * veca[0]) - pb1[0];
        let dy = (pa1[1] + tk * veca[1]) - pb1[1];
        let dz = (pa1[2] + tk * veca[2]) - pb1[2];
        let proj = dx * ub[0] + dy * ub[1] + dz * ub[2];
        let d2 = dx * dx + dy * dy + dz * dz;
        let perp2 = (d2 - proj * proj).max(0.0);
        let perp = (perp2 + 0.04 * g2 * (-perp2 / g2).exp()).sqrt();
        mn += (wk * la) * (((lb - proj) / perp).asinh() + (proj / perp).asinh());
    }
    mn
}

/// Parallel rectangular-bar partial inductance matrix Lp (H) with optional PEC ground image.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn build_lp_rs<'py>(
    py: Python<'py>,
    p1: PyReadonlyArray2<'py, f64>,
    p2: PyReadonlyArray2<'py, f64>,
    fw: PyReadonlyArray1<'py, f64>,
    ft: PyReadonlyArray1<'py, f64>,
    w_dir: PyReadonlyArray2<'py, f64>,
    near_ratio: f64,
    use_pec: bool,
    pec_z_m: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let p1_s = p1.as_slice()?;
    let p2_s = p2.as_slice()?;
    let fw_s = fw.as_slice()?;
    let ft_s = ft.as_slice()?;
    let wd_s = w_dir.as_slice()?;
    let nb = fw_s.len();

    let mut vec_a = vec![[0.0f64; 3]; nb];
    let mut len_a = vec![0.0f64; nb];
    let mut u_a = vec![[0.0f64; 3]; nb];
    let mut mid_a = vec![[0.0f64; 3]; nb];
    let mut gmd_a = vec![0.0f64; nb];

    for i in 0..nb {
        let vx = p2_s[3 * i] - p1_s[3 * i];
        let vy = p2_s[3 * i + 1] - p1_s[3 * i + 1];
        let vz = p2_s[3 * i + 2] - p1_s[3 * i + 2];
        let l = (vx * vx + vy * vy + vz * vz).sqrt();
        let ls = l.max(1e-12);
        vec_a[i] = [vx, vy, vz];
        len_a[i] = l;
        u_a[i] = [vx / ls, vy / ls, vz / ls];
        mid_a[i] = [
            0.5 * (p1_s[3 * i] + p2_s[3 * i]),
            0.5 * (p1_s[3 * i + 1] + p2_s[3 * i + 1]),
            0.5 * (p1_s[3 * i + 2] + p2_s[3 * i + 2]),
        ];
        gmd_a[i] = 0.2235 * (fw_s[i] + ft_s[i]);
    }

    let c_fac = MU0 / (4.0 * PI);

    let rows: Vec<Vec<f64>> = py.allow_threads(|| {
        (0..nb)
            .into_par_iter()
            .map(|i| {
                let mut row = vec![0.0f64; nb - i];
                let pa1 = [p1_s[3 * i], p1_s[3 * i + 1], p1_s[3 * i + 2]];
                let va = vec_a[i];
                let la = len_a[i];
                let ua = u_a[i];
                let ma = mid_a[i];
                let ga = gmd_a[i];
                let fwi = fw_s[i];
                let fti = ft_s[i];
                let wdi = [wd_s[3 * i], wd_s[3 * i + 1], wd_s[3 * i + 2]];

                // Diagonal Grover/Rosa self-inductance
                let ratio = la.max(1e-12) / ga;
                let mut diag = (MU0 * la / (2.0 * PI))
                    * ((ratio + (1.0 + ratio * ratio).sqrt()).ln()
                        - (1.0 + 1.0 / (ratio * ratio)).sqrt()
                        + 1.0 / ratio);

                if use_pec {
                    // Self-image contribution
                    let pb1_im = [pa1[0], pa1[1], 2.0 * pec_z_m - pa1[2]];
                    let ub_im = [ua[0], ua[1], -ua[2]];
                    let dot_im = -(ua[0] * ua[0] + ua[1] * ua[1]) + ua[2] * ua[2];
                    let dz_im = 2.0 * (ma[2] - pec_z_m);
                    let dist_im = dz_im.abs().max(1e-15);
                    if dot_im.abs() > 1e-6 {
                        if dist_im < near_ratio * la {
                            let mn_im = neumann_line_to_line(pa1, va, la, pb1_im, ub_im, la, ga);
                            diag += c_fac * dot_im * mn_im;
                        } else {
                            diag += c_fac * dot_im * (la * la) / dist_im;
                        }
                    }
                }
                row[0] = diag;

                // Off-diagonal j > i
                for j in (i + 1)..nb {
                    let pb1 = [p1_s[3 * j], p1_s[3 * j + 1], p1_s[3 * j + 2]];
                    let lb = len_a[j];
                    let ub = u_a[j];
                    let mb = mid_a[j];
                    let dot = ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2];
                    let dx = ma[0] - mb[0];
                    let dy = ma[1] - mb[1];
                    let dz = ma[2] - mb[2];
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-15);

                    let mut val = if dot.abs() <= 1e-6 {
                        0.0
                    } else {
                        let max_l = la.max(lb);
                        let max_xs = fwi.max(fti).max(fw_s[j].max(ft_s[j]));
                        let near_th = (near_ratio * max_l).max(6.0 * max_xs);
                        if dist >= near_th {
                            c_fac * dot * (la * lb) / dist
                        } else if dist < 2.5 * (fwi + fw_s[j] + fti + ft_s[j]) {
                            let wdj = [wd_s[3 * j], wd_s[3 * j + 1], wd_s[3 * j + 2]];
                            let sub_gmd = 0.12 * (ga + gmd_a[j]);
                            let mut mn_tot = 0.0;
                            for ki in 0..4 {
                                let sfi = GL4_X[ki] * fwi;
                                let pa_off = [
                                    pa1[0] + sfi * wdi[0],
                                    pa1[1] + sfi * wdi[1],
                                    pa1[2] + sfi * wdi[2],
                                ];
                                for kj in 0..4 {
                                    let sfj = GL4_X[kj] * fw_s[j];
                                    let pb_off = [
                                        pb1[0] + sfj * wdj[0],
                                        pb1[1] + sfj * wdj[1],
                                        pb1[2] + sfj * wdj[2],
                                    ];
                                    mn_tot += (GL4_W[ki] * GL4_W[kj])
                                        * neumann_line_to_line(pa_off, va, la, pb_off, ub, lb, sub_gmd);
                                }
                            }
                            c_fac * dot * mn_tot
                        } else {
                            let gmd_pair = 0.5 * (ga + gmd_a[j]);
                            c_fac * dot * neumann_line_to_line(pa1, va, la, pb1, ub, lb, gmd_pair)
                        }
                    };

                    if use_pec {
                        let dot_im = -(ua[0] * ub[0] + ua[1] * ub[1]) + ua[2] * ub[2];
                        if dot_im.abs() > 1e-6 {
                            let pb1_im = [pb1[0], pb1[1], 2.0 * pec_z_m - pb1[2]];
                            let ub_im = [ub[0], ub[1], -ub[2]];
                            let dz_im = ma[2] - (2.0 * pec_z_m - mb[2]);
                            let dist_im = (dx * dx + dy * dy + dz_im * dz_im).sqrt().max(1e-15);
                            let max_l = la.max(lb);
                            if dist_im < near_ratio * max_l {
                                let gmd_im = 0.5 * (ga + gmd_a[j]);
                                let mn_im = neumann_line_to_line(pa1, va, la, pb1_im, ub_im, lb, gmd_im);
                                // Symmetrize i->j_img and j->i_img average (matches Python 0.5*(Lp_img + Lp_img.T))
                                let pa1_im = [pa1[0], pa1[1], 2.0 * pec_z_m - pa1[2]];
                                let ua_im = [ua[0], ua[1], -ua[2]];
                                let mn_im2 = neumann_line_to_line(pb1, vec_a[j], lb, pa1_im, ua_im, la, gmd_im);
                                val += 0.5 * c_fac * dot_im * (mn_im + mn_im2);
                            } else {
                                val += c_fac * dot_im * (la * lb) / dist_im;
                            }
                        }
                    }
                    row[j - i] = val;
                }
                row
            })
            .collect()
    });

    let mut out = Array2::<f64>::zeros((nb, nb));
    for (i, r) in rows.into_iter().enumerate() {
        out[[i, i]] = r[0];
        for k in 1..(nb - i) {
            let j = i + k;
            out[[i, j]] = r[k];
            out[[j, i]] = r[k];
        }
    }
    Ok(out.into_pyarray_bound(py))
}

#[pymodule]
fn _fastpeec_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(build_p_rs, m)?)?;
    m.add_function(wrap_pyfunction!(build_lp_rs, m)?)?;
    Ok(())
}
