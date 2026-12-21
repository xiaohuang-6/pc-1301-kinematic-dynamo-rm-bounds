"""Independent sparse-eigenvalue audit and follow-up solver for PC-001301.

Reproduces the staggered cylindrical Yee discretization of solve.cpp as exact
sparse complex matrices (L_diff, L_adv) without RKC2 time-stepping, enforces
exact solenoidal projection via the block-triangular grad-div penalty
L_diff + Rm * L_adv - c * D^H D, and supports:
  - exact spectral-radius and RKC2 amplification-factor verification,
  - exact critical Rm_omega evaluation for archived flow vectors,
  - interface-aligned grid / eta_ext / outer-box convergence studies,
  - localized-flow tall-cylinder scaling experiments.
"""

import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def eval_u_and_omega(r, z, Gamma, c, nrp=3, nzp=4, nrphi=3, nzphi=4):
    """Evaluate FlowBasis velocity (u_r, u_phi, u_z) and vorticity at scalar (r, z)."""
    if r >= 1.0 or abs(z) >= 0.5 * Gamma:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    inv_hz = 2.0 / Gamma
    xi = z * inv_hz
    s = r * r
    x = 2.0 * s - 1.0
    om_s = 1.0 - s
    om_xi2 = 1.0 - xi * xi

    Ep_s = om_s * om_s
    Ep_s_d = -2.0 * om_s
    Ep_s_dd = 2.0
    Ep_z = om_xi2 * om_xi2
    Ep_z_d = -4.0 * xi * om_xi2
    Ep_z_dd = -4.0 * (1.0 - 3.0 * xi * xi)

    max_r = max(nrp, nrphi)
    max_z = max(nzp, nzphi)
    Tx = [0.0] * max_r
    Txd = [0.0] * max_r
    Txdd = [0.0] * max_r
    Tx[0] = 1.0
    if max_r > 1:
        Tx[1] = x
        Txd[1] = 1.0
    for k in range(2, max_r):
        Tx[k] = 2.0 * x * Tx[k - 1] - Tx[k - 2]
        Txd[k] = 2.0 * Tx[k - 1] + 2.0 * x * Txd[k - 1] - Txd[k - 2]
        Txdd[k] = 4.0 * Txd[k - 1] + 2.0 * x * Txdd[k - 1] - Txdd[k - 2]

    Tz = [0.0] * max_z
    Tzd = [0.0] * max_z
    Tzdd = [0.0] * max_z
    Tz[0] = 1.0
    if max_z > 1:
        Tz[1] = xi
        Tzd[1] = 1.0
    for k in range(2, max_z):
        Tz[k] = 2.0 * xi * Tz[k - 1] - Tz[k - 2]
        Tzd[k] = 2.0 * Tz[k - 1] + 2.0 * xi * Tzd[k - 1] - Tzd[k - 2]
        Tzdd[k] = 4.0 * Tzd[k - 1] + 2.0 * xi * Tzdd[k - 1] - Tzdd[k - 2]

    P = P_s = P_ss = P_xi = P_xixi = 0.0
    for j in range(nrp):
        tj, dtj, ddtj = Tx[j], 2.0 * Txd[j], 4.0 * Txdd[j]
        for k in range(nzp):
            a = c[j * nzp + k]
            if a == 0.0:
                continue
            P += a * tj * Tz[k]
            P_s += a * dtj * Tz[k]
            P_ss += a * ddtj * Tz[k]
            P_xi += a * tj * Tzd[k]
            P_xixi += a * tj * Tzdd[k]

    f = Ep_s * Ep_z * P
    f_s = Ep_z * (Ep_s_d * P + Ep_s * P_s)
    f_ss = Ep_z * (Ep_s_dd * P + 2.0 * Ep_s_d * P_s + Ep_s * P_ss)
    f_z = Ep_s * (Ep_z_d * P + Ep_z * P_xi) * inv_hz
    f_zz = Ep_s * (Ep_z_dd * P + 2.0 * Ep_z_d * P_xi + Ep_z * P_xixi) * inv_hz * inv_hz

    ur = -r * f_z
    uz = 2.0 * f + 2.0 * s * f_s
    omphi = -r * (f_zz + 8.0 * f_s + 4.0 * s * f_ss)

    npsi = nrp * nzp
    Q = Q_s = Q_xi = 0.0
    for j in range(nrphi):
        tj, dtj = Tx[j], 2.0 * Txd[j]
        for k in range(nzphi):
            b = c[npsi + j * nzphi + k]
            if b == 0.0:
                continue
            Q += b * tj * Tz[k]
            Q_s += b * dtj * Tz[k]
            Q_xi += b * tj * Tzd[k]

    g = om_s * om_xi2 * Q
    g_s = om_xi2 * (-Q + om_s * Q_s)
    g_z = om_s * (-2.0 * xi * Q + om_xi2 * Q_xi) * inv_hz
    uphi = r * g
    omr = -r * g_z
    omz = 2.0 * g + 2.0 * s * g_s
    return ur, uphi, uz, omr, omphi, omz


def eval_u_vec(r_arr, z_arr, Gamma, c, nrp=3, nzp=4, nrphi=3, nzphi=4):
    """Vectorized FlowBasis velocity evaluation matching solve.cpp."""
    r_arr = np.asarray(r_arr, dtype=float)
    z_arr = np.asarray(z_arr, dtype=float)
    ur = np.zeros_like(r_arr)
    up = np.zeros_like(r_arr)
    uz = np.zeros_like(r_arr)
    mask = (r_arr < 1.0) & (np.abs(z_arr) < 0.5 * Gamma)
    if not np.any(mask):
        return ur, up, uz
    r = r_arr[mask]
    z = z_arr[mask]
    inv_hz = 2.0 / Gamma
    xi = z * inv_hz
    s = r * r
    x = 2.0 * s - 1.0
    om_s = 1.0 - s
    om_xi2 = 1.0 - xi * xi
    Ep_s = om_s * om_s
    Ep_s_d = -2.0 * om_s
    Ep_z = om_xi2 * om_xi2
    Ep_z_d = -4.0 * xi * om_xi2

    max_r = max(nrp, nrphi)
    max_z = max(nzp, nzphi)
    Tx = np.zeros((max_r, len(r)))
    Txd = np.zeros((max_r, len(r)))
    Tx[0] = 1.0
    if max_r > 1:
        Tx[1] = x
        Txd[1] = 1.0
    for k in range(2, max_r):
        Tx[k] = 2.0 * x * Tx[k - 1] - Tx[k - 2]
        Txd[k] = 2.0 * Tx[k - 1] + 2.0 * x * Txd[k - 1] - Txd[k - 2]

    Tz = np.zeros((max_z, len(r)))
    Tzd = np.zeros((max_z, len(r)))
    Tz[0] = 1.0
    if max_z > 1:
        Tz[1] = xi
        Tzd[1] = 1.0
    for k in range(2, max_z):
        Tz[k] = 2.0 * xi * Tz[k - 1] - Tz[k - 2]
        Tzd[k] = 2.0 * Tz[k - 1] + 2.0 * xi * Tzd[k - 1] - Tzd[k - 2]

    P = np.zeros(len(r))
    P_s = np.zeros(len(r))
    P_xi = np.zeros(len(r))
    for j in range(nrp):
        for k in range(nzp):
            a = c[j * nzp + k]
            if a == 0.0:
                continue
            P += a * Tx[j] * Tz[k]
            P_s += a * 2.0 * Txd[j] * Tz[k]
            P_xi += a * Tx[j] * Tzd[k]

    f = Ep_s * Ep_z * P
    f_s = Ep_z * (Ep_s_d * P + Ep_s * P_s)
    f_z = Ep_s * (Ep_z_d * P + Ep_z * P_xi) * inv_hz
    ur[mask] = -r * f_z
    uz[mask] = 2.0 * f + 2.0 * s * f_s

    npsi = nrp * nzp
    Q = np.zeros(len(r))
    for j in range(nrphi):
        for k in range(nzphi):
            b = c[npsi + j * nzphi + k]
            if b == 0.0:
                continue
            Q += b * Tx[j] * Tz[k]
    up[mask] = r * om_s * om_xi2 * Q
    return ur, up, uz


def compute_norms_gl(Gamma, c, nq=24, basis_shape=(3, 4, 3, 4)):
    """Compute volume RMS vorticity W and RMS speed U via nq x nq Gauss-Legendre."""
    xs, ws = np.polynomial.legendre.leggauss(nq)
    sum_w2 = 0.0
    sum_u2 = 0.0
    for t, wt in zip(xs, ws):
        s = 0.5 * (1.0 + t)
        r = math.sqrt(s)
        w_s = 0.25 * wt
        for xi, wxi in zip(xs, ws):
            z = 0.5 * Gamma * xi
            w = w_s * wxi
            ur, up, uz, omr, omp, omz = eval_u_and_omega(r, z, Gamma, c, *basis_shape)
            sum_w2 += w * (omr * omr + omp * omp + omz * omz)
            sum_u2 += w * (ur * ur + up * up + uz * uz)
    return math.sqrt(sum_w2), math.sqrt(sum_u2)


def build_yee_ops(Gam_cond, rc, rf, zc, zf, eta_ext, m, flow_fn, iface_tol=1e-12):
    """Build exact sparse matrices (L_diff, L_adv, Dfull, neg_curl, C_eta) for YeeDynamo."""
    Nr = len(rc)
    Nz = len(zc)
    dr = rf[1] - rf[0]
    dz = zf[1] - zf[0]
    N = Nr * Nz
    idr = 1.0 / dr
    idz = 1.0 / dz
    im = 1j * m
    half_g = 0.5 * Gam_cond

    def id_b(comp, i, j):
        return comp * N + i * Nz + j

    def cell_eta(r, z):
        return 1.0 if (r <= 1.0 + iface_tol and abs(z) <= half_g + iface_tol) else eta_ext

    ii, jj = np.meshgrid(np.arange(Nr), np.arange(Nz), indexing="ij")
    iif, jjf = ii.ravel(), jj.ravel()
    ur_r, up_r, uz_r = flow_fn(rc[iif], zf[jjf])
    ur_p, up_p, uz_p = flow_fn(rf[iif], zf[jjf])
    ur_z, up_z, uz_z = flow_fn(rf[iif], zc[jjf])

    dr_r, dr_c, dr_v = [], [], []
    ar_r, ar_c, ar_v = [], [], []
    for i in range(Nr):
        inv_r = 1.0 / rc[i]
        for j in range(Nz):
            k = i * Nz + j
            if j > 0:
                eta = cell_eta(rc[i], zf[j])
                r0 = id_b(0, i, j)
                dr_r += [r0, r0, r0]
                dr_c += [id_b(2, i, j), id_b(1, i, j), id_b(1, i, j - 1)]
                dr_v += [eta * im * inv_r, -eta * idz, eta * idz]
                if up_r[k] != 0.0 or uz_r[k] != 0.0:
                    ar_r += [r0, r0, r0]
                    ar_c += [id_b(2, i, j), id_b(1, i, j), id_b(1, i, j - 1)]
                    ar_v += [-up_r[k], 0.5 * uz_r[k], 0.5 * uz_r[k]]
            if i > 0:
                inv_rf = 1.0 / rf[i]
                eta_z = cell_eta(rf[i], zc[j])
                r2 = id_b(2, i, j)
                dr_r += [r2, r2, r2]
                dr_c += [id_b(1, i, j), id_b(1, i - 1, j), id_b(0, i, j)]
                dr_v += [eta_z * rc[i] * inv_rf * idr, -eta_z * rc[i - 1] * inv_rf * idr, -eta_z * im * inv_rf]
                if ur_z[k] != 0.0 or up_z[k] != 0.0:
                    ar_r += [r2, r2, r2]
                    ar_c += [id_b(1, i, j), id_b(1, i - 1, j), id_b(0, i, j)]
                    ar_v += [-0.5 * ur_z[k], -0.5 * ur_z[k], up_z[k]]
                if j > 0:
                    eta_p = cell_eta(rf[i], zf[j])
                    r1 = id_b(1, i, j)
                    dr_r += [r1, r1, r1, r1]
                    dr_c += [id_b(0, i, j), id_b(0, i, j - 1), id_b(2, i, j), id_b(2, i - 1, j)]
                    dr_v += [eta_p * idz, -eta_p * idz, -eta_p * idr, eta_p * idr]
                    if uz_p[k] != 0.0 or ur_p[k] != 0.0:
                        ar_r += [r1, r1, r1, r1]
                        ar_c += [id_b(0, i, j), id_b(0, i, j - 1), id_b(2, i, j), id_b(2, i - 1, j)]
                        ar_v += [-0.5 * uz_p[k], -0.5 * uz_p[k], 0.5 * ur_p[k], 0.5 * ur_p[k]]

    C_eta = sp.csc_matrix((dr_v, (dr_r, dr_c)), shape=(3 * N, 3 * N), dtype=np.complex128)
    A_E = sp.csc_matrix((ar_v, (ar_r, ar_c)), shape=(3 * N, 3 * N), dtype=np.complex128)

    nr_r, nr_c, nr_v = [], [], []
    for i in range(Nr):
        inv_rc = 1.0 / rc[i]
        for j in range(Nz):
            if i > 0:
                r0 = id_b(0, i, j)
                nr_r += [r0, r0]
                nr_c += [id_b(2, i, j), id_b(1, i, j)]
                nr_v += [-im / rf[i], -idz]
                if j + 1 < Nz:
                    nr_r.append(r0)
                    nr_c.append(id_b(1, i, j + 1))
                    nr_v.append(idz)
            r1 = id_b(1, i, j)
            nr_r += [r1, r1]
            nr_c += [id_b(0, i, j), id_b(2, i, j)]
            nr_v += [idz, -idr]
            if j + 1 < Nz:
                nr_r.append(r1)
                nr_c.append(id_b(0, i, j + 1))
                nr_v.append(-idz)
            if i + 1 < Nr:
                nr_r.append(r1)
                nr_c.append(id_b(2, i + 1, j))
                nr_v.append(idr)
            if j > 0:
                r2 = id_b(2, i, j)
                nr_r += [r2, r2]
                nr_c += [id_b(1, i, j), id_b(0, i, j)]
                nr_v += [rf[i] * inv_rc * idr, im * inv_rc]
                if i + 1 < Nr:
                    nr_r.append(r2)
                    nr_c.append(id_b(1, i + 1, j))
                    nr_v.append(-rf[i + 1] * inv_rc * idr)
    neg_curl = sp.csc_matrix((nr_v, (nr_r, nr_c)), shape=(3 * N, 3 * N), dtype=np.complex128)

    rr, cc, vv = [], [], []
    for i in range(Nr):
        inv_r = 1.0 / rc[i]
        for j in range(Nz):
            row = i * Nz + j
            if i + 1 < Nr:
                rr.append(row)
                cc.append(id_b(0, i + 1, j))
                vv.append(rf[i + 1] * inv_r * idr)
            rr.append(row)
            cc.append(id_b(0, i, j))
            vv.append(-rf[i] * inv_r * idr)
            rr.append(row)
            cc.append(id_b(1, i, j))
            vv.append(im * inv_r)
            if j + 1 < Nz:
                rr.append(row)
                cc.append(id_b(2, i, j + 1))
                vv.append(idz)
            rr.append(row)
            cc.append(id_b(2, i, j))
            vv.append(-idz)
    D_all = sp.csc_matrix((vv, (rr, cc)), shape=(N, 3 * N), dtype=np.complex128)

    keep = np.ones(3 * N, dtype=bool)
    for j in range(Nz):
        keep[id_b(0, 0, j)] = False
    for i in range(Nr):
        keep[id_b(2, i, 0)] = False
    ik = np.where(keep)[0]

    keep_e = np.ones(3 * N, dtype=bool)
    for i in range(Nr):
        keep_e[id_b(0, i, 0)] = False
        keep_e[id_b(1, i, 0)] = False
    for j in range(Nz):
        keep_e[id_b(1, 0, j)] = False
        keep_e[id_b(2, 0, j)] = False
    Dfull = D_all[:, ik].tocsc()
    L_d = (neg_curl @ C_eta).tocsc()[ik][:, ik]
    L_a = (neg_curl @ A_E).tocsc()[ik][:, ik]
    return L_d, L_a, Dfull, (D_all @ neg_curl)[:, keep_e]


def make_hpc_grid(Gam, nr=24, nz=24, r_ext_mult=1.6, z_ext_mult=1.6):
    R_ext = r_ext_mult
    Z_ext = z_ext_mult * 0.5 * Gam
    dr = R_ext / nr
    dz = 2.0 * Z_ext / nz
    rc = (np.arange(nr) + 0.5) * dr
    rf = np.arange(nr + 1) * dr
    zc = -Z_ext + (np.arange(nz) + 0.5) * dz
    zf = -Z_ext + np.arange(nz + 1) * dz
    return rc, rf, zc, zf, dr, dz


def make_aligned_grid(Gam_int, n_in, r_cells_out, z_cells_out):
    """Build uniform grid with dr = dz = 1 / n_in aligned on r = 1 and z = +-Gam_int/2."""
    dr = 1.0 / n_in
    dz = 1.0 / n_in
    nr = n_in + r_cells_out
    nz = Gam_int * n_in + 2 * z_cells_out
    Z_ext = 0.5 * nz * dz
    rc = (np.arange(nr) + 0.5) * dr
    rf = np.arange(nr + 1) * dr
    zc = -Z_ext + (np.arange(nz) + 0.5) * dz
    zf = -Z_ext + np.arange(nz + 1) * dz
    return rc, rf, zc, zf, dr, dz


def rkc2_amp(z, s):
    """Exact stability polynomial R_s(z) of solve.cpp's RKC2 integrator (eps = 2/13)."""
    eps = 2.0 / 13.0
    w0 = 1.0 + eps / (s * s)

    def T(k):
        if k == 0:
            return 1.0
        t0, t1 = 1.0, w0
        for _ in range(2, k + 1):
            t0, t1 = t1, 2.0 * w0 * t1 - t0
        return t1

    def Tp(k):
        if k == 0:
            return 0.0
        if k == 1:
            return 1.0
        t0, t1, d0, d1 = 1.0, w0, 0.0, 1.0
        for _ in range(2, k + 1):
            t0, t1, d0, d1 = t1, 2.0 * w0 * t1 - t0, d1, 2.0 * t1 + 2.0 * w0 * d1 - d0
        return d1

    def Tpp(k):
        if k < 2:
            return 0.0
        t0, t1, d0, d1, dd0, dd1 = 1.0, w0, 0.0, 1.0, 0.0, 0.0
        for _ in range(2, k + 1):
            t0, t1, d0, d1, dd0, dd1 = (
                t1,
                2.0 * w0 * t1 - t0,
                d1,
                2.0 * t1 + 2.0 * w0 * d1 - d0,
                dd1,
                4.0 * d1 + 2.0 * w0 * dd1 - dd0,
            )
        return dd1

    def bc(k):
        if k < 2:
            return Tpp(2) / (Tp(2) ** 2)
        return Tpp(k) / (Tp(k) ** 2)

    w1 = Tp(s) / Tpp(s)
    y0, y1, y2 = 1.0, 1.0 + bc(1) * w1 * z, 1.0
    b2, b1 = bc(0), bc(1)
    for j in range(2, s + 1):
        bj = bc(j)
        mu = 2.0 * w0 * bj / b1
        nu = -bj / b2
        mut = 2.0 * w1 * bj / b1
        gamt = -(1.0 - b1 * T(j - 1)) * mut
        yn = (1.0 - mu - nu) * y0 + mu * y1 + nu * y2 + mut * z * y1 + gamt * z
        y2, y1 = y1, yn
        b2, b1 = b1, bj
    return y1


def rkc2_params_solve_cpp(dr, dz, rc0, eta_ext, m, Rm, umax, t_total=0.63, dt_target=0.008):
    """Exact replica of estimate_rho_diff() and growth_rate() step selection in solve.cpp."""
    rho_in = 4.0 / (dr * dr) + 4.0 / (dz * dz) + 4.0 * (m * m) / (rc0 * rc0)
    rho_out = eta_ext * (4.0 / (dr * dr) + 4.0 / (dz * dz) + 4.0 * (m * m) / max(rc0 * rc0, 0.04))
    rho_est = max(rho_in, rho_out)
    rho_adv = abs(Rm) * umax * (1.0 / dr + 1.0 / dz + float(m) / max(rc0, dr))
    dt_adv = (0.45 / rho_adv) if rho_adv > 1e-12 else dt_target
    dt_use = min(dt_target, dt_adv)
    s = min(80, max(8, int(math.ceil(math.sqrt(rho_est * dt_use / 0.45)))))
    dt = min(dt_use, 0.45 * s * s / rho_est)
    nsteps = max(10, int(math.ceil(t_total / dt)))
    dt = t_total / nsteps
    return rho_est, s, dt, nsteps


def deterministic_v0(n):
    """Deterministic unit starting vector for ARPACK eigs (ensures byte-exact determinism)."""
    idx = np.arange(n, dtype=np.float64) + 1.0
    v = np.sin(1.23456789 * idx) + 0.5 * np.cos(0.7654321 * idx)
    return v / np.linalg.norm(v)


def leading_growth(L_d, L_a, Dfull, Rm, sigma=0.0, penalty=10.0, k=6):
    """Return (lambda, div_err) for rightmost solenoidal eigenvalue near sigma."""
    P = -penalty * (Dfull.conj().T @ Dfull)
    M = (L_d + Rm * L_a + P).tocsc()
    v0 = deterministic_v0(M.shape[0])
    vals, vecs = spla.eigs(M, k=k, sigma=sigma, which="LM", v0=v0, tol=1e-12)
    best = None
    for lam, vec in zip(vals, vecs.T):
        de = float(np.linalg.norm(Dfull @ vec, np.inf) / max(np.linalg.norm(vec, np.inf), 1e-30))
        if de < 1e-6 and (best is None or lam.real > best[0].real):
            best = (complex(lam), de)
    return best


def max_diff_eig(L_d):
    """Return spectral radius of diffusion matrix L_d deterministically."""
    v0 = deterministic_v0(L_d.shape[0])
    ev = spla.eigs(L_d, k=2, which="LM", v0=v0, tol=1e-12, return_eigenvectors=False)
    return float(max(abs(ev)))


def find_rm_crit(L_d, L_a, Dfull, lo, hi, sigma=0.0, iters=18):
    """Bisect for critical Rm_omega where leading solenoidal growth rate crosses 0."""
    bl = leading_growth(L_d, L_a, Dfull, lo, sigma=sigma)
    bh = leading_growth(L_d, L_a, Dfull, hi, sigma=sigma)
    if bl is None or bh is None or bl[0].real >= 0.0 or bh[0].real < 0.0:
        return None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        bm = leading_growth(L_d, L_a, Dfull, mid, sigma=sigma)
        if bm is None:
            return None
        if bm[0].real >= 0.0:
            hi = mid
            bh = bm
        else:
            lo = mid
    return 0.5 * (lo + hi), bh[0], bh[1]
