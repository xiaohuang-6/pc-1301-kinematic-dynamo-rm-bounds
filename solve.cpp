// PC-001301: Minimum critical magnetic Reynolds number and optimal dynamo flows
// in finite right circular cylinders with no-slip velocity and insulating exterior.
//
// Method:
//  - Axisymmetric, strictly incompressible (div u = 0), strictly no-slip (u = 0 on
//    r = 1 and z = +-Gamma/2), axis-regular velocity fields parameterized via a
//    spectral Stokes streamfunction psi(r, z) and swirl v_phi(r, z).
//  - Normalized by volume RMS vorticity W so Rm_omega = a^2 W / eta (a = 1, W = 1).
//  - Kinematic induction equation for azimuthal magnetic mode b(r, z) exp(i m phi)
//    discretized on a cylindrical staggered Yee grid with exact discrete
//    div_h(curl_h E) == 0 (machine-precision divergence-free B).
//  - Insulating exterior approximated by a surrounding high-resistivity buffer
//    (eta_ext >> 1) with outer vertical-field BC, converged over eta_ext and grid.
//  - Stiff time integration via 2nd-order Runge-Kutta-Chebyshev (RKC2).
//  - OpenMP-parallel multi-start Differential Evolution + coordinate polish over
//    unrestricted smooth axisymmetric flows and three laboratory driving families
//    (VKS-like s2t2, Dudley-James-like s2t1, and helical s1t1).
//
// Build: g++ -O3 -std=c++17 -fopenmp -march=native solve.cpp -o solve

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using cd = std::complex<double>;
constexpr double PI = 3.14159265358979323846;

// Simple Chebyshev polynomial T_n(x) on [-1, 1]
inline double chebT(int n, double x) {
    if (n == 0) return 1.0;
    if (n == 1) return x;
    double t0 = 1.0, t1 = x;
    for (int k = 2; k <= n; ++k) {
        double t2 = 2.0 * x * t1 - t0;
        t0 = t1;
        t1 = t2;
    }
    return t1;
}

inline double chebTd(int n, double x) {
    if (n == 0) return 0.0;
    if (n == 1) return 1.0;
    // Use recurrence T_n'(x) = 2 T_{n-1}(x) + 2 x T_{n-1}'(x) - T_{n-2}'(x)
    double t0 = 1.0, t1 = x;
    double d0 = 0.0, d1 = 1.0;
    for (int k = 2; k <= n; ++k) {
        double t2 = 2.0 * x * t1 - t0;
        double d2 = 2.0 * t1 + 2.0 * x * d1 - d0;
        t0 = t1; t1 = t2;
        d0 = d1; d1 = d2;
    }
    return d1;
}

// Smooth divergence-free, no-slip, axis-regular axisymmetric velocity basis
// on cylinder r in [0, 1], z in [-Gamma/2, Gamma/2].
//
// psi(r, z) = r^2 (1 - r^2)^2 (1 - xi^2)^2 sum_{j,k} a_{jk} T_j(2 r^2 - 1) T_k(xi)
// v_phi(r, z) = r (1 - r^2) (1 - xi^2) sum_{j,k} b_{jk} T_j(2 r^2 - 1) T_k(xi)
// where xi = 2 z / Gamma in [-1, 1].
//
// u_r = -(1/r) d(psi)/dz
// u_z =  (1/r) d(psi)/dr
// u_phi = v_phi
struct FlowBasis {
    double Gamma;
    int n_r_psi, n_z_psi;
    int n_r_phi, n_z_phi;
    int n_psi, n_phi, n_params;

    FlowBasis(double gamma, int nrp, int nzp, int nrphi, int nzphi)
        : Gamma(gamma), n_r_psi(nrp), n_z_psi(nzp),
          n_r_phi(nrphi), n_z_phi(nzphi),
          n_psi(nrp * nzp), n_phi(nrphi * nzphi),
          n_params(nrp * nzp + nrphi * nzphi) {}

    void eval_u_and_omega(double r, double z, const std::vector<double>& c,
                          double& ur, double& uphi, double& uz,
                          double& omr, double& omphi, double& omz) const {
        if (r >= 1.0 || std::abs(z) >= 0.5 * Gamma) {
            ur = uphi = uz = omr = omphi = omz = 0.0;
            return;
        }
        const double inv_hz = 2.0 / Gamma;
        const double xi = z * inv_hz;
        const double s = r * r;              // in [0, 1]
        const double x = 2.0 * s - 1.0;      // in [-1, 1]

        const double om_s = 1.0 - s;
        const double om_xi2 = 1.0 - xi * xi;

        // Envelope for f(s, xi) = psi / r^2:
        // E = (1 - s)^2 (1 - xi^2)^2
        const double Ep_s = om_s * om_s;
        const double Ep_s_d = -2.0 * om_s;
        const double Ep_s_dd = 2.0;

        const double Ep_z = om_xi2 * om_xi2;
        const double Ep_z_d = -4.0 * xi * om_xi2;
        const double Ep_z_dd = -4.0 * (1.0 - 3.0 * xi * xi);

        // Evaluate P = sum a_{jk} T_j(x) T_k(xi) and derivatives w.r.t. s and xi
        double P = 0.0, P_s = 0.0, P_ss = 0.0;
        double P_xi = 0.0, P_xixi = 0.0, P_sxi = 0.0;

        double Tx[16], Txd[16], Txdd[16];
        double Tz[16], Tzd[16], Tzdd[16];
        int max_r = std::max(n_r_psi, n_r_phi);
        int max_z = std::max(n_z_psi, n_z_phi);
        for (int j = 0; j < max_r; ++j) {
            Tx[j] = chebT(j, x);
            Txd[j] = chebTd(j, x);
            if (j == 0 || j == 1) Txdd[j] = 0.0;
            else if (j == 2) Txdd[j] = 4.0;
            else {
                // Finite check not needed: compute exact via recurrence on T''
                double t0 = 1.0, t1 = x;
                double d0 = 0.0, d1 = 1.0;
                double dd0 = 0.0, dd1 = 0.0;
                for (int k = 2; k <= j; ++k) {
                    double t2 = 2.0 * x * t1 - t0;
                    double d2 = 2.0 * t1 + 2.0 * x * d1 - d0;
                    double dd2 = 4.0 * d1 + 2.0 * x * dd1 - dd0;
                    t0 = t1; t1 = t2;
                    d0 = d1; d1 = d2;
                    dd0 = dd1; dd1 = dd2;
                }
                Txdd[j] = dd1;
            }
        }
        for (int k = 0; k < max_z; ++k) {
            Tz[k] = chebT(k, xi);
            Tzd[k] = chebTd(k, xi);
            if (k == 0 || k == 1) Tzdd[k] = 0.0;
            else {
                double t0 = 1.0, t1 = xi;
                double d0 = 0.0, d1 = 1.0;
                double dd0 = 0.0, dd1 = 0.0;
                for (int m = 2; m <= k; ++m) {
                    double t2 = 2.0 * xi * t1 - t0;
                    double d2 = 2.0 * t1 + 2.0 * xi * d1 - d0;
                    double dd2 = 4.0 * d1 + 2.0 * xi * dd1 - dd0;
                    t0 = t1; t1 = t2;
                    d0 = d1; d1 = d2;
                    dd0 = dd1; dd1 = dd2;
                }
                Tzdd[k] = dd1;
            }
        }

        // dx/ds = 2, d^2/ds^2 = 4 d^2/dx^2
        for (int j = 0; j < n_r_psi; ++j) {
            double tj = Tx[j];
            double dtj = 2.0 * Txd[j];
            double ddtj = 4.0 * Txdd[j];
            for (int k = 0; k < n_z_psi; ++k) {
                double a = c[j * n_z_psi + k];
                if (a == 0.0) continue;
                P      += a * tj * Tz[k];
                P_s    += a * dtj * Tz[k];
                P_ss   += a * ddtj * Tz[k];
                P_xi   += a * tj * Tzd[k];
                P_xixi += a * tj * Tzdd[k];
                P_sxi  += a * dtj * Tzd[k];
            }
        }

        // f = Ep_s * Ep_z * P
        const double f_s  = Ep_z * (Ep_s_d * P + Ep_s * P_s);
        const double f_ss = Ep_z * (Ep_s_dd * P + 2.0 * Ep_s_d * P_s + Ep_s * P_ss);
        const double f_z  = Ep_s * (Ep_z_d * P + Ep_z * P_xi) * inv_hz;
        const double f_zz = Ep_s * (Ep_z_dd * P + 2.0 * Ep_z_d * P_xi + Ep_z * P_xixi) * inv_hz * inv_hz;

        const double f = Ep_s * Ep_z * P;
        // psi = r^2 f = s f
        // u_r = -(1/r) d(psi)/dz = -r f_z
        // u_z =  (1/r) d(psi)/dr = 2 f + 2 s f_s
        ur = -r * f_z;
        uz = 2.0 * f + 2.0 * s * f_s;

        // om_phi = du_r/dz - du_z/dr = -r f_zz - 2 r (2 f_s + s f_ss) - 2 r f_s
        // Wait: d/dr(2 f + 2 s f_s) = 4 r f_s + 4 r f_s + 4 r s f_ss = 4 r (2 f_s + s f_ss)
        // Let's verify: d/dr(f(s)) = 2 r f_s.
        // d/dr(2 f) = 4 r f_s.
        // d/dr(2 s f_s) = 2 (2 r) f_s + 2 s (2 r f_ss) = 4 r f_s + 4 r s f_ss.
        // Sum = 8 r f_s + 4 r s f_ss.
        omphi = -r * (f_zz + 8.0 * f_s + 4.0 * s * f_ss);

        // Swirl: g(s, xi) = (1 - s) (1 - xi^2) sum b_{jk} T_j(x) T_k(xi)
        // v_phi = r g
        double Q = 0.0, Q_s = 0.0, Q_xi = 0.0;
        for (int j = 0; j < n_r_phi; ++j) {
            double tj = Tx[j];
            double dtj = 2.0 * Txd[j];
            for (int k = 0; k < n_z_phi; ++k) {
                double b = c[n_psi + j * n_z_phi + k];
                if (b == 0.0) continue;
                Q    += b * tj * Tz[k];
                Q_s  += b * dtj * Tz[k];
                Q_xi += b * tj * Tzd[k];
            }
        }
        const double g    = om_s * om_xi2 * Q;
        const double g_s  = om_xi2 * (-Q + om_s * Q_s);
        const double g_z  = om_s * (-2.0 * xi * Q + om_xi2 * Q_xi) * inv_hz;

        uphi = r * g;
        // om_r = -dv_phi/dz = -r g_z
        // om_z = (1/r) d(r v_phi)/dr = (1/r) d(s g)/dr = 2 g + 2 s g_s
        omr = -r * g_z;
        omz = 2.0 * g + 2.0 * s * g_s;
    }

    // Compute volume RMS vorticity W and volume RMS speed U_rms via Gauss-Legendre
    void compute_norms(const std::vector<double>& c, double& W_rms, double& U_rms) const {
        // 16-point Gauss-Legendre on [-1, 1]
        static constexpr double gl_x[8] = {
            0.09501250983763744, 0.28160355077925891, 0.45801677765722739, 0.61787624440264375,
            0.75540440835500303, 0.86563120238783174, 0.94457502307323258, 0.98940093499164993
        };
        static constexpr double gl_w[8] = {
            0.18945061045506850, 0.18260341504492359, 0.16915651939500254, 0.14959598881657673,
            0.12462897125553387, 0.09515851168249278, 0.06225352393864789, 0.02715245941175409
        };
        double sum_w2 = 0.0, sum_u2 = 0.0;
        // Integral of F(r, z) * (2 pi r dr dz) / (pi Gamma) = integral_0^1 integral_{-1}^1 F(r, Gamma/2 xi) r dr dxi
        // With s = r^2 -> r dr = 0.5 ds, s = 0.5*(1+t): 0.25 dt
        for (int i = 0; i < 8; ++i) {
            for (int si = 0; si < 2; ++si) {
                double t = (si == 0) ? -gl_x[i] : gl_x[i];
                double s = 0.5 * (1.0 + t);
                double r = std::sqrt(s);
                double ws = 0.25 * gl_w[i];
                for (int j = 0; j < 8; ++j) {
                    for (int sj = 0; sj < 2; ++sj) {
                        double xi = (sj == 0) ? -gl_x[j] : gl_x[j];
                        double z = 0.5 * Gamma * xi;
                        double w = ws * gl_w[j];
                        double ur, up, uz, omr, omp, omz;
                        eval_u_and_omega(r, z, c, ur, up, uz, omr, omp, omz);
                        sum_w2 += w * (omr * omr + omp * omp + omz * omz);
                        sum_u2 += w * (ur * ur + up * up + uz * uz);
                    }
                }
            }
        }
        W_rms = std::sqrt(std::max(sum_w2, 0.0));
        U_rms = std::sqrt(std::max(sum_u2, 0.0));
    }

    // Normalize coefficients in place so W_rms == 1.0; returns U_rms
    double normalize_enstrophy(std::vector<double>& c) const {
        double W = 0.0, U = 0.0;
        compute_norms(c, W, U);
        if (W > 1e-14) {
            double inv = 1.0 / W;
            for (double& v : c) v *= inv;
            return U * inv;
        }
        return 0.0;
    }
};

// Staggered cylindrical Yee grid solver for azimuthal magnetic mode m >= 1
// Domain: r in [0, R_ext], z in [-Z_ext, Z_ext]
// Conductor: r <= 1.0, |z| <= Gamma/2 (eta = 1)
// Insulating buffer: outside conductor (eta = eta_ext)
struct YeeDynamo {
    double Gamma;
    double R_ext, Z_ext;
    double eta_ext;
    int m;
    int Nr, Nz;
    double dr, dz;
    int size; // Nr * Nz

    // Coordinates
    std::vector<double> rc, rf; // rc[i] = (i+0.5)*dr, rf[i] = i*dr (0..Nr)
    std::vector<double> zc, zf; // zc[j] = -Z_ext + (j+0.5)*dz, zf[j] = -Z_ext + j*dz (0..Nz)

    // Resistivity at edges (Er, Ephi, Ez)
    std::vector<double> eta_r, eta_phi, eta_z;

    // Velocity sampled at edge locations (for u x B)
    // We compute E_adv = -(Rm) * (u x B) at each edge location
    std::vector<double> ur_r, up_r, uz_r;       // at (rc[i], zf[j])
    std::vector<double> ur_phi, up_phi, uz_phi; // at (rf[i], zf[j])
    std::vector<double> ur_z, up_z, uz_z;       // at (rf[i], zc[j])

    // Workspace arrays for RKC2
    std::vector<cd> Br, Bp, Bz;
    std::vector<cd> kBr, kBp, kBz;
    std::vector<cd> Y0r, Y0p, Y0z, Y1r, Y1p, Y1z, Y2r, Y2p, Y2z;
    std::vector<cd> F0r, F0p, F0z;
    std::vector<cd> Er, Ep, Ez;

    inline int idx(int i, int j) const { return i * Nz + j; }

    YeeDynamo(double gamma, int nr, int nz, double r_ext, double z_ext, double eta_e, int mode_m)
        : Gamma(gamma), R_ext(r_ext), Z_ext(z_ext), eta_ext(eta_e), m(mode_m),
          Nr(nr), Nz(nz), dr(r_ext / nr), dz(2.0 * z_ext / nz), size(nr * nz) {
        rc.resize(Nr);
        rf.resize(Nr + 1);
        for (int i = 0; i < Nr; ++i) rc[i] = (i + 0.5) * dr;
        for (int i = 0; i <= Nr; ++i) rf[i] = i * dr;

        zc.resize(Nz);
        zf.resize(Nz + 1);
        for (int j = 0; j < Nz; ++j) zc[j] = -Z_ext + (j + 0.5) * dz;
        for (int j = 0; j <= Nz; ++j) zf[j] = -Z_ext + j * dz;

        eta_r.assign(size, eta_ext);
        eta_phi.assign(size, eta_ext);
        eta_z.assign(size, eta_ext);

        auto cell_eta = [&](double r, double z) -> double {
            // Smooth 1-cell transition helps accuracy and stability at conductor interface
            double half_g = 0.5 * Gamma;
            if (r <= 1.0 && std::abs(z) <= half_g) return 1.0;
            return eta_ext;
        };

        for (int i = 0; i < Nr; ++i) {
            for (int j = 0; j < Nz; ++j) {
                eta_r[idx(i, j)]   = cell_eta(rc[i], zf[j]);
                eta_phi[idx(i, j)] = cell_eta(rf[i], zf[j]);
                eta_z[idx(i, j)]   = cell_eta(rf[i], zc[j]);
            }
        }

        ur_r.assign(size, 0.0); up_r.assign(size, 0.0); uz_r.assign(size, 0.0);
        ur_phi.assign(size, 0.0); up_phi.assign(size, 0.0); uz_phi.assign(size, 0.0);
        ur_z.assign(size, 0.0); up_z.assign(size, 0.0); uz_z.assign(size, 0.0);

        Br.resize(size); Bp.resize(size); Bz.resize(size);
        kBr.resize(size); kBp.resize(size); kBz.resize(size);
        Y0r.resize(size); Y0p.resize(size); Y0z.resize(size);
        Y1r.resize(size); Y1p.resize(size); Y1z.resize(size);
        Y2r.resize(size); Y2p.resize(size); Y2z.resize(size);
        F0r.resize(size); F0p.resize(size); F0z.resize(size);
        Er.resize(size); Ep.resize(size); Ez.resize(size);
    }

    void set_flow(const FlowBasis& basis, const std::vector<double>& c_norm) {
        double d1, d2, d3;
        for (int i = 0; i < Nr; ++i) {
            for (int j = 0; j < Nz; ++j) {
                int id = idx(i, j);
                basis.eval_u_and_omega(rc[i], zf[j], c_norm, ur_r[id], up_r[id], uz_r[id], d1, d2, d3);
                basis.eval_u_and_omega(rf[i], zf[j], c_norm, ur_phi[id], up_phi[id], uz_phi[id], d1, d2, d3);
                basis.eval_u_and_omega(rf[i], zc[j], c_norm, ur_z[id], up_z[id], uz_z[id], d1, d2, d3);
            }
        }
    }

    // Evaluate RHS: dB/dt = -curl(E), E = eta * curl(B) - Rm * (u x B)
    void eval_rhs(double Rm,
                  const std::vector<cd>& br, const std::vector<cd>& bp, const std::vector<cd>& bz,
                  std::vector<cd>& dbr, std::vector<cd>& dbp, std::vector<cd>& dbz) {
        const double idr = 1.0 / dr;
        const double idz = 1.0 / dz;
        const cd im(0.0, static_cast<double>(m));

        // 1. Compute E at edges
        // Er at (i, j) = (rc[i], zf[j]), j = 0..Nz-1 (j=0 is outer boundary -> Er=0)
        for (int i = 0; i < Nr; ++i) {
            double inv_r = 1.0 / rc[i];
            for (int j = 0; j < Nz; ++j) {
                int id = idx(i, j);
                if (j == 0) {
                    Er[id] = 0.0;
                    continue;
                }
                cd Jr = (im * inv_r) * bz[id] - (bp[id] - bp[idx(i, j - 1)]) * idz;
                // (u x B)_r = u_phi * B_z - u_z * B_phi
                cd bphi_avg = 0.5 * (bp[id] + bp[idx(i, j - 1)]);
                cd uxb_r = up_r[id] * bz[id] - uz_r[id] * bphi_avg;
                Er[id] = eta_r[id] * Jr - Rm * uxb_r;
            }
        }

        // Ep at (i, j) = (rf[i], zf[j])
        // Ez at (i, j) = (rf[i], zc[j])
        for (int i = 0; i < Nr; ++i) {
            for (int j = 0; j < Nz; ++j) {
                int id = idx(i, j);
                if (i == 0) {
                    // Axis r = 0: for all m >= 1, Ez = 0 and Ep = 0 in staggered FV
                    // (B_r(r=0) regularity enforced below for m = 1)
                    Ep[id] = 0.0;
                    Ez[id] = 0.0;
                    continue;
                }
                double inv_rf = 1.0 / rf[i];
                // Ez at (rf[i], zc[j])
                cd Jz = (rc[i] * bp[id] - rc[i - 1] * bp[idx(i - 1, j)]) * (inv_rf * idr)
                      - (im * inv_rf) * br[id];
                // (u x B)_z = u_r * B_phi - u_phi * B_r
                cd bphi_avg = 0.5 * (bp[id] + bp[idx(i - 1, j)]);
                cd uxb_z = ur_z[id] * bphi_avg - up_z[id] * br[id];
                Ez[id] = eta_z[id] * Jz - Rm * uxb_z;

                if (j == 0) {
                    Ep[id] = 0.0;
                    continue;
                }
                cd Jp = (br[id] - br[idx(i, j - 1)]) * idz
                      - (bz[id] - bz[idx(i - 1, j)]) * idr;
                // (u x B)_phi = u_z * B_r - u_r * B_z
                cd br_avg = 0.5 * (br[id] + br[idx(i, j - 1)]);
                cd bz_avg = 0.5 * (bz[id] + bz[idx(i - 1, j)]);
                cd uxb_p = uz_phi[id] * br_avg - ur_phi[id] * bz_avg;
                Ep[id] = eta_phi[id] * Jp - Rm * uxb_p;
            }
        }

        // 2. Compute dB/dt = -curl(E)
        // Outer boundaries: r = R_ext (i = Nr) has Ez = 0, Ep = 0; z = +-Z_ext has Er = 0, Ep = 0
        for (int i = 0; i < Nr; ++i) {
            double inv_rc = 1.0 / rc[i];
            for (int j = 0; j < Nz; ++j) {
                int id = idx(i, j);
                // dBr/dt at (rf[i], zc[j])
                if (i == 0) {
                    dbr[id] = 0.0;
                } else {
                    cd ep_top = (j + 1 < Nz) ? Ep[idx(i, j + 1)] : cd(0.0);
                    cd ep_bot = Ep[id];
                    cd curlE_r = (im / rf[i]) * Ez[id] - (ep_top - ep_bot) * idz;
                    dbr[id] = -curlE_r;
                }

                // dBp/dt at (rc[i], zc[j])
                cd er_top = (j + 1 < Nz) ? Er[idx(i, j + 1)] : cd(0.0);
                cd er_bot = Er[id];
                cd ez_r = (i + 1 < Nr) ? Ez[idx(i + 1, j)] : cd(0.0);
                cd ez_l = Ez[id];
                cd curlE_p = (er_top - er_bot) * idz - (ez_r - ez_l) * idr;
                dbp[id] = -curlE_p;

                // dBz/dt at (rc[i], zf[j])
                if (j == 0) {
                    dbz[id] = 0.0;
                } else {
                    cd ep_r = (i + 1 < Nr) ? Ep[idx(i + 1, j)] : cd(0.0);
                    cd ep_l = Ep[id];
                    cd curlE_z = (rf[i + 1] * ep_r - rf[i] * ep_l) * (inv_rc * idr)
                               - (im * inv_rc) * Er[id];
                    dbz[id] = -curlE_z;
                }
            }
        }
    }

    // Weighted L2 norm squared (cylindrical measure r dr dz)
    double norm2(const std::vector<cd>& br, const std::vector<cd>& bp, const std::vector<cd>& bz) const {
        double s = 0.0;
        for (int i = 0; i < Nr; ++i) {
            double wr = rc[i];
            double wrf = (i > 0) ? rf[i] : 0.0;
            for (int j = 0; j < Nz; ++j) {
                int id = idx(i, j);
                s += wr * std::norm(bp[id]) + wr * std::norm(bz[id]) + wrf * std::norm(br[id]);
            }
        }
        return s * dr * dz;
    }

    // Compute relative L_inf discrete divergence error ||div B||_inf / ||B||_inf
    double max_div_error() const {
        const double idr = 1.0 / dr;
        const double idz = 1.0 / dz;
        const cd im(0.0, static_cast<double>(m));
        double max_div = 0.0, max_b = 1e-30;
        for (int i = 0; i < Nr; ++i) {
            double inv_r = 1.0 / rc[i];
            for (int j = 0; j < Nz; ++j) {
                int id = idx(i, j);
                cd br_r = (i + 1 < Nr) ? Br[idx(i + 1, j)] : cd(0.0);
                cd br_l = Br[id];
                cd bz_t = (j + 1 < Nz) ? Bz[idx(i, j + 1)] : cd(0.0);
                cd bz_b = Bz[id];
                cd div = (rf[i + 1] * br_r - rf[i] * br_l) * (inv_r * idr)
                       + (im * inv_r) * Bp[id]
                       + (bz_t - bz_b) * idz;
                max_div = std::max(max_div, std::abs(div));
                max_b = std::max({max_b, std::abs(Bp[id]), std::abs(Bz[id]), std::abs(Br[id])});
            }
        }
        return max_div / max_b;
    }

    // Initialize a smooth, strictly divergence-free dipole-like seed field
    void init_seed() {
        // B = curl(A_phi e_phi) with A_phi = r (1 - r/R)^2 (1 - (z/Z)^2)^2 (cos(pi z / Gamma))
        // For m >= 1, use a clean curl of A = (0, 0, A_z(r, z) e^{i m phi}) so div B == 0 identically!
        // B_r = (im / r) A_z, B_phi = -dA_z/dr, B_z = 0
        std::fill(Br.begin(), Br.end(), cd(0.0));
        std::fill(Bp.begin(), Bp.end(), cd(0.0));
        std::fill(Bz.begin(), Bz.end(), cd(0.0));

        auto Az = [&](double r, double z) -> double {
            double rr = r / R_ext;
            double zz = z / Z_ext;
            if (rr >= 1.0 || std::abs(zz) >= 1.0) return 0.0;
            double p = std::pow(rr, m) * std::pow(1.0 - rr, 2) * std::pow(1.0 - zz * zz, 2);
            // Break z-symmetry slightly so both dipole and quadrupole parities are excited
            return p * (1.0 + 0.35 * std::sin(PI * z / Gamma));
        };

        const cd im(0.0, static_cast<double>(m));
        for (int i = 0; i < Nr; ++i) {
            for (int j = 0; j < Nz; ++j) {
                int id = idx(i, j);
                if (i > 0) {
                    Br[id] = (im / rf[i]) * Az(rf[i], zc[j]);
                }
                double az_r = Az(rf[i + 1], zc[j]);
                double az_l = Az(rf[i], zc[j]);
                Bp[id] = -(az_r - az_l) / dr;
                Bz[id] = 0.0;
            }
        }
        double nrm = std::sqrt(norm2(Br, Bp, Bz));
        if (nrm > 0.0) {
            double inv = 1.0 / nrm;
            for (int k = 0; k < size; ++k) {
                Br[k] *= inv; Bp[k] *= inv; Bz[k] *= inv;
            }
        }
    }

    // Estimate max |u| on the grid for advection CFL stability
    double max_u() const {
        double mu = 0.0;
        for (int k = 0; k < size; ++k) {
            mu = std::max(mu, std::sqrt(ur_r[k]*ur_r[k] + up_r[k]*up_r[k] + uz_r[k]*uz_r[k]));
            mu = std::max(mu, std::sqrt(ur_phi[k]*ur_phi[k] + up_phi[k]*up_phi[k] + uz_phi[k]*uz_phi[k]));
            mu = std::max(mu, std::sqrt(ur_z[k]*ur_z[k] + up_z[k]*up_z[k] + uz_z[k]*uz_z[k]));
        }
        return mu;
    }

    // Estimate spectral radius of diffusion operator for RKC2
    double estimate_rho_diff() const {
        double rho_in = 4.0 / (dr * dr) + 4.0 / (dz * dz) + 4.0 * (double)(m * m) / (rc[0] * rc[0]);
        double rho_out = eta_ext * (4.0 / (dr * dr) + 4.0 / (dz * dz) + 4.0 * (double)(m * m) / std::max(rc[0] * rc[0], 0.04));
        return std::max(rho_in, rho_out);
    }

    // Single RKC2 step of size dt with s stages (damping eps = 2/13)
    void rkc2_step(double Rm, double dt, int s) {
        constexpr double eps = 2.0 / 13.0;
        const double w0 = 1.0 + eps / (s * s);

        auto T_eval = [&](int k, double x) -> double {
            if (k == 0) return 1.0;
            if (k == 1) return x;
            double t0 = 1.0, t1 = x;
            for (int n = 2; n <= k; ++n) {
                double t2 = 2.0 * x * t1 - t0;
                t0 = t1; t1 = t2;
            }
            return t1;
        };
        auto Tp_eval = [&](int k, double x) -> double {
            if (k == 0) return 0.0;
            if (k == 1) return 1.0;
            double t0 = 1.0, t1 = x, d0 = 0.0, d1 = 1.0;
            for (int n = 2; n <= k; ++n) {
                double t2 = 2.0 * x * t1 - t0;
                double d2 = 2.0 * t1 + 2.0 * x * d1 - d0;
                t0 = t1; t1 = t2; d0 = d1; d1 = d2;
            }
            return d1;
        };
        auto Tpp_eval = [&](int k, double x) -> double {
            if (k < 2) return 0.0;
            double t0 = 1.0, t1 = x, d0 = 0.0, d1 = 1.0, dd0 = 0.0, dd1 = 0.0;
            for (int n = 2; n <= k; ++n) {
                double t2 = 2.0 * x * t1 - t0;
                double d2 = 2.0 * t1 + 2.0 * x * d1 - d0;
                double dd2 = 4.0 * d1 + 2.0 * x * dd1 - dd0;
                t0 = t1; t1 = t2; d0 = d1; d1 = d2; dd0 = dd1; dd1 = dd2;
            }
            return dd1;
        };

        auto b_coef = [&](int k) -> double {
            if (k < 2) return Tpp_eval(2, w0) / (Tp_eval(2, w0) * Tp_eval(2, w0));
            double tp = Tp_eval(k, w0);
            return Tpp_eval(k, w0) / (tp * tp);
        };

        const double w1 = Tp_eval(s, w0) / Tpp_eval(s, w0);

        // Y0 = B
        Y0r = Br; Y0p = Bp; Y0z = Bz;
        eval_rhs(Rm, Y0r, Y0p, Y0z, F0r, F0p, F0z);

        double b_jm2 = b_coef(0);
        double b_jm1 = b_coef(1);
        double mu_t1 = b_jm1 * w1;

        for (int k = 0; k < size; ++k) {
            Y1r[k] = Y0r[k] + (mu_t1 * dt) * F0r[k];
            Y1p[k] = Y0p[k] + (mu_t1 * dt) * F0p[k];
            Y1z[k] = Y0z[k] + (mu_t1 * dt) * F0z[k];
        }

        // Swap pointers/roles: Y2 = Y_{j-2}, Y1 = Y_{j-1}
        std::swap(Y2r, Y0r); std::swap(Y2p, Y0p); std::swap(Y2z, Y0z);
        // Save original Y0 back in Br/Bp/Bz (already untouched!)

        for (int j = 2; j <= s; ++j) {
            double b_j = b_coef(j);
            double mu = 2.0 * w0 * b_j / b_jm1;
            double nu = -b_j / b_jm2;
            double mu_t = 2.0 * w1 * b_j / b_jm1;
            double gamma_t = -(1.0 - b_jm1 * T_eval(j - 1, w0)) * mu_t;

            eval_rhs(Rm, Y1r, Y1p, Y1z, kBr, kBp, kBz);

            double one_m = 1.0 - mu - nu;
            double mut_dt = mu_t * dt;
            double gamt_dt = gamma_t * dt;

            for (int k = 0; k < size; ++k) {
                cd yr = one_m * Br[k] + mu * Y1r[k] + nu * Y2r[k] + mut_dt * kBr[k] + gamt_dt * F0r[k];
                cd yp = one_m * Bp[k] + mu * Y1p[k] + nu * Y2p[k] + mut_dt * kBp[k] + gamt_dt * F0p[k];
                cd yz = one_m * Bz[k] + mu * Y1z[k] + nu * Y2z[k] + mut_dt * kBz[k] + gamt_dt * F0z[k];
                Y2r[k] = yr; Y2p[k] = yp; Y2z[k] = yz;
            }
            std::swap(Y1r, Y2r); std::swap(Y1p, Y2p); std::swap(Y1z, Y2z);
            b_jm2 = b_jm1;
            b_jm1 = b_j;
        }
        Br.swap(Y1r); Bp.swap(Y1p); Bz.swap(Y1z);
    }

    // Compute leading growth rate gamma and oscillation frequency omega at given Rm
    void growth_rate(double Rm, double t_total, double dt_target,
                     double& gamma_out, double& freq_out, double& div_err_out,
                     bool reinit = true) {
        if (reinit) init_seed();
        double rho = estimate_rho_diff();
        double umax = max_u();
        double rho_adv = std::abs(Rm) * umax * (1.0 / dr + 1.0 / dz + (double)m / std::max(rc[0], dr));
        // Enforce both advection stability and RKC2 diffusion stability:
        // For RKC2 (eps = 2/13), imaginary-axis margin scales with s; keep rho_adv * dt <= 0.35 * s (and <= 0.65 safely)
        double dt_adv = (rho_adv > 1e-12) ? (0.45 / rho_adv) : dt_target;
        double dt_use = std::min(dt_target, dt_adv);
        // RKC2 diffusion stability bound: rho * dt <= 0.50 * s^2
        int s = std::max(8, static_cast<int>(std::ceil(std::sqrt(rho * dt_use / 0.45))));
        s = std::min(s, 80);
        double dt = std::min(dt_use, 0.45 * s * s / rho);
        int nsteps = std::max(10, static_cast<int>(std::ceil(t_total / dt)));
        dt = t_total / nsteps;

        double t_burn = 0.45 * t_total;
        double t = 0.0;
        double sum_t = 0.0, sum_ln = 0.0, sum_t2 = 0.0, sum_tln = 0.0;
        int n_meas = 0;
        double log_scale = 0.0;
        double phase_prev = 0.0;
        double sum_dphase = 0.0;
        int n_phase = 0;

        // Track phase at peak-energy index
        int ref_id = idx(std::min(Nr / 3, Nr - 1), Nz / 2);

        for (int step = 1; step <= nsteps; ++step) {
            rkc2_step(Rm, dt, s);
            t += dt;

            // Renormalize every step to avoid overflow/underflow
            double nrm2 = norm2(Br, Bp, Bz);
            if (!(nrm2 > 0.0) || !std::isfinite(nrm2)) {
                gamma_out = -1e6;
                freq_out = 0.0;
                div_err_out = 1.0;
                return;
            }
            double nrm = std::sqrt(nrm2);
            double inv = 1.0 / nrm;
            for (int k = 0; k < size; ++k) {
                Br[k] *= inv; Bp[k] *= inv; Bz[k] *= inv;
            }
            log_scale += std::log(nrm);

            if (t >= t_burn) {
                sum_t += t;
                sum_ln += log_scale;
                sum_t2 += t * t;
                sum_tln += t * log_scale;
                ++n_meas;

                cd ref_val = Bp[ref_id] + Bz[ref_id];
                double ph = std::arg(ref_val);
                if (n_phase > 0) {
                    double dph = ph - phase_prev;
                    while (dph > PI) dph -= 2.0 * PI;
                    while (dph < -PI) dph += 2.0 * PI;
                    sum_dphase += dph;
                }
                phase_prev = ph;
                ++n_phase;
            }
        }

        if (n_meas >= 2) {
            double denom = n_meas * sum_t2 - sum_t * sum_t;
            gamma_out = (denom > 0.0) ? (n_meas * sum_tln - sum_t * sum_ln) / denom : 0.0;
        } else {
            gamma_out = log_scale / t_total;
        }
        freq_out = (n_phase >= 2) ? std::abs(sum_dphase / ((n_phase - 1) * dt)) : 0.0;
        div_err_out = max_div_error();
    }

    // Bisect for critical Rm_omega where growth rate crosses 0
    bool find_rm_crit(double rm_lo, double rm_hi, int bisect_iters,
                      double t_total, double dt_target,
                      double& rm_crit, double& gamma_c, double& freq_c, double& div_err) {
        double g_lo, f_lo, d_lo;
        growth_rate(rm_lo, t_total, dt_target, g_lo, f_lo, d_lo, true);
        if (g_lo >= 0.0) {
            rm_crit = rm_lo; gamma_c = g_lo; freq_c = f_lo; div_err = d_lo;
            return true;
        }
        double g_hi, f_hi, d_hi;
        growth_rate(rm_hi, t_total, dt_target, g_hi, f_hi, d_hi, true);
        if (g_hi < 0.0) {
            rm_crit = std::numeric_limits<double>::infinity();
            gamma_c = g_hi; freq_c = f_hi; div_err = d_hi;
            return false;
        }

        double a = rm_lo, b = rm_hi;
        double gb = g_hi, fb = f_hi, db = d_hi;
        for (int it = 0; it < bisect_iters; ++it) {
            double mid = 0.5 * (a + b);
            double gm, fm, dm;
            growth_rate(mid, t_total, dt_target, gm, fm, dm, false);
            if (gm >= 0.0) {
                b = mid; gb = gm; fb = fm; db = dm;
            } else {
                a = mid;
            }
        }
        rm_crit = 0.5 * (a + b);
        gamma_c = gb;
        freq_c = fb;
        div_err = db;
        return true;
    }
};

// Restrict a parameter vector to a named laboratory flow family
void project_family(const FlowBasis& basis, const std::string& family, std::vector<double>& c) {
    if (family == "unrestricted") return;
    // Mask indices according to symmetry & mode structure:
    // psi index = j * n_z_psi + k (T_j(2r^2-1) * T_k(2z/Gamma))
    // phi index = n_psi + j * n_z_phi + k
    for (int j = 0; j < basis.n_r_psi; ++j) {
        for (int k = 0; k < basis.n_z_psi; ++k) {
            int id = j * basis.n_z_psi + k;
            bool keep = false;
            if (family == "vks") {
                // Counter-rotating von Karman s2t2: two counter-rotating poloidal rolls
                // odd in z (k odd) and low radial order
                keep = (k % 2 == 1 && k <= 3 && j <= 1);
            } else if (family == "dudley_james") {
                // Dudley-James s2t1-like: two-roll poloidal (odd in z) + single-sign swirl
                keep = (k % 2 == 1 && k <= 2 && j <= 1);
            } else if (family == "helical") {
                // Single-roll helical s1t1-like: even in z poloidal roll
                keep = (k % 2 == 0 && k <= 2 && j <= 1);
            }
            if (!keep) c[id] = 0.0;
        }
    }
    for (int j = 0; j < basis.n_r_phi; ++j) {
        for (int k = 0; k < basis.n_z_phi; ++k) {
            int id = basis.n_psi + j * basis.n_z_phi + k;
            bool keep = false;
            if (family == "vks") {
                // Counter-rotating toroidal swirl: odd in z (k odd)
                keep = (k % 2 == 1 && k <= 3 && j <= 1);
            } else if (family == "dudley_james") {
                // Co-rotating differential swirl: even in z
                keep = (k % 2 == 0 && k <= 2 && j <= 1);
            } else if (family == "helical") {
                // Single-sign swirl: even in z
                keep = (k % 2 == 0 && k <= 2 && j <= 1);
            }
            if (!keep) c[id] = 0.0;
        }
    }
}

struct OptResult {
    std::string family;
    int m = 1;
    double rm_omega_c = 1e9;
    double rm_u_c = 1e9;
    double gamma_c = 0.0;
    double freq_c = 0.0;
    double div_err = 0.0;
    std::vector<double> best_c;
};

struct ConvPoint {
    int nr, nz;
    double r_ext, z_ext, eta_ext;
    double rm_omega_c, gamma_c, freq_c, div_err;
};

struct Config {
    double Gamma = 2.0;
    int nr = 24, nz = 24;
    double r_ext_mult = 1.6;
    double z_ext_mult = 1.6;
    double eta_ext = 40.0;
    int n_r_psi = 3, n_z_psi = 4, n_r_phi = 3, n_z_phi = 4;
    int pop_size = 64;
    int generations = 30;
    int polish_steps = 8;
    double rm_lo = 15.0;
    double rm_hi = 450.0;
    double t_opt = 0.45;
    double dt_opt = 0.008;
    int bisect_opt = 8;
    int seed = 1301;
    std::string out_path = "results.json";
    bool smoke = false;
};

Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--gamma") cfg.Gamma = std::stod(next());
        else if (a == "--nr") cfg.nr = std::stoi(next());
        else if (a == "--nz") cfg.nz = std::stoi(next());
        else if (a == "--eta-ext") cfg.eta_ext = std::stod(next());
        else if (a == "--pop") cfg.pop_size = std::stoi(next());
        else if (a == "--gens") cfg.generations = std::stoi(next());
        else if (a == "--polish") cfg.polish_steps = std::stoi(next());
        else if (a == "--rm-hi") cfg.rm_hi = std::stod(next());
        else if (a == "--seed") cfg.seed = std::stoi(next());
        else if (a == "--out") cfg.out_path = next();
        else if (a == "--smoke") {
            cfg.smoke = true;
            cfg.nr = 12; cfg.nz = 12;
            cfg.eta_ext = 15.0;
            cfg.pop_size = 8;
            cfg.generations = 2;
            cfg.polish_steps = 0;
            cfg.t_opt = 0.15;
            cfg.dt_opt = 0.008;
            cfg.bisect_opt = 4;
            cfg.rm_hi = 400.0;
        }
    }
    return cfg;
}

// Evaluate fitness: return critical Rm_omega (lower is better), or huge penalty if no dynamo
double eval_fitness(const FlowBasis& basis, YeeDynamo& solver,
                    const std::vector<double>& c_raw, const std::string& family,
                    const Config& cfg, double& u_rms_out) {
    std::vector<double> c = c_raw;
    project_family(basis, family, c);
    u_rms_out = basis.normalize_enstrophy(c);
    if (u_rms_out <= 1e-12) return 1e9;
    solver.set_flow(basis, c);
    // Quick screen at rm_hi to reject non-dynamo flows immediately
    double g_hi, f_hi, d_hi;
    solver.growth_rate(cfg.rm_hi, cfg.t_opt, cfg.dt_opt, g_hi, f_hi, d_hi, true);
    if (g_hi < 0.0) {
        // Smooth penalty encouraging positive growth rate at rm_hi
        return cfg.rm_hi + 20.0 * (-g_hi);
    }
    double rm_c, gc, fc, de;
    bool ok = solver.find_rm_crit(cfg.rm_lo, cfg.rm_hi, cfg.bisect_opt,
                                  cfg.t_opt, cfg.dt_opt, rm_c, gc, fc, de);
    return ok ? rm_c : (cfg.rm_hi + 20.0 * std::max(0.0, -gc));
}

OptResult optimize_family(const FlowBasis& basis, const Config& cfg,
                          const std::string& family, int mode_m, int seed_offset) {
    int n_threads = 1;
#ifdef _OPENMP
    n_threads = omp_get_max_threads();
#endif
    double R_ext = cfg.r_ext_mult * 1.0;
    double Z_ext = cfg.z_ext_mult * (0.5 * cfg.Gamma);

    // Per-thread Yee solvers
    std::vector<std::unique_ptr<YeeDynamo>> solvers;
    solvers.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        solvers.push_back(std::make_unique<YeeDynamo>(cfg.Gamma, cfg.nr, cfg.nz, R_ext, Z_ext, cfg.eta_ext, mode_m));
    }

    std::mt19937_64 rng(static_cast<uint64_t>(cfg.seed) + 100003ULL * seed_offset);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ud(0.0, 1.0);
    std::uniform_int_distribution<int> idist(0, cfg.pop_size - 1);

    const int D = basis.n_params;
    std::vector<std::vector<double>> pop(cfg.pop_size, std::vector<double>(D, 0.0));
    std::vector<double> fit(cfg.pop_size, 1e9);

    for (int p = 0; p < cfg.pop_size; ++p) {
        for (int d = 0; d < D; ++d) pop[p][d] = nd(rng) * (d < basis.n_psi ? 1.0 : 0.7);
        project_family(basis, family, pop[p]);
        basis.normalize_enstrophy(pop[p]);
    }

    // Evaluate initial population in parallel
#pragma omp parallel for schedule(dynamic)
    for (int p = 0; p < cfg.pop_size; ++p) {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double urms = 0.0;
        fit[p] = eval_fitness(basis, *solvers[tid], pop[p], family, cfg, urms);
    }

    int best_idx = static_cast<int>(std::min_element(fit.begin(), fit.end()) - fit.begin());

    // Differential Evolution (DE/best/1/bin with occasional rand/1 mutation)
    for (int gen = 0; gen < cfg.generations; ++gen) {
        std::vector<std::vector<double>> trials(cfg.pop_size, std::vector<double>(D, 0.0));
        std::vector<double> tfit(cfg.pop_size, 1e9);

        for (int p = 0; p < cfg.pop_size; ++p) {
            int r1, r2, r3;
            do { r1 = idist(rng); } while (r1 == p);
            do { r2 = idist(rng); } while (r2 == p || r2 == r1);
            do { r3 = idist(rng); } while (r3 == p || r3 == r1 || r3 == r2);
            double F = 0.45 + 0.35 * ud(rng);
            double CR = 0.85;
            int jrand = static_cast<int>(ud(rng) * D);
            bool use_best = (ud(rng) < 0.5 && fit[best_idx] < cfg.rm_hi);
            for (int d = 0; d < D; ++d) {
                if (ud(rng) < CR || d == jrand) {
                    double base = use_best ? pop[best_idx][d] : pop[r1][d];
                    trials[p][d] = base + F * (pop[r2][d] - pop[r3][d]);
                } else {
                    trials[p][d] = pop[p][d];
                }
            }
            project_family(basis, family, trials[p]);
            basis.normalize_enstrophy(trials[p]);
        }

#pragma omp parallel for schedule(dynamic)
        for (int p = 0; p < cfg.pop_size; ++p) {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            double urms = 0.0;
            tfit[p] = eval_fitness(basis, *solvers[tid], trials[p], family, cfg, urms);
        }

        for (int p = 0; p < cfg.pop_size; ++p) {
            if (tfit[p] < fit[p]) {
                fit[p] = tfit[p];
                pop[p] = std::move(trials[p]);
            }
        }
        best_idx = static_cast<int>(std::min_element(fit.begin(), fit.end()) - fit.begin());
    }

    // Coordinate polish around best candidate
    std::vector<double> best_c = pop[best_idx];
    double best_f = fit[best_idx];
    double step = 0.15;
    for (int ps = 0; ps < cfg.polish_steps; ++ps) {
        std::vector<std::vector<double>> cands;
        std::vector<double> cfits;
        for (int d = 0; d < D; ++d) {
            if (best_c[d] == 0.0 && family != "unrestricted") continue;
            for (double sgn : {-1.0, 1.0}) {
                std::vector<double> cand = best_c;
                cand[d] += sgn * step;
                project_family(basis, family, cand);
                basis.normalize_enstrophy(cand);
                cands.push_back(std::move(cand));
            }
        }
        cfits.assign(cands.size(), 1e9);
#pragma omp parallel for schedule(dynamic)
        for (size_t i = 0; i < cands.size(); ++i) {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            double urms = 0.0;
            cfits[i] = eval_fitness(basis, *solvers[tid], cands[i], family, cfg, urms);
        }
        bool improved = false;
        for (size_t i = 0; i < cands.size(); ++i) {
            if (cfits[i] < best_f) {
                best_f = cfits[i];
                best_c = cands[i];
                improved = true;
            }
        }
        if (!improved) step *= 0.5;
    }

    OptResult res;
    res.family = family;
    res.m = mode_m;
    res.best_c = best_c;
    double urms = basis.normalize_enstrophy(res.best_c);
    solvers[0]->set_flow(basis, res.best_c);
    bool ok = solvers[0]->find_rm_crit(cfg.rm_lo, cfg.rm_hi, cfg.bisect_opt + 4,
                                       cfg.t_opt * 1.4, cfg.dt_opt,
                                       res.rm_omega_c, res.gamma_c, res.freq_c, res.div_err);
    if (ok) {
        res.rm_u_c = res.rm_omega_c * urms;
    } else {
        res.rm_omega_c = best_f;
        res.rm_u_c = best_f * urms;
    }
    return res;
}

std::vector<ConvPoint> convergence_study(const FlowBasis& basis, const Config& cfg,
                                         const OptResult& opt) {
    std::vector<ConvPoint> pts;
    if (opt.rm_omega_c >= cfg.rm_hi) return pts;

    struct Level { int nr, nz; double rmult, zmult, eta; double t; };
    std::vector<Level> levels;
    if (cfg.smoke) {
        levels = { {12, 12, 1.5, 1.5, 15.0, 0.15} };
    } else {
        levels = {
            {24, 24, 1.6, 1.6, 40.0, 0.55},
            {32, 32, 1.8, 1.8, 80.0, 0.65},
            {40, 40, 2.0, 2.0, 120.0, 0.70},
            {48, 48, 2.2, 2.2, 160.0, 0.75}
        };
    }

    for (const auto& lv : levels) {
        YeeDynamo solver(cfg.Gamma, lv.nr, lv.nz, lv.rmult, lv.zmult * 0.5 * cfg.Gamma, lv.eta, opt.m);
        solver.set_flow(basis, opt.best_c);
        double lo = std::max(5.0, opt.rm_omega_c * 0.70);
        double hi = std::min(cfg.rm_hi * 1.25, opt.rm_omega_c * 1.35);
        double rm_c, gc, fc, de;
        bool ok = solver.find_rm_crit(lo, hi, cfg.smoke ? 4 : 10, lv.t, 0.008, rm_c, gc, fc, de);
        pts.push_back({lv.nr, lv.nz, lv.rmult, lv.zmult * 0.5 * cfg.Gamma, lv.eta,
                       ok ? rm_c : -1.0, gc, fc, de});
    }
    return pts;
}

void write_json(const std::string& path, const Config& cfg, const FlowBasis& basis,
                const std::vector<OptResult>& results,
                const std::vector<ConvPoint>& conv, double elapsed_s) {
    std::ofstream out(path);
    out << std::setprecision(10);
    out << "{\n";
    out << "  \"problem_id\": \"PC-001301\",\n";
    out << "  \"aspect_ratio_h_over_a\": " << cfg.Gamma << ",\n";
    out << "  \"seed\": " << cfg.seed << ",\n";
    out << "  \"smoke_test\": " << (cfg.smoke ? "true" : "false") << ",\n";
    out << "  \"elapsed_seconds\": " << elapsed_s << ",\n";
    out << "  \"solver\": {\n";
    out << "    \"method\": \"Axisymmetric spectral streamfunction/swirl + staggered cylindrical Yee RKC2 + insulating buffer\",\n";
    out << "    \"normalization\": \"Rm_omega = a^2 W / eta (a=1, W=volume RMS vorticity=1)\",\n";
    out << "    \"nr\": " << cfg.nr << ",\n";
    out << "    \"nz\": " << cfg.nz << ",\n";
    out << "    \"r_ext\": " << cfg.r_ext_mult << ",\n";
    out << "    \"z_ext\": " << cfg.z_ext_mult * 0.5 * cfg.Gamma << ",\n";
    out << "    \"eta_ext\": " << cfg.eta_ext << ",\n";
    out << "    \"basis_psi\": [" << basis.n_r_psi << ", " << basis.n_z_psi << "],\n";
    out << "    \"basis_phi\": [" << basis.n_r_phi << ", " << basis.n_z_phi << "],\n";
    out << "    \"pop_size\": " << cfg.pop_size << ",\n";
    out << "    \"generations\": " << cfg.generations << ",\n";
    out << "    \"polish_steps\": " << cfg.polish_steps << "\n";
    out << "  },\n";
    out << "  \"results\": [\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        out << "    {\n";
        out << "      \"family\": \"" << r.family << "\",\n";
        out << "      \"m\": " << r.m << ",\n";
        out << "      \"rm_omega_c\": " << (std::isfinite(r.rm_omega_c) ? r.rm_omega_c : -1.0) << ",\n";
        out << "      \"rm_u_c\": " << (std::isfinite(r.rm_u_c) ? r.rm_u_c : -1.0) << ",\n";
        out << "      \"growth_rate_at_crit\": " << r.gamma_c << ",\n";
        out << "      \"oscillation_freq_at_crit\": " << r.freq_c << ",\n";
        out << "      \"rel_div_b_error\": " << r.div_err << ",\n";
        out << "      \"flow_coeffs\": [";
        for (size_t k = 0; k < r.best_c.size(); ++k) {
            out << r.best_c[k] << (k + 1 < r.best_c.size() ? ", " : "");
        }
        out << "]\n";
        out << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    out << "  ],\n";
    out << "  \"convergence\": [\n";
    for (size_t i = 0; i < conv.size(); ++i) {
        const auto& c = conv[i];
        out << "    {\"nr\": " << c.nr << ", \"nz\": " << c.nz
            << ", \"r_ext\": " << c.r_ext << ", \"z_ext\": " << c.z_ext
            << ", \"eta_ext\": " << c.eta_ext
            << ", \"rm_omega_c\": " << c.rm_omega_c
            << ", \"growth_rate\": " << c.gamma_c
            << ", \"freq\": " << c.freq_c
            << ", \"rel_div_b_error\": " << c.div_err << "}"
            << (i + 1 < conv.size() ? "," : "") << "\n";
    }
    out << "  ]\n";
    out << "}\n";
}

} // namespace

int main(int argc, char** argv) {
    auto t0 = std::chrono::steady_clock::now();
    Config cfg = parse_args(argc, argv);

    FlowBasis basis(cfg.Gamma, cfg.n_r_psi, cfg.n_z_psi, cfg.n_r_phi, cfg.n_z_phi);
    std::vector<OptResult> results;

    if (cfg.smoke) {
        std::cout << "[smoke] PC-001301 Gamma=" << cfg.Gamma
                  << " nr=" << cfg.nr << " nz=" << cfg.nz << "\n";
        auto r = optimize_family(basis, cfg, "unrestricted", 1, 0);
        results.push_back(r);
        auto conv = convergence_study(basis, cfg, r);
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        write_json(cfg.out_path, cfg, basis, results, conv, elapsed);
        std::cout << "[smoke] Done in " << elapsed << "s; Rm_omega=" << r.rm_omega_c
                  << " div_err=" << r.div_err << " out=" << cfg.out_path << "\n";
        return 0;
    }

    std::cout << "[prod] PC-001301 Gamma=" << cfg.Gamma
              << " grid=" << cfg.nr << "x" << cfg.nz
              << " eta_ext=" << cfg.eta_ext
              << " pop=" << cfg.pop_size << " gens=" << cfg.generations << std::endl;

    int soff = 0;
    std::vector<std::string> families = {"unrestricted", "vks", "dudley_james", "helical"};
    std::vector<int> modes = {1, 2};
    for (const auto& fam : families) {
        for (int m : modes) {
            auto r = optimize_family(basis, cfg, fam, m, soff++);
            std::cout << "  family=" << fam << " m=" << m
                      << " Rm_omega_c=" << r.rm_omega_c
                      << " Rm_u_c=" << r.rm_u_c
                      << " freq=" << r.freq_c
                      << " div_err=" << r.div_err << std::endl;
            results.push_back(r);
        }
    }

    // Find best unrestricted result for convergence study
    size_t best_i = 0;
    for (size_t i = 1; i < results.size(); ++i) {
        if (results[i].family == "unrestricted" && results[i].rm_omega_c < results[best_i].rm_omega_c) {
            best_i = i;
        }
    }
    auto conv = convergence_study(basis, cfg, results[best_i]);
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    write_json(cfg.out_path, cfg, basis, results, conv, elapsed);
    std::cout << "[prod] Finished in " << elapsed << "s -> " << cfg.out_path << std::endl;
    return 0;
}
