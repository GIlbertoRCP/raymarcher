// Observation model (Phase 4, step 6): from the per-sample model sky to data.
//
//   model sky samples (xi, w, I, dI, ring flow, edge points)
//     -> LinearSamples: per-sample weights for every Jacobian column
//     -> linear observables: Gaussian-beam pixels, complex visibilities
//     -> nonlinear data products: amplitudes, closure phases, log closure amplitudes
//
// Header-only and CPU-only, so tests/test_main.cpp exercises it without a GPU; the GPU visibility sum
// (kernels/tracer.cu, visibility_kernel) computes the same thing as visibilities_cpu.
//
// Conventions (labelled; step 10 must map them onto the data's):
// - Sky coordinates X = (east, north) offsets in micro-arcseconds; V(u, v) = sum I exp(-2 pi i (u X + v Y)), u along east,
//   v along north, in wavelengths (Thompson, Moran & Swenson 2017, ch. 4).
// - X = theta_g R(PA) xi, R the counter-clockwise rotation from +east toward +north. PA here is NOT the astronomical
//   position angle (east of north).
// - Flux: the sample sum S w I with S = A theta_g^2 is in Jy when A I is in Jy per uas^2.
// - Baseline (i, j) has u = (r_j - r_i) projected, in wavelengths; V_ji = conj(V_ij).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace obs {

constexpr double PI = 3.14159265358979323846;
constexpr double UAS = PI / (180.0 * 3600e6);  // radians per micro-arcsecond
constexpr double C_LIGHT = 299792458.0;
using cplx = std::complex<double>;

struct Geometry {
  double theta_g;  // uas per M
  double pa;       // rad (see the convention above)
  double A;        // flux scale
};

/**
 * Weights for linear observables y_k = sum_s [c_sk K(X_s) + b_sk . grad K(X_s)], column k = 0 the value, 1 .. P the
 * traced directions, P + 1 theta_g, P + 2 the PA (the flux scale A is y_0 / A). Edge points are samples whose value,
 * theta_g and PA weights are zero.
 */
struct LinearSamples {
  int P = 0;
  std::vector<double> X;   // 2 per sample, uas
  std::vector<double> cb;  // 3 cols() per sample: (c, bx, by) per column
  int cols() const { return P + 3; }
  size_t size() const { return X.size() / 2; }
};

/**
 * From the model sky: xi (M, 2 per sample), w (M^2), I, dI (P per sample: the total derivative along the moving sample
 * when flow is given, else the plain derivative), flow (3 P per sample: V_x, V_y per direction, then div V; may be
 * empty), edge points (2 per point, M) with coefficients (P per point, already relative to the moving samples).
 * Samples with I = 0 and dI = 0 are dropped. With S = A theta_g^2, X = theta_g R xi (R' = dR/dPA):
 *   value      c = S w I
 *   traced d   c = S w (dI_d + I div V_d),  b = S w I theta_g R V_d;  edge point c = S coef_d
 *   theta_g    c = S w I 2 / theta_g,       b = S w I R xi
 *   PA                                      b = S w I theta_g R' xi
 */
inline LinearSamples linear_samples(const Geometry& g, int P, const std::vector<double>& xi, const std::vector<double>& w,
                                    const std::vector<double>& I, const std::vector<double>& dI, const std::vector<double>& flow,
                                    const std::vector<double>& edge_pts = {}, const std::vector<double>& edge_coef = {}) {
  LinearSamples ls;
  ls.P = P;
  const int C = ls.cols();
  const double c = std::cos(g.pa), sn = std::sin(g.pa), S = g.A * g.theta_g * g.theta_g;
  const size_t n = I.size();
  for (size_t s = 0; s < n; s++) {
    bool any = I[s] != 0;
    for (int d = 0; d < P && !any; d++) any = dI[P * s + d] != 0;
    if (!any) continue;
    const double x = xi[2 * s], y = xi[2 * s + 1];
    const double rx = c * x - sn * y, ry = sn * x + c * y, qx = -sn * x - c * y, qy = c * x - sn * y;
    ls.X.push_back(g.theta_g * rx);
    ls.X.push_back(g.theta_g * ry);
    const size_t o = ls.cb.size();
    ls.cb.resize(o + 3 * C, 0.0);
    double* cb = ls.cb.data() + o;
    const double sw = S * w[s], swI = sw * I[s];
    cb[0] = swI;
    for (int d = 0; d < P; d++) {
      double div = 0, vx = 0, vy = 0;
      if (!flow.empty()) {
        vx = flow[3 * P * s + 2 * d];
        vy = flow[3 * P * s + 2 * d + 1];
        div = flow[3 * P * s + 2 * P + d];
      }
      cb[3 * (1 + d)] = sw * dI[P * s + d] + swI * div;
      cb[3 * (1 + d) + 1] = swI * g.theta_g * (c * vx - sn * vy);
      cb[3 * (1 + d) + 2] = swI * g.theta_g * (sn * vx + c * vy);
    }
    cb[3 * (P + 1)] = swI * 2 / g.theta_g;
    cb[3 * (P + 1) + 1] = swI * rx;
    cb[3 * (P + 1) + 2] = swI * ry;
    cb[3 * (P + 2) + 1] = swI * g.theta_g * qx;
    cb[3 * (P + 2) + 2] = swI * g.theta_g * qy;
  }
  for (size_t e = 0; e < edge_pts.size() / 2; e++) {
    const double x = edge_pts[2 * e], y = edge_pts[2 * e + 1];
    ls.X.push_back(g.theta_g * (c * x - sn * y));
    ls.X.push_back(g.theta_g * (sn * x + c * y));
    const size_t o = ls.cb.size();
    ls.cb.resize(o + 3 * C, 0.0);
    for (int d = 0; d < P; d++) ls.cb[o + 3 * (1 + d)] = S * edge_coef[P * e + d];
  }
  return ls;
}

/** Gaussian-beam image (n x n pixels of `pixel` uas, FWHM `beam` uas, truncated at `cut` sigma): out[(p C + k)]. The
 * truncation makes the image jump where samples cross the cut, a term the derivative columns leave out (its size is
 * e^(-cut^2 / 2) of the kernel peak). */
inline std::vector<double> beam_image(const LinearSamples& ls, int n, double pixel, double beam, double cut = 5) {
  const int C = ls.cols();
  std::vector<double> out(size_t(n) * n * C, 0.0);
  const double sigma = beam / (2 * std::sqrt(2 * std::log(2.0))), s2 = sigma * sigma, norm = 1 / (2 * PI * s2);
  const int reach = int(std::ceil(cut * sigma / pixel)) + 1;
  for (size_t s = 0; s < ls.size(); s++) {
    const double X = ls.X[2 * s], Y = ls.X[2 * s + 1];
    const double* cb = ls.cb.data() + 3 * C * s;
    const int ci = int(std::floor(X / pixel + n / 2.0)), cj = int(std::floor(Y / pixel + n / 2.0));
    for (int j = std::max(0, cj - reach); j <= std::min(n - 1, cj + reach); j++) {
      const double dy = (j + 0.5 - n / 2.0) * pixel - Y;
      for (int i = std::max(0, ci - reach); i <= std::min(n - 1, ci + reach); i++) {
        const double dx = (i + 0.5 - n / 2.0) * pixel - X;
        const double r2 = dx * dx + dy * dy;
        if (r2 > cut * cut * s2) continue;
        const double K = norm * std::exp(-r2 / (2 * s2));
        double* o = out.data() + (size_t(j) * n + i) * C;
        // grad_X K = K (X_p - X) / s^2
        for (int k = 0; k < C; k++) o[k] += K * (cb[3 * k] + (cb[3 * k + 1] * dx + cb[3 * k + 2] * dy) / s2);
      }
    }
  }
  return out;
}

/** Complex visibilities at uv (2 per point, wavelengths): out[j C + k]. Direct sum; the GPU kernel is the fast path. */
inline std::vector<cplx> visibilities_cpu(const LinearSamples& ls, const std::vector<double>& uv) {
  const int C = ls.cols();
  const size_t J = uv.size() / 2;
  std::vector<cplx> out(J * C);
  for (size_t j = 0; j < J; j++) {
    const double u = 2 * PI * UAS * uv[2 * j], v = 2 * PI * UAS * uv[2 * j + 1];
    for (size_t s = 0; s < ls.size(); s++) {
      const double ph = u * ls.X[2 * s] + v * ls.X[2 * s + 1];
      const cplx e(std::cos(ph), -std::sin(ph));
      const double* cb = ls.cb.data() + 3 * C * s;
      // grad_X K = -2 pi i UAS (u, v) K
      for (int k = 0; k < C; k++) out[j * C + k] += e * cplx(cb[3 * k], -(u * cb[3 * k + 1] + v * cb[3 * k + 2]));
    }
  }
  return out;
}

// --- Fourier table (Phase 4 step 7) ---------------------------------------------------------------------------
//
// With geometry (theta_g, PA, A) the visibility at baseline u (wavelengths) is V = A theta_g^2 f(q), q = theta_g UAS
// R(PA)^T u, where f(q) = sum_s (c_s - 2 pi i q.b_s) exp(-2 pi i q.xi_s) is the transform of the sky in M units
// (linear_samples with theta_g = 1, PA = 0, A = 1). The table holds f on a uniform q grid in a form that interpolates
// exactly (to the kernel's aliasing error): the transform of the sky divided by psi, the inverse transform of a
// Kaiser-Bessel kernel phi of W grid cells, so that f(q) = dq^2 sum_j ftilde(q_j) phi(q - q_j) (as in a type-2 NUFFT).
// The sky must lie inside |xi_x|, |xi_y| <= L; the grid oversamples its Nyquist spacing 1 / (2 L) by os.

/** Modified Bessel I0(x) and I1(x) / x, by their power series (x <= ~50 here; relative error ~1e-16). */
inline void bessel_i0_i1x(double x, double& i0, double& i1x) {
  const double q = 0.25 * x * x;
  double t0 = 1, t1 = 0.5;  // terms of I0 and of I1 / x
  i0 = t0;
  i1x = t1;
  for (int k = 1; k < 200; k++) {
    t0 *= q / (double(k) * k);
    t1 *= q / (double(k) * (k + 1));
    i0 += t0;
    i1x += t1;
    if (t0 < 1e-17 * i0) break;
  }
}

struct KaiserBessel {
  double L = 0, os = 2, dq = 0, beta = 0;
  int W = 14;
  KaiserBessel() = default;
  KaiserBessel(double L_, int W_ = 14, double os_ = 2) : L(L_), os(os_), dq(1 / (os_ * 2 * L_)), beta(PI * W_ * (1 - 1 / (2 * os_))), W(W_) {}
  double half() const { return 0.5 * W; }
  /** phi at t grid cells from its centre, and d phi / dt. */
  void phi(double t, double& v, double& dv) const {
    const double h = half(), u = t / h;
    if (std::fabs(u) >= 1) {
      v = dv = 0;
      return;
    }
    double i0, i1x;
    const double z = beta * std::sqrt(1 - u * u);
    bessel_i0_i1x(z, i0, i1x);
    v = i0;
    dv = -beta * beta * (t / (h * h)) * i1x;  // d I0(z)/dt = I1(z) dz/dt, dz/dt = -beta^2 t / (h^2 z)
  }
  /** psi(x) = int phi(q / dq) exp(2 pi i q x) dq, and d psi / dx (x in M). */
  void psi(double x, double& v, double& dv) const {
    const double h = half(), w = 2 * PI * dq * x * h, s2 = beta * beta - w * w;
    double g, gp;  // g(s2) = sinh(sqrt s2) / sqrt s2 (sin for s2 < 0), gp = dg / ds2
    if (std::fabs(s2) < 1e-6) {
      g = 1 + s2 / 6;
      gp = 1.0 / 6;
    } else if (s2 > 0) {
      const double r = std::sqrt(s2);
      g = std::sinh(r) / r;
      gp = (r * std::cosh(r) - std::sinh(r)) / (2 * r * r * r);
    } else {
      const double r = std::sqrt(-s2);
      g = std::sin(r) / r;
      gp = -(r * std::cos(r) - std::sin(r)) / (2 * r * r * r);
    }
    v = 2 * h * dq * g;
    dv = 2 * h * dq * gp * (-2 * w * 2 * PI * dq * h);
  }
};

struct FourierGrid {
  KaiserBessel kb;
  int half = 0;  // grid indices -half..half per axis; q = index dq
  int n() const { return 2 * half + 1; }
  size_t size() const { return size_t(n()) * n(); }
  /** A grid for |q_x|, |q_y| <= qmax (cycles per M), with the kernel's reach. */
  static FourierGrid covering(double L, double qmax, int W = 14, double os = 2) {
    FourierGrid g;
    g.kb = KaiserBessel(L, W, os);
    g.half = int(std::ceil(qmax / g.kb.dq + g.kb.half())) + 1;
    return g;
  }
  /** Grid points as "baselines" for visibilities with theta_g = 1 (u = q / UAS), row-major in (q_y, q_x). */
  std::vector<double> uv() const {
    std::vector<double> out;
    out.reserve(2 * size());
    for (int j = -half; j <= half; j++)
      for (int i = -half; i <= half; i++) out.insert(out.end(), {i * kb.dq / UAS, j * kb.dq / UAS});
    return out;
  }
};

/** Linear samples in M units (theta_g = 1, PA = 0, A = 1) with weights divided by psi: c' = c / psi - b.grad psi / psi^2, b' = b / psi. */
inline LinearSamples deconvolve(const LinearSamples& ls, const KaiserBessel& kb) {
  LinearSamples out = ls;
  const int C = ls.cols();
  for (size_t s = 0; s < ls.size(); s++) {
    double px, dpx, py, dpy;
    kb.psi(ls.X[2 * s], px, dpx);
    kb.psi(ls.X[2 * s + 1], py, dpy);
    const double p = px * py, gx = dpx * py, gy = px * dpy;
    for (int k = 0; k < C; k++) {
      double* cb = out.cb.data() + 3 * (C * s + k);
      const double c = cb[0], bx = cb[1], by = cb[2];
      cb[0] = c / p - (bx * gx + by * gy) / (p * p);
      cb[1] = bx / p;
      cb[2] = by / p;
    }
  }
  return out;
}

/**
 * f(q) and grad_q f from a table T (grid.size() values, row-major as FourierGrid::uv, of the deconvolved transform),
 * at q (cycles per M). Returns false if the kernel would leave the grid.
 */
inline bool table_interp(const FourierGrid& g, const cplx* T, double qx, double qy, cplx& f, cplx& fx, cplx& fy) {
  const double tx = qx / g.kb.dq, ty = qy / g.kb.dq, h = g.kb.half();
  const int i0 = int(std::ceil(tx - h)), i1 = int(std::floor(tx + h)), j0 = int(std::ceil(ty - h)), j1 = int(std::floor(ty + h));
  f = fx = fy = 0;
  if (i0 < -g.half || j0 < -g.half || i1 > g.half || j1 > g.half) return false;
  double px[32], dpx[32];
  for (int i = i0; i <= i1; i++) g.kb.phi(tx - i, px[i - i0], dpx[i - i0]);
  const double s = g.kb.dq * g.kb.dq;
  for (int j = j0; j <= j1; j++) {
    double py, dpy;
    g.kb.phi(ty - j, py, dpy);
    cplx row = 0, drow = 0;
    const cplx* Tr = T + size_t(j + g.half) * g.n() + g.half;
    for (int i = i0; i <= i1; i++) {
      row += Tr[i] * px[i - i0];
      drow += Tr[i] * dpx[i - i0];
    }
    f += row * py;
    fx += drow * py;
    fy += row * dpy;
  }
  f *= s;
  fx *= s / g.kb.dq;  // d/dq = (1 / dq) d/dt
  fy *= s / g.kb.dq;
  return true;
}

/** Cubic Hermite basis on s in [0, 1]: value weights (h00, h01), derivative weights (h10, h11), and their s-derivatives. */
struct Hermite {
  double v0, v1, d0, d1, dv0, dv1, dd0, dd1;
  explicit Hermite(double s) {
    const double s2 = s * s, s3 = s2 * s;
    v0 = 2 * s3 - 3 * s2 + 1;
    v1 = -2 * s3 + 3 * s2;
    d0 = s3 - 2 * s2 + s;
    d1 = s3 - s2;
    dv0 = 6 * s2 - 6 * s;
    dv1 = -6 * s2 + 6 * s;
    dd0 = 3 * s2 - 4 * s + 1;
    dd1 = 3 * s2 - 2 * s;
  }
};

/**
 * Emulator of the method's visibilities (Phase 4 step 7): Fourier tables (f, f_a, f_i, f_ai) on a grid of (a, i) nodes,
 * bicubic Hermite in (a, i) and the Kaiser-Bessel table in q. Its gradient is the exact derivative of the emulator, so
 * an HMC trajectory on it conserves energy as on any smooth potential.
 */
struct Emulator {
  FourierGrid grid;
  std::vector<double> a, inc;  // increasing node coordinates (spin; inclination in rad)
  std::vector<cplx> T;         // per node (ia, ii): 4 tables of grid.size(), node-major
  enum { F = 0, FA = 1, FI = 2, FAI = 3 };
  size_t node(size_t ia, size_t ii) const { return ia * inc.size() + ii; }
  cplx* table(size_t ia, size_t ii, int k) { return T.data() + (node(ia, ii) * 4 + k) * grid.size(); }
  const cplx* table(size_t ia, size_t ii, int k) const { return T.data() + (node(ia, ii) * 4 + k) * grid.size(); }
  void allocate() { T.assign(a.size() * inc.size() * 4 * grid.size(), cplx(0)); }
  /** f_ai at every node from central differences of f_a along i and f_i along a (one-sided at the edges), averaged. */
  void cross_derivatives() {
    const size_t na = a.size(), ni = inc.size(), G = grid.size();
    for (size_t ia = 0; ia < na; ia++)
      for (size_t ii = 0; ii < ni; ii++) {
        const size_t i0 = ii ? ii - 1 : ii, i1 = ii + 1 < ni ? ii + 1 : ii, a0 = ia ? ia - 1 : ia, a1 = ia + 1 < na ? ia + 1 : ia;
        cplx* out = table(ia, ii, FAI);
        for (size_t j = 0; j < G; j++) {
          const cplx along_i = (table(ia, i1, FA)[j] - table(ia, i0, FA)[j]) / (inc[i1] - inc[i0]);
          const cplx along_a = (table(a1, ii, FI)[j] - table(a0, ii, FI)[j]) / (a[a1] - a[a0]);
          out[j] = 0.5 * (along_i + along_a);
        }
      }
  }
  /**
   * VJ (5 per visibility: value, d/da, d/di, d/dtheta_g, d/dPA, as linear_samples with P = 2) at (av, iv) and geometry g,
   * for baselines uv (wavelengths). False outside the node grid or the q grid.
   */
  bool eval(double av, double iv, const Geometry& g, const std::vector<double>& uv, std::vector<cplx>& VJ) const {
    if (a.size() < 2 || inc.size() < 2 || av < a.front() || av > a.back() || iv < inc.front() || iv > inc.back()) return false;
    const size_t ia = std::min(size_t(std::upper_bound(a.begin(), a.end(), av) - a.begin()), a.size() - 1) - 1;
    const size_t ii = std::min(size_t(std::upper_bound(inc.begin(), inc.end(), iv) - inc.begin()), inc.size() - 1) - 1;
    const double ha = a[ia + 1] - a[ia], hi = inc[ii + 1] - inc[ii];
    const Hermite Ha((av - a[ia]) / ha), Hi((iv - inc[ii]) / hi);
    // Weights of the 16 node tables for E, dE/da and dE/di.
    struct W {
      size_t ia, ii;
      int k;
      double e, ea, ei;
    };
    std::vector<W> ws;
    for (int p = 0; p < 2; p++)
      for (int q = 0; q < 2; q++) {
        const double va = p ? Ha.v1 : Ha.v0, da = (p ? Ha.d1 : Ha.d0) * ha, dva = (p ? Ha.dv1 : Ha.dv0) / ha, dda = p ? Ha.dd1 : Ha.dd0;
        const double vi = q ? Hi.v1 : Hi.v0, di = (q ? Hi.d1 : Hi.d0) * hi, dvi = (q ? Hi.dv1 : Hi.dv0) / hi, ddi = q ? Hi.dd1 : Hi.dd0;
        ws.push_back({ia + p, ii + q, F, va * vi, dva * vi, va * dvi});
        ws.push_back({ia + p, ii + q, FA, da * vi, dda * vi, da * dvi});
        ws.push_back({ia + p, ii + q, FI, va * di, dva * di, va * ddi});
        ws.push_back({ia + p, ii + q, FAI, da * di, dda * di, da * ddi});
      }
    const double c = std::cos(g.pa), sn = std::sin(g.pa), S = g.A * g.theta_g * g.theta_g;
    const size_t J = uv.size() / 2;
    VJ.assign(5 * J, cplx(0));
    for (size_t m = 0; m < J; m++) {
      const double u = uv[2 * m], v = uv[2 * m + 1];
      // q = theta_g UAS R^T u, R = [[c, -s], [s, c]]; dq/dPA = theta_g UAS (-s u + c v, -c u - s v)
      const double rx = c * u + sn * v, ry = -sn * u + c * v, px = -sn * u + c * v, py = -c * u - sn * v;
      const double qx = g.theta_g * UAS * rx, qy = g.theta_g * UAS * ry;
      cplx E = 0, Ea = 0, Ei = 0, Ex = 0, Ey = 0;
      for (const W& w : ws) {
        cplx f, fx, fy;
        if (!table_interp(grid, table(w.ia, w.ii, w.k), qx, qy, f, fx, fy)) return false;
        E += w.e * f;
        Ea += w.ea * f;
        Ei += w.ei * f;
        Ex += w.e * fx;
        Ey += w.e * fy;
      }
      cplx* out = VJ.data() + 5 * m;
      out[0] = S * E;
      out[1] = S * Ea;
      out[2] = S * Ei;
      out[3] = g.A * (2 * g.theta_g * E + g.theta_g * g.theta_g * UAS * (Ex * rx + Ey * ry));
      out[4] = S * g.theta_g * UAS * (Ex * px + Ey * py);
    }
    return true;
  }
};

/** Binary file of an Emulator: "RMEMU1", L, W, os, half, na, ni, a[], inc[], T (complex doubles). */
inline void save_emulator(const Emulator& e, const std::string& path) {
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot write " + path);
  const char magic[8] = "RMEMU1";
  f.write(magic, 8);
  const double hd[3] = {e.grid.kb.L, double(e.grid.kb.W), e.grid.kb.os};
  const long long hi[3] = {e.grid.half, (long long)e.a.size(), (long long)e.inc.size()};
  f.write(reinterpret_cast<const char*>(hd), sizeof hd);
  f.write(reinterpret_cast<const char*>(hi), sizeof hi);
  f.write(reinterpret_cast<const char*>(e.a.data()), e.a.size() * sizeof(double));
  f.write(reinterpret_cast<const char*>(e.inc.data()), e.inc.size() * sizeof(double));
  f.write(reinterpret_cast<const char*>(e.T.data()), e.T.size() * sizeof(cplx));
  if (!f) throw std::runtime_error("write failed: " + path);
}

inline Emulator load_emulator(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  char magic[8];
  f.read(magic, 8);
  if (std::string(magic) != "RMEMU1") throw std::runtime_error(path + " is not an emulator file");
  double hd[3];
  long long hi[3];
  f.read(reinterpret_cast<char*>(hd), sizeof hd);
  f.read(reinterpret_cast<char*>(hi), sizeof hi);
  Emulator e;
  e.grid.kb = KaiserBessel(hd[0], int(hd[1]), hd[2]);
  e.grid.half = int(hi[0]);
  e.a.resize(size_t(hi[1]));
  e.inc.resize(size_t(hi[2]));
  f.read(reinterpret_cast<char*>(e.a.data()), e.a.size() * sizeof(double));
  f.read(reinterpret_cast<char*>(e.inc.data()), e.inc.size() * sizeof(double));
  e.allocate();
  f.read(reinterpret_cast<char*>(e.T.data()), e.T.size() * sizeof(cplx));
  if (!f) throw std::runtime_error("truncated emulator file " + path);
  return e;
}

/**
 * One node's tables (F, FA, FI; FAI is derived from neighbours) for resumable builds: "RMNODE1", L, W, os, half, a, inc and
 * the caller's 3 build parameters (meta, e.g. base samples, refinement, seed), then 3 tables. Written to path.tmp and
 * renamed, so an interrupted write never leaves a valid-looking file.
 */
inline void save_emulator_node(const Emulator& e, size_t ia, size_t ii, const double meta[3], const std::string& path) {
  const std::string tmp = path + ".tmp";
  {
    std::ofstream f(tmp, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + tmp);
    const char magic[8] = "RMNODE1";
    f.write(magic, 8);
    const double hd[9] = {e.grid.kb.L, double(e.grid.kb.W), e.grid.kb.os, double(e.grid.half), e.a[ia], e.inc[ii], meta[0], meta[1], meta[2]};
    f.write(reinterpret_cast<const char*>(hd), sizeof hd);
    for (int k = 0; k < 3; k++) f.write(reinterpret_cast<const char*>(e.table(ia, ii, k)), e.grid.size() * sizeof(cplx));
    if (!f) throw std::runtime_error("write failed: " + tmp);
  }
  std::remove(path.c_str());
  if (std::rename(tmp.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename " + tmp);
}

/** Reads a node file into e's (ia, ii) tables; false (tables untouched) if it is missing, truncated or built differently. */
inline bool load_emulator_node(Emulator& e, size_t ia, size_t ii, const double meta[3], const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  char magic[8];
  double hd[9];
  f.read(magic, 8);
  f.read(reinterpret_cast<char*>(hd), sizeof hd);
  if (!f || std::string(magic, 7) != "RMNODE1") return false;
  const double want[9] = {e.grid.kb.L, double(e.grid.kb.W), e.grid.kb.os, double(e.grid.half), e.a[ia], e.inc[ii], meta[0], meta[1], meta[2]};
  for (int k = 0; k < 9; k++)
    if (hd[k] != want[k]) return false;
  std::vector<cplx> buf(3 * e.grid.size());
  f.read(reinterpret_cast<char*>(buf.data()), buf.size() * sizeof(cplx));
  if (!f || f.peek() != std::char_traits<char>::eof()) return false;
  for (int k = 0; k < 3; k++) std::copy(buf.begin() + k * e.grid.size(), buf.begin() + (k + 1) * e.grid.size(), e.table(ia, ii, k));
  return true;
}

// --- Array geometry ----------------------------------------------------------------------------------------

struct Station {
  std::string name;
  double x, y, z;  // ITRF / ECEF, m
  double sefd;     // Jy
};

/**
 * EHT 2017 stations. Positions: the EHT 2017 array file distributed with ehtim (ECEF, m); the unit tests check them against
 * the sites' known latitudes and longitudes. SEFDs: ILLUSTRATIVE order-of-magnitude values (Jy), not the measured 2017
 * values; step 10 uses the data's own uncertainties.
 */
inline std::vector<Station> eht2017() {
  return {
      {"ALMA", 2225061.164, -5440057.370, -2481681.150, 90},
      {"APEX", 2225039.530, -5441197.630, -2479303.360, 3500},
      {"JCMT", -5464584.680, -2493001.170, 2150653.980, 6000},
      {"LMT", -768715.632, -5988507.072, 2063354.852, 1400},
      {"PV", 5088967.748, -301681.186, 3825012.206, 1500},
      {"SMA", -5464555.493, -2492927.989, 2150797.176, 4900},
      {"SMT", -1828796.200, -5054406.800, 3427865.200, 5000},
      {"SPT", 0.010, 0.010, -6359609.700, 5000},
  };
}

struct Source {
  double ra, dec;  // rad (J2000; precession to the date is ignored, a labelled simplification)
};

/** M87*: RA 12h30m49.4233s, Dec +12d23m28.043s (J2000). */
inline Source m87() {
  return {(12 + 30 / 60.0 + 49.4233 / 3600.0) * 15 * PI / 180, (12 + 23 / 60.0 + 28.043 / 3600.0) * PI / 180};
}

/** Julian date at 0h UT plus `day` (fractional) of the given month (Meeus, Astronomical Algorithms, eq. 7.1; Gregorian). */
inline double julian_date(int year, int month, double day) {
  if (month <= 2) {
    year -= 1;
    month += 12;
  }
  const int a = year / 100, b = 2 - a + a / 4;
  return std::floor(365.25 * (year + 4716)) + std::floor(30.6001 * (month + 1)) + day + b - 1524.5;
}

/** Greenwich mean sidereal time (rad) at Julian date jd (UT), IAU 1982 (Meeus eq. 12.4). */
inline double gmst(double jd) {
  const double T = (jd - 2451545.0) / 36525;
  double deg = 280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * T * T - T * T * T / 38710000;
  deg = std::fmod(deg, 360.0);
  if (deg < 0) deg += 360;
  return deg * PI / 180;
}

/** WGS84 geodetic latitude, east longitude (rad) and height (m) from ECEF (Bowring's method, iterated). */
inline void geodetic(double x, double y, double z, double& lat, double& lon, double& h) {
  const double a = 6378137.0, f = 1 / 298.257223563, e2 = f * (2 - f);
  lon = std::atan2(y, x);
  const double p = std::hypot(x, y);
  lat = std::atan2(z, p * (1 - e2));
  for (int it = 0; it < 10; it++) {
    const double sl = std::sin(lat), N = a / std::sqrt(1 - e2 * sl * sl);
    h = p / std::cos(lat) - N;
    lat = std::atan2(z, p * (1 - e2 * N / (N + h)));
  }
  const double sl = std::sin(lat), N = a / std::sqrt(1 - e2 * sl * sl);
  h = p / std::cos(lat) - N;
}

/** Source elevation (rad) at a station for Greenwich mean sidereal time `gst` (rad). */
inline double elevation(const Station& st, const Source& src, double gst) {
  double lat, lon, h;
  geodetic(st.x, st.y, st.z, lat, lon, h);
  const double ha = gst + lon - src.ra;
  return std::asin(std::sin(lat) * std::sin(src.dec) + std::cos(lat) * std::cos(src.dec) * std::cos(ha));
}

/** (u, v, w) in metres of the ECEF baseline L for Greenwich hour angle H and declination dec (TMS 2017, eq. 4.1). */
inline std::array<double, 3> uvw(const double L[3], double H, double dec) {
  const double sh = std::sin(H), ch = std::cos(H), sd = std::sin(dec), cd = std::cos(dec);
  return {sh * L[0] + ch * L[1], -sd * ch * L[0] + sd * sh * L[1] + cd * L[2], cd * ch * L[0] - cd * sh * L[1] + sd * L[2]};
}

struct Visibility {
  int t;           // time index
  int i, j;        // stations, i < j
  double u, v;     // wavelengths
  double sigma;    // thermal noise per real and per imaginary component (Jy)
};

struct Coverage {
  std::vector<Station> stations;
  Source source{};
  double freq = 0;               // Hz
  std::vector<double> times_h;   // UT hours after jd0
  std::vector<Visibility> vis;
  std::vector<double> uv() const {
    std::vector<double> out;
    for (const Visibility& v : vis) out.insert(out.end(), {v.u, v.v});
    return out;
  }
};

struct TrackOptions {
  double jd0;                 // start (UT)
  double hours = 24;          // span
  double cadence_min = 10;    // one scan per cadence
  double elev_min_deg = 10;   // both stations above this
  double freq = 228.1e9;      // Hz (EHT 2017: bands at 227.1 and 229.1 GHz)
  double bandwidth = 2e9;     // Hz
  double scan_s = 300;        // integration per scan, s
  double eta_q = 0.88;        // 2-bit quantisation efficiency
};

/**
 * Earth-rotation (u, v) tracks: one visibility per baseline per scan when both stations see the source above the
 * elevation limit. Thermal noise per component sigma = sqrt(SEFD_i SEFD_j / (2 bandwidth scan_s)) / eta_q (TMS 2017,
 * eq. 6.50 with the quantisation loss). All choices in TrackOptions are labelled modelling choices of the test data.
 */
inline Coverage uv_tracks(const std::vector<Station>& stations, const Source& src, const TrackOptions& o) {
  Coverage cov;
  cov.stations = stations;
  cov.source = src;
  cov.freq = o.freq;
  const double lambda = C_LIGHT / o.freq;
  const int nt = int(std::floor(o.hours * 60 / o.cadence_min + 1e-9));
  for (int t = 0; t < nt; t++) {
    const double th = t * o.cadence_min / 60;
    const double gst = gmst(o.jd0 + th / 24);
    const double H = gst - src.ra;
    bool any = false;
    for (size_t i = 0; i < stations.size(); i++)
      for (size_t j = i + 1; j < stations.size(); j++) {
        if (elevation(stations[i], src, gst) < o.elev_min_deg * PI / 180) continue;
        if (elevation(stations[j], src, gst) < o.elev_min_deg * PI / 180) continue;
        const double L[3] = {stations[j].x - stations[i].x, stations[j].y - stations[i].y, stations[j].z - stations[i].z};
        const std::array<double, 3> b = uvw(L, H, src.dec);
        const double sigma = std::sqrt(stations[i].sefd * stations[j].sefd / (2 * o.bandwidth * o.scan_s)) / o.eta_q;
        cov.vis.push_back({int(cov.times_h.size()), int(i), int(j), b[0] / lambda, b[1] / lambda, sigma});
        any = true;
      }
    if (any) cov.times_h.push_back(th);  // time indices count only scans that produced data
  }
  return cov;
}

/**
 * Systematic error budget: sigma^2 = sigma_thermal^2 + (f |D|)^2 per component, f a fractional non-closing error. It is
 * evaluated at the data D, not the model, so sigma does not depend on theta and the losses' gradients keep their form.
 * Apply it once, to a thermal-only coverage. f is a MODELLING CHOICE of the noise model.
 */
inline Coverage with_systematic(Coverage cov, const std::vector<cplx>& D, double f) {
  for (size_t m = 0; m < cov.vis.size(); m++) cov.vis[m].sigma = std::hypot(cov.vis[m].sigma, f * std::abs(D[m]));
  return cov;
}

// --- Gains and closure quantities ---------------------------------------------------------------------------

/** Station gains per scan: g = exp(gamma + i phi); V_obs_ij = g_i conj(g_j) V_ij. gains[t][station]. */
inline std::vector<cplx> apply_gains(const Coverage& cov, const std::vector<cplx>& V, const std::vector<std::vector<cplx>>& gains) {
  std::vector<cplx> out(V.size());
  for (size_t m = 0; m < cov.vis.size(); m++) {
    const Visibility& v = cov.vis[m];
    out[m] = gains[v.t][v.i] * std::conj(gains[v.t][v.j]) * V[m];
  }
  return out;
}

/**
 * A closure quantity as a signed combination of visibilities: closure phase sum_k s_k arg V_{m_k} (s = +1, or -1 for
 * the reversed baseline), log closure amplitude sum_k s_k ln |V_{m_k}| (s = +1 numerator, -1 denominator).
 */
struct Closure {
  int t;
  std::vector<int> m;
  std::vector<int> s;
};

struct ClosureSets {
  std::vector<Closure> phases, log_amps;
};

namespace detail {
/** Adds row r to the echelon basis if it is independent (Gaussian elimination with partial pivoting); returns true then. */
inline bool add_if_independent(std::vector<std::vector<double>>& basis, std::vector<int>& pivots, std::vector<double> r) {
  for (size_t b = 0; b < basis.size(); b++) {
    const double f = r[pivots[b]];
    if (f != 0)
      for (size_t k = 0; k < r.size(); k++) r[k] -= f * basis[b][k];
  }
  int p = -1;
  double best = 1e-9;
  for (size_t k = 0; k < r.size(); k++)
    if (std::fabs(r[k]) > best) {
      best = std::fabs(r[k]);
      p = int(k);
    }
  if (p < 0) return false;
  const double inv = 1 / r[p];
  for (double& x : r) x *= inv;
  for (size_t b = 0; b < basis.size(); b++) {
    const double f = basis[b][p];
    if (f != 0)
      for (size_t k = 0; k < r.size(); k++) basis[b][k] -= f * r[k];
  }
  basis.push_back(r);
  pivots.push_back(p);
  return true;
}
}  // namespace detail

/**
 * Minimal independent closure sets per scan, chosen greedily by a rank test over the scan's baselines: with every
 * baseline present, (N-1)(N-2)/2 closure phases from triangles and N(N-3)/2 log closure amplitudes from quadrangles, N
 * the stations in the scan. Candidates need all their baselines; when some are missing (an SNR cut) the set is whatever
 * independent triangles and quadrangles remain (closure information carried only by longer loops is not used, a
 * labelled limitation). Candidates are tried in a fixed order starting at station `first` (the choice of set does not
 * change a likelihood that uses the full covariance, which the tests check).
 */
inline ClosureSets closure_sets(const Coverage& cov, int first = 0) {
  ClosureSets out;
  const int nt = int(cov.times_h.size());
  for (int t = 0; t < nt; t++) {
    std::map<std::pair<int, int>, int> idx;  // (i, j), i < j -> visibility
    std::vector<int> st;
    for (size_t m = 0; m < cov.vis.size(); m++)
      if (cov.vis[m].t == t) {
        idx[{cov.vis[m].i, cov.vis[m].j}] = int(m);
        st.push_back(cov.vis[m].i);
        st.push_back(cov.vis[m].j);
      }
    std::sort(st.begin(), st.end());
    st.erase(std::unique(st.begin(), st.end()), st.end());
    const int N = int(st.size());
    if (N < 3) continue;
    // Rotate the station order so `first` (if present) leads.
    std::rotate(st.begin(), std::find_if(st.begin(), st.end(), [&](int s) { return s >= first; }), st.end());
    std::vector<std::pair<int, int>> bl;
    for (auto& kv : idx) bl.push_back(kv.first);
    auto col = [&](int a, int b) { return int(std::find(bl.begin(), bl.end(), std::make_pair(std::min(a, b), std::max(a, b))) - bl.begin()); };
    auto has = [&](int a, int b) { return idx.count({std::min(a, b), std::max(a, b)}) > 0; };
    auto term = [&](int a, int b, int sign, Closure& c, std::vector<double>& row, bool phase) {
      const int m = idx.at({std::min(a, b), std::max(a, b)});
      const int s = phase ? (a < b ? sign : -sign) : sign;
      c.m.push_back(m);
      c.s.push_back(s);
      row[col(a, b)] += s;
    };
    {
      std::vector<std::vector<double>> basis;
      std::vector<int> piv;
      const int want = (N - 1) * (N - 2) / 2;
      for (int a = 0; a < N && int(basis.size()) < want; a++)
        for (int b = a + 1; b < N && int(basis.size()) < want; b++)
          for (int c = b + 1; c < N && int(basis.size()) < want; c++) {
            if (!has(st[a], st[b]) || !has(st[b], st[c]) || !has(st[c], st[a])) continue;
            Closure cl{t, {}, {}};
            std::vector<double> row(bl.size(), 0.0);
            term(st[a], st[b], 1, cl, row, true);
            term(st[b], st[c], 1, cl, row, true);
            term(st[c], st[a], 1, cl, row, true);
            if (detail::add_if_independent(basis, piv, row)) out.phases.push_back(cl);
          }
    }
    if (N >= 4) {
      std::vector<std::vector<double>> basis;
      std::vector<int> piv;
      const int want = N * (N - 3) / 2;
      for (int a = 0; a < N && int(basis.size()) < want; a++)
        for (int b = a + 1; b < N && int(basis.size()) < want; b++)
          for (int c = b + 1; c < N && int(basis.size()) < want; c++)
            for (int d = c + 1; d < N && int(basis.size()) < want; d++) {
              const int q[4] = {st[a], st[b], st[c], st[d]};
              // The three ratios |V_ab||V_cd| / (|V_ac||V_bd|), |V_ab||V_cd| / (|V_ad||V_bc|), |V_ac||V_bd| / (|V_ad||V_bc|);
              // two are independent, and the third is a candidate for when a baseline of the first two is missing.
              const int pr[3][4][2] = {{{0, 1}, {2, 3}, {0, 2}, {1, 3}}, {{0, 1}, {2, 3}, {0, 3}, {1, 2}}, {{0, 2}, {1, 3}, {0, 3}, {1, 2}}};
              for (int kind = 0; kind < 3 && int(basis.size()) < want; kind++) {
                bool ok = true;
                for (int e = 0; e < 4; e++) ok = ok && has(q[pr[kind][e][0]], q[pr[kind][e][1]]);
                if (!ok) continue;
                Closure cl{t, {}, {}};
                std::vector<double> row(bl.size(), 0.0);
                for (int e = 0; e < 4; e++) term(q[pr[kind][e][0]], q[pr[kind][e][1]], e < 2 ? 1 : -1, cl, row, false);
                if (detail::add_if_independent(basis, piv, row)) out.log_amps.push_back(cl);
              }
            }
    }
  }
  return out;
}

inline double wrap(double x) { return std::remainder(x, 2 * PI); }

inline double closure_phase(const Closure& c, const std::vector<cplx>& V) {
  double s = 0;
  for (size_t k = 0; k < c.m.size(); k++) s += c.s[k] * std::arg(V[c.m[k]]);
  return wrap(s);
}

inline double log_closure_amp(const Closure& c, const std::vector<cplx>& V) {
  double s = 0;
  for (size_t k = 0; k < c.m.size(); k++) s += c.s[k] * std::log(std::abs(V[c.m[k]]));
  return s;
}

/**
 * Linearised thermal covariance of closure quantities (high-SNR limit): C = M diag(sigma_m^2 / |V_m|^2) M^T, M the signed
 * closure-by-visibility matrix. The same baseline-phase and log-amplitude variance sigma^2 / |V|^2 applies to both.
 * Labelled approximation: closure quantities are biased and non-Gaussian at low SNR; the likelihood needs an SNR cut.
 */
inline std::vector<double> closure_covariance(const std::vector<Closure>& cl, const Coverage& cov, const std::vector<cplx>& V) {
  const size_t n = cl.size();
  std::vector<double> C(n * n, 0.0);
  for (size_t a = 0; a < n; a++)
    for (size_t b = a; b < n; b++) {
      if (cl[a].t != cl[b].t) continue;
      double s = 0;
      for (size_t i = 0; i < cl[a].m.size(); i++)
        for (size_t k = 0; k < cl[b].m.size(); k++)
          if (cl[a].m[i] == cl[b].m[k]) {
            const int m = cl[a].m[i];
            s += cl[a].s[i] * cl[b].s[k] * cov.vis[m].sigma * cov.vis[m].sigma / std::norm(V[m]);
          }
      C[a * n + b] = C[b * n + a] = s;
    }
  return C;
}

/** Cholesky factor (lower, in place) of a symmetric positive-definite matrix; throws if not positive definite. */
inline void cholesky(std::vector<double>& A, size_t n) {
  for (size_t j = 0; j < n; j++) {
    double d = A[j * n + j];
    for (size_t k = 0; k < j; k++) d -= A[j * n + k] * A[j * n + k];
    if (!(d > 0)) throw std::runtime_error("covariance is not positive definite");
    d = std::sqrt(d);
    A[j * n + j] = d;
    for (size_t i = j + 1; i < n; i++) {
      double s = A[i * n + j];
      for (size_t k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k];
      A[i * n + j] = s / d;
    }
    for (size_t k = j + 1; k < n; k++) A[j * n + k] = 0;
  }
}

/** Solves L y = r (forward substitution) for lower-triangular L. */
inline std::vector<double> forward_solve(const std::vector<double>& L, size_t n, std::vector<double> r) {
  for (size_t i = 0; i < n; i++) {
    for (size_t k = 0; k < i; k++) r[i] -= L[i * n + k] * r[k];
    r[i] /= L[i * n + i];
  }
  return r;
}

/** Back substitution L^T x = y. */
inline std::vector<double> backward_solve_t(const std::vector<double>& L, size_t n, std::vector<double> y) {
  for (size_t ii = n; ii-- > 0;) {
    for (size_t k = ii + 1; k < n; k++) y[ii] -= L[k * n + ii] * y[k];
    y[ii] /= L[ii * n + ii];
  }
  return y;
}

// --- Data-domain losses and their gradients -----------------------------------------------------------------
//
// Each loss is 1/2 chi^2 of a data product against data D, and its gradient along every Jacobian column from the
// complex visibility Jacobian dV[m C + k] (column 0 = the visibility itself).

enum class Product { Visibility, Amplitude, ClosurePhase, LogClosureAmp };

inline const char* product_name(Product p) {
  switch (p) {
    case Product::Visibility: return "complex visibilities";
    case Product::Amplitude: return "visibility amplitudes";
    case Product::ClosurePhase: return "closure phases";
    case Product::LogClosureAmp: return "log closure amplitudes";
  }
  return "";
}

/**
 * Loss (and gradient into grad[k], k = 1 .. C-1, when grad is non-null) of the model visibilities VJ (J x C, column 0 the
 * value) against data D (J complex). Visibility and amplitude losses use the per-component sigma; closure losses use
 * the linearised covariance evaluated at the DATA (so it does not depend on the parameters).
 */
inline double loss(Product p, const Coverage& cov, const ClosureSets& cs, const std::vector<cplx>& VJ, int C,
                   const std::vector<cplx>& D, std::vector<double>* grad, std::vector<double>* fisher = nullptr) {
  // fisher: the Gauss-Newton Fisher matrix F_kl = sum (d whitened residual / d theta_k)(d whitened residual / d theta_l),
  // C x C row-major with row and column 0 (the value column) zero. At zero residual it is the Hessian of the loss. A
  // gradient error dg moves the maximum by F^-1 dg; one parameter at a time, dg / sqrt(F_kk) posterior standard deviations.
  const size_t J = cov.vis.size();
  if (grad) grad->assign(C, 0.0);
  if (fisher) fisher->assign(size_t(C) * C, 0.0);
  auto add_outer = [&](const std::vector<double>& e, double weight) {  // F += weight e e^T over k, l >= 1
    for (int k = 1; k < C; k++)
      for (int l = 1; l < C; l++) (*fisher)[size_t(k) * C + l] += weight * e[k] * e[l];
  };
  std::vector<double> e(C, 0.0);
  auto V = [&](size_t m) { return VJ[m * C]; };
  auto dV = [&](size_t m, int k) { return VJ[m * C + k]; };
  double L = 0;
  if (p == Product::Visibility || p == Product::Amplitude) {
    for (size_t m = 0; m < J; m++) {
      const double s2 = cov.vis[m].sigma * cov.vis[m].sigma;
      if (p == Product::Visibility) {
        const cplx r = V(m) - D[m];
        L += 0.5 * std::norm(r) / s2;
        if (grad)
          for (int k = 1; k < C; k++) (*grad)[k] += (std::conj(r) * dV(m, k)).real() / s2;
        if (fisher) {
          for (int k = 1; k < C; k++) e[k] = dV(m, k).real();
          add_outer(e, 1 / s2);
          for (int k = 1; k < C; k++) e[k] = dV(m, k).imag();
          add_outer(e, 1 / s2);
        }
      } else {
        const double a = std::abs(V(m)), r = a - std::abs(D[m]);
        L += 0.5 * r * r / s2;
        if (grad)
          for (int k = 1; k < C; k++) (*grad)[k] += r * (std::conj(V(m)) * dV(m, k)).real() / (a * s2);
        if (fisher) {
          for (int k = 1; k < C; k++) e[k] = (std::conj(V(m)) * dV(m, k)).real() / a;
          add_outer(e, 1 / s2);
        }
      }
    }
    return L;
  }
  const std::vector<Closure>& cl = p == Product::ClosurePhase ? cs.phases : cs.log_amps;
  const size_t n = cl.size();
  std::vector<double> Cov = closure_covariance(cl, cov, D);
  cholesky(Cov, n);
  std::vector<double> r(n);
  std::vector<cplx> Vm(J);
  for (size_t m = 0; m < J; m++) Vm[m] = V(m);
  for (size_t a = 0; a < n; a++)
    r[a] = p == Product::ClosurePhase ? wrap(closure_phase(cl[a], Vm) - closure_phase(cl[a], D))
                                      : log_closure_amp(cl[a], Vm) - log_closure_amp(cl[a], D);
  const std::vector<double> y = forward_solve(Cov, n, r);
  for (double v : y) L += 0.5 * v * v;
  if (grad) {
    const std::vector<double> z = backward_solve_t(Cov, n, y);  // C^-1 r
    for (size_t a = 0; a < n; a++)
      for (size_t i = 0; i < cl[a].m.size(); i++) {
        const int m = cl[a].m[i];
        for (int k = 1; k < C; k++) {
          const cplx q = dV(m, k) / Vm[m];  // d ln V
          (*grad)[k] += z[a] * cl[a].s[i] * (p == Product::ClosurePhase ? q.imag() : q.real());
        }
      }
  }
  if (fisher) {
    std::vector<std::vector<double>> wdc(C);  // whitened d closure / d theta_k
    for (int k = 1; k < C; k++) {
      std::vector<double> dc(n, 0.0);
      for (size_t a = 0; a < n; a++)
        for (size_t i = 0; i < cl[a].m.size(); i++) {
          const cplx q = dV(cl[a].m[i], k) / Vm[cl[a].m[i]];
          dc[a] += cl[a].s[i] * (p == Product::ClosurePhase ? q.imag() : q.real());
        }
      wdc[k] = forward_solve(Cov, n, dc);
    }
    for (int k = 1; k < C; k++)
      for (int l = 1; l < C; l++)
        for (size_t a = 0; a < n; a++) (*fisher)[size_t(k) * C + l] += wdc[k][a] * wdc[l][a];
  }
  return L;
}

}  // namespace obs
