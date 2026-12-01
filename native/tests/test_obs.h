// Tests of the observation model (src/obs.h), Phase 4 step 6. Included by test_main.cpp; uses its CHECK macro.
#pragma once

#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>

#include "obs.h"

namespace obs_test {

using obs::cplx;

/**
 * Samples over [-L, L]^2 (n x n): cell centres when seed is 0 (the midpoint rule integrates a smooth, decaying sky to
 * near machine precision, so analytic transforms can be checked tightly), stratified jittered otherwise.
 */
inline void samples(double L, int n, unsigned seed, std::vector<double>& xi, std::vector<double>& w) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> U(0, 1);
  xi.clear();
  w.assign(size_t(n) * n, (2 * L / n) * (2 * L / n));
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      xi.push_back(-L + (i + (seed ? U(rng) : 0.5)) * 2 * L / n);
      xi.push_back(-L + (j + (seed ? U(rng) : 0.5)) * 2 * L / n);
    }
}

/** Elliptical Gaussian sky centred at (cx, 0), widths sx, sy (M); I, and dI/dcx. */
struct Gauss {
  double sx = 2.0, sy = 1.3, cx = 0.3;
  double I(double x, double y) const { return std::exp(-0.5 * ((x - cx) * (x - cx) / (sx * sx) + y * y / (sy * sy))); }
  double dI(double x, double y) const { return I(x, y) * (x - cx) / (sx * sx); }
  double Ix(double x, double y) const { return -I(x, y) * (x - cx) / (sx * sx); }
  double Iy(double x, double y) const { return -I(x, y) * y / (sy * sy); }
  /** Model-sky Fourier transform at q (cycles per M): FT of the shifted Gaussian. */
  cplx ft(double qx, double qy) const {
    return 2 * obs::PI * sx * sy * std::exp(-2 * obs::PI * obs::PI * (sx * sx * qx * qx + sy * sy * qy * qy)) *
           std::exp(cplx(0, -2 * obs::PI * qx * cx));
  }
};

/** Analytic visibility of the Gaussian for geometry g at (u, v) wavelengths: S I^(theta_g R^T k), k = UAS (u, v). */
inline cplx gauss_vis(const Gauss& G, const obs::Geometry& g, double u, double v) {
  const double kx = obs::UAS * u * g.theta_g, ky = obs::UAS * v * g.theta_g, c = std::cos(g.pa), s = std::sin(g.pa);
  return g.A * g.theta_g * g.theta_g * G.ft(c * kx + s * ky, -s * kx + c * ky);
}

/** A smooth flow field and its divergence (for the change-of-variables test); vanishes far from the origin. */
inline void flow_at(double x, double y, double& vx, double& vy, double& div) {
  const double e = std::exp(-(x * x + y * y) / 8);
  vx = 0.7 * e;
  vy = 0.4 * y * e;
  // d/dx (0.7 e) + d/dy (0.4 y e)
  div = 0.7 * e * (-x / 4) + 0.4 * e + 0.4 * y * e * (-y / 4);
}

inline void test_time_and_sites() {
  CHECK(std::fabs(obs::julian_date(1987, 4, 10) - 2446895.5) < 1e-9, "JD 1987 Apr 10.0 = %.6f", obs::julian_date(1987, 4, 10));
  CHECK(std::fabs(obs::julian_date(2000, 1, 1.5) - 2451545.0) < 1e-9, "JD 2000 Jan 1.5 = %.6f", obs::julian_date(2000, 1, 1.5));
  // Meeus examples 12.a and 12.b.
  const double g0 = obs::gmst(2446895.5) * 12 / obs::PI * 3600, want0 = 13 * 3600 + 10 * 60 + 46.3668;
  CHECK(std::fabs(g0 - want0) < 1e-3, "GMST 1987 Apr 10 0h: %.4f s, want %.4f s", g0, want0);
  const double g1 = obs::gmst(2446895.5 + (19 + 21 / 60.0) / 24) * 12 / obs::PI * 3600, want1 = 8 * 3600 + 34 * 60 + 57.0896;
  CHECK(std::fabs(g1 - want1) < 1e-3, "GMST 1987 Apr 10 19h21m: %.4f s, want %.4f s", g1, want1);
  // Station positions against the sites' latitudes and longitudes (deg) and heights (m).
  struct Site {
    const char* name;
    double lat, lon, h;
  };
  const Site sites[] = {{"ALMA", -23.029, -67.755, 5070}, {"APEX", -23.006, -67.759, 5105}, {"JCMT", 19.823, -155.477, 4120},
                        {"LMT", 18.986, -97.315, 4600},   {"PV", 37.066, -3.393, 2920},     {"SMA", 19.824, -155.478, 4115},
                        {"SMT", 32.702, -109.891, 3185}};
  double worst_ang = 0, worst_h = 0;
  for (const obs::Station& st : obs::eht2017())
    for (const Site& s : sites)
      if (st.name == s.name) {
        double lat, lon, h;
        obs::geodetic(st.x, st.y, st.z, lat, lon, h);
        const double dlat = std::fabs(lat * 180 / obs::PI - s.lat), dlon = std::fabs(lon * 180 / obs::PI - s.lon);
        worst_ang = std::max({worst_ang, dlat, dlon});
        worst_h = std::max(worst_h, std::fabs(h - s.h));
        CHECK(dlat < 0.05 && dlon < 0.05, "%s at lat %.4f lon %.4f, site %.3f %.3f", s.name, lat * 180 / obs::PI, lon * 180 / obs::PI, s.lat, s.lon);
        CHECK(std::fabs(h - s.h) < 200, "%s at height %.0f m, site %.0f m", s.name, h, s.h);
      }
  std::printf("    EHT 2017 stations vs site coordinates: worst %.4f deg, %.0f m\n", worst_ang, worst_h);
  const std::vector<obs::Station> st = obs::eht2017();
  auto dist = [&](int a, int b) { return std::sqrt(std::pow(st[a].x - st[b].x, 2) + std::pow(st[a].y - st[b].y, 2) + std::pow(st[a].z - st[b].z, 2)); };
  CHECK(dist(2, 5) > 140 && dist(2, 5) < 180, "JCMT-SMA %.1f m (about 160 m)", dist(2, 5));
  CHECK(dist(0, 1) > 2400 && dist(0, 1) < 2800, "ALMA-APEX %.1f m (about 2.6 km)", dist(0, 1));
}

inline void test_uv_geometry() {
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> U(-1, 1);
  double worst = 0;
  for (int k = 0; k < 200; k++) {
    const double L[3] = {6e6 * U(rng), 6e6 * U(rng), 6e6 * U(rng)};
    const double H = 3.2 * U(rng), dec = 1.5 * U(rng);
    const std::array<double, 3> b = obs::uvw(L, H, dec);
    const double n2 = L[0] * L[0] + L[1] * L[1] + L[2] * L[2];
    worst = std::max(worst, std::fabs(b[0] * b[0] + b[1] * b[1] + b[2] * b[2] - n2) / n2);
    // w is the projection on the source direction (cos d cos H, -cos d sin H, sin d)
    const double w = std::cos(dec) * std::cos(H) * L[0] - std::cos(dec) * std::sin(H) * L[1] + std::sin(dec) * L[2];
    worst = std::max(worst, std::fabs(b[2] - w) / std::sqrt(n2));
  }
  CHECK(worst < 1e-12, "(u, v, w) is a rotation of the baseline: %.2e", worst);
  // Transit elevation 90 - |lat - dec|.
  const obs::Source src = obs::m87();
  for (const obs::Station& st : obs::eht2017()) {
    double lat, lon, h;
    obs::geodetic(st.x, st.y, st.z, lat, lon, h);
    if (std::fabs(lat) > 1.5) continue;  // SPT: longitude undefined
    const double gst_transit = src.ra - lon;
    const double el = obs::elevation(st, src, gst_transit);
    const double want = obs::PI / 2 - std::fabs(lat - src.dec);
    CHECK(std::fabs(el - want) < 1e-10, "%s transit elevation %.8f, want %.8f", st.name.c_str(), el, want);
  }
  obs::TrackOptions o;
  o.jd0 = obs::julian_date(2017, 4, 11);
  const obs::Coverage cov = obs::uv_tracks(obs::eht2017(), src, o);
  bool spt = false;
  double umax = 0;
  for (const obs::Visibility& v : cov.vis) {
    if (cov.stations[v.i].name == "SPT" || cov.stations[v.j].name == "SPT") spt = true;
    umax = std::max(umax, std::hypot(v.u, v.v));
  }
  CHECK(!spt, "SPT never sees M87 above 10 deg");
  CHECK(!cov.vis.empty(), "coverage is not empty");
  std::printf("    M87 2017 Apr 11 (idealised 24 h track, 10 min cadence, elevation >= 10 deg): %zu visibilities in %zu scans, "
              "longest projected baseline %.3f G lambda\n",
              cov.vis.size(), cov.times_h.size(), umax / 1e9);
}

inline void test_linear_observables() {
  const Gauss G;
  const obs::Geometry g{3.8, 0.4, 0.002};
  std::vector<double> xi, w;
  samples(14, 384, 0, xi, w);
  const size_t n = w.size();
  std::vector<double> I(n), dI(n), dIf(n), F(3 * n);
  for (size_t s = 0; s < n; s++) {
    const double x = xi[2 * s], y = xi[2 * s + 1];
    I[s] = G.I(x, y);
    dI[s] = G.dI(x, y);
    double vx, vy, div;
    flow_at(x, y, vx, vy, div);
    dIf[s] = dI[s] + vx * G.Ix(x, y) + vy * G.Iy(x, y);
    F[3 * s] = vx;
    F[3 * s + 1] = vy;
    F[3 * s + 2] = div;
  }
  const obs::LinearSamples plain = obs::linear_samples(g, 1, xi, w, I, dI, {});
  const obs::LinearSamples moving = obs::linear_samples(g, 1, xi, w, I, dIf, F);
  std::vector<double> uv;
  for (double u : {0.0, 1.1e9, -2.3e9, 3.7e9, 5.9e9})
    for (double v : {0.0, 0.8e9, -2.9e9, 4.4e9}) uv.insert(uv.end(), {u, v});
  const std::vector<cplx> Vp = obs::visibilities_cpu(plain, uv), Vm = obs::visibilities_cpu(moving, uv);
  const int C = plain.cols();
  const double V0 = std::abs(gauss_vis(G, g, 0, 0));
  double e_val = 0, e_trace_p = 0, e_trace_m = 0, e_tg = 0, e_pa = 0;
  for (size_t j = 0; j < uv.size() / 2; j++) {
    const double u = uv[2 * j], v = uv[2 * j + 1];
    const cplx a = gauss_vis(G, g, u, v);
    // d/d cx by the shift theorem; d/d theta_g and d/d PA by central differences of the analytic transform.
    const double kx = obs::UAS * u * g.theta_g, ky = obs::UAS * v * g.theta_g;
    const cplx da = a * cplx(0, -2 * obs::PI * (std::cos(g.pa) * kx + std::sin(g.pa) * ky));
    obs::Geometry gp = g, gm = g;
    gp.theta_g += 1e-5;
    gm.theta_g -= 1e-5;
    const cplx dtg = (gauss_vis(G, gp, u, v) - gauss_vis(G, gm, u, v)) / 2e-5;
    gp = g;
    gm = g;
    gp.pa += 1e-6;
    gm.pa -= 1e-6;
    const cplx dpa = (gauss_vis(G, gp, u, v) - gauss_vis(G, gm, u, v)) / 2e-6;
    e_val = std::max(e_val, std::abs(Vp[j * C] - a) / V0);
    e_trace_p = std::max(e_trace_p, std::abs(Vp[j * C + 1] - da) / V0);
    e_trace_m = std::max(e_trace_m, std::abs(Vm[j * C + 1] - da) / V0);
    e_tg = std::max(e_tg, std::abs(Vp[j * C + 2] - dtg) * g.theta_g / V0);
    e_pa = std::max(e_pa, std::abs(Vp[j * C + 3] - dpa) / V0);
  }
  std::printf("    Gaussian sky, 384^2 cell-centred samples, 20 (u, v) points to 6.9 G lambda (relative to V(0)): value %.1e, d/dc %.1e "
              "(fixed samples) %.1e (with an arbitrary flow), d/dtheta_g %.1e, d/dPA %.1e\n",
              e_val, e_trace_p, e_trace_m, e_tg, e_pa);
  CHECK(e_val < 1e-6, "visibility vs analytic transform: %.2e", e_val);
  CHECK(e_trace_p < 1e-6, "traced column, fixed samples: %.2e", e_trace_p);
  CHECK(e_trace_m < 1e-6, "traced column with a flow (change of variables): %.2e", e_trace_m);
  CHECK(e_tg < 1e-6, "theta_g column: %.2e", e_tg);
  CHECK(e_pa < 1e-6, "PA column: %.2e", e_pa);

  // Beam image: flow and no flow agree; theta_g and PA columns vs FD of the image on the same samples.
  const int npx = 48;
  const std::vector<double> Bp = obs::beam_image(plain, npx, 3, 12, 9), Bm = obs::beam_image(moving, npx, 3, 12, 9);
  double bmax = 0, e_flow = 0, e_btg = 0, e_bpa = 0;
  for (int p = 0; p < npx * npx; p++) bmax = std::max(bmax, std::fabs(Bp[p * C]));
  obs::Geometry gp = g, gm = g;
  gp.theta_g += 1e-5;
  gm.theta_g -= 1e-5;
  const std::vector<double> Btp = obs::beam_image(obs::linear_samples(gp, 1, xi, w, I, dI, {}), npx, 3, 12, 9);
  const std::vector<double> Btm = obs::beam_image(obs::linear_samples(gm, 1, xi, w, I, dI, {}), npx, 3, 12, 9);
  gp = g;
  gm = g;
  gp.pa += 1e-6;
  gm.pa -= 1e-6;
  const std::vector<double> Bpp = obs::beam_image(obs::linear_samples(gp, 1, xi, w, I, dI, {}), npx, 3, 12, 9);
  const std::vector<double> Bpm = obs::beam_image(obs::linear_samples(gm, 1, xi, w, I, dI, {}), npx, 3, 12, 9);
  for (int p = 0; p < npx * npx; p++) {
    e_flow = std::max(e_flow, std::fabs(Bp[p * C + 1] - Bm[p * C + 1]) / bmax);
    e_btg = std::max(e_btg, std::fabs(Bp[p * C + 2] - (Btp[p * C] - Btm[p * C]) / 2e-5) * g.theta_g / bmax);
    e_bpa = std::max(e_bpa, std::fabs(Bp[p * C + 3] - (Bpp[p * C] - Bpm[p * C]) / 2e-6) / bmax);
  }
  // The same theta_g check with the 5 sigma cut that gate 1 used (reported, not checked: it measures the truncation term).
  gp = g;
  gm = g;
  gp.theta_g += 1e-5;
  gm.theta_g -= 1e-5;
  const std::vector<double> B5 = obs::beam_image(plain, npx, 3, 12, 5);
  const std::vector<double> B5p = obs::beam_image(obs::linear_samples(gp, 1, xi, w, I, dI, {}), npx, 3, 12, 5);
  const std::vector<double> B5m = obs::beam_image(obs::linear_samples(gm, 1, xi, w, I, dI, {}), npx, 3, 12, 5);
  double e_b5 = 0;
  for (int p = 0; p < npx * npx; p++) e_b5 = std::max(e_b5, std::fabs(B5[p * C + 2] - (B5p[p * C] - B5m[p * C]) / 2e-5) * g.theta_g / bmax);
  std::printf("    beam image 48^2, 9 sigma cut (relative to the peak): flow vs fixed samples %.1e, d/dtheta_g vs FD %.1e, d/dPA vs FD "
              "%.1e; with the 5 sigma cut d/dtheta_g vs FD %.1e (the truncation term)\n",
              e_flow, e_btg, e_bpa, e_b5);
  CHECK(e_flow < 1e-8, "beam image traced column, flow vs fixed samples: %.2e", e_flow);
  CHECK(e_btg < 1e-6, "beam image theta_g column vs FD: %.2e", e_btg);
  CHECK(e_bpa < 1e-6, "beam image PA column vs FD: %.2e", e_bpa);

  // Edge points: a uniform disk of radius r, d/dr through the edge term only. Rows at Chebyshev nodes y_k = r cos t_k
  // with weights dy_k = (pi r / n) sin t_k; each row has crossings at +-x*, (I_left - I_right) dx*/dr = r / x*.
  const double r = 4.0;
  const int rows = 400;
  std::vector<double> pts, coef;
  for (int k = 0; k < rows; k++) {
    const double t = obs::PI * (k + 0.5) / rows, y = r * std::cos(t), dy = obs::PI * r / rows * std::sin(t), xs = r * std::sin(t);
    pts.insert(pts.end(), {xs, y, -xs, y});
    coef.push_back(dy * r / xs);
    coef.push_back(dy * r / xs);
  }
  const obs::LinearSamples edge = obs::linear_samples(g, 1, {}, {}, {}, {}, {}, pts, coef);
  const std::vector<cplx> Ve = obs::visibilities_cpu(edge, uv);
  double e_edge = 0;
  const double S = g.A * g.theta_g * g.theta_g, dV0 = S * 2 * obs::PI * r;
  for (size_t j = 0; j < uv.size() / 2; j++) {
    const double q = obs::UAS * g.theta_g * std::hypot(uv[2 * j], uv[2 * j + 1]);
    // d/dr of S r J1(2 pi q r) / q = S 2 pi r J0(2 pi q r)
    const double want = S * 2 * obs::PI * r * std::cyl_bessel_j(0.0, 2 * obs::PI * q * r);
    e_edge = std::max(e_edge, std::abs(Ve[j * C + 1] - want) / dV0);
  }
  std::printf("    uniform disk, edge term only (400 Chebyshev rows): d V / d r vs 2 pi r J0, %.1e of d V(0)/dr\n", e_edge);
  CHECK(e_edge < 1e-6, "edge points into the traced column: %.2e", e_edge);
}

inline void test_closures() {
  obs::TrackOptions o;
  o.jd0 = obs::julian_date(2017, 4, 11);
  const obs::Coverage cov = obs::uv_tracks(obs::eht2017(), obs::m87(), o);
  // Synthetic visibilities: elliptical Gaussian plus an offset point source (non-zero closure phases).
  const Gauss G;
  const obs::Geometry g{3.8, 0.4, 0.002};
  std::vector<cplx> V(cov.vis.size());
  for (size_t m = 0; m < V.size(); m++) {
    const double u = cov.vis[m].u, v = cov.vis[m].v;
    V[m] = gauss_vis(G, g, u, v) + 0.05 * std::exp(cplx(0, -2 * obs::PI * obs::UAS * (u * 9.0 + v * -4.0)));
  }
  const obs::ClosureSets A = obs::closure_sets(cov, 0), B = obs::closure_sets(cov, 3);
  // Counts per scan.
  size_t want_cp = 0, want_la = 0;
  for (size_t t = 0; t < cov.times_h.size(); t++) {
    std::vector<int> st;
    for (const obs::Visibility& v : cov.vis)
      if (v.t == int(t)) st.insert(st.end(), {v.i, v.j});
    std::sort(st.begin(), st.end());
    st.erase(std::unique(st.begin(), st.end()), st.end());
    const size_t N = st.size();
    if (N >= 3) want_cp += (N - 1) * (N - 2) / 2;
    if (N >= 4) want_la += N * (N - 3) / 2;
  }
  CHECK(A.phases.size() == want_cp, "%zu closure phases, want (N-1)(N-2)/2 summed = %zu", A.phases.size(), want_cp);
  CHECK(A.log_amps.size() == want_la, "%zu log closure amplitudes, want N(N-3)/2 summed = %zu", A.log_amps.size(), want_la);
  CHECK(B.phases.size() == want_cp && B.log_amps.size() == want_la, "second set has the same counts");
  // Gain invariance.
  std::mt19937 rng(9);
  std::uniform_real_distribution<double> U(-1, 1);
  std::vector<std::vector<cplx>> gains(cov.times_h.size(), std::vector<cplx>(cov.stations.size()));
  for (auto& row : gains)
    for (cplx& gn : row) gn = std::exp(cplx(0.3 * U(rng), obs::PI * U(rng)));
  const std::vector<cplx> Vg = obs::apply_gains(cov, V, gains);
  double e_cp = 0, e_la = 0;
  for (const obs::Closure& c : A.phases) e_cp = std::max(e_cp, std::fabs(obs::wrap(obs::closure_phase(c, Vg) - obs::closure_phase(c, V))));
  for (const obs::Closure& c : A.log_amps) e_la = std::max(e_la, std::fabs(obs::log_closure_amp(c, Vg) - obs::log_closure_amp(c, V)));
  std::printf("    %zu closure phases, %zu log closure amplitudes; under random station gains (|ln g| <= 0.3, any phase) they "
              "change by %.1e rad, %.1e\n",
              A.phases.size(), A.log_amps.size(), e_cp, e_la);
  CHECK(e_cp < 1e-10, "closure phases are gain-invariant: %.2e", e_cp);
  CHECK(e_la < 1e-10, "log closure amplitudes are gain-invariant: %.2e", e_la);
  // Full-covariance chi^2 is the same for two different minimal sets.
  std::normal_distribution<double> N01(0, 1);
  std::vector<cplx> D(V.size());
  for (size_t m = 0; m < V.size(); m++) D[m] = V[m] + cov.vis[m].sigma * cplx(N01(rng), N01(rng));
  std::vector<cplx> VJ(V.size());
  for (size_t m = 0; m < V.size(); m++) VJ[m] = V[m];
  for (obs::Product p : {obs::Product::ClosurePhase, obs::Product::LogClosureAmp}) {
    const double La = obs::loss(p, cov, A, VJ, 1, D, nullptr), Lb = obs::loss(p, cov, B, VJ, 1, D, nullptr);
    std::printf("    %s: 1/2 chi^2 %.6f (set A) vs %.6f (set B), %zu values\n", obs::product_name(p), La, Lb,
                p == obs::Product::ClosurePhase ? A.phases.size() : A.log_amps.size());
    CHECK(std::fabs(La - Lb) <= 1e-8 * std::fabs(La), "%s chi^2 depends on the choice of minimal set: %.10f vs %.10f",
          obs::product_name(p), La, Lb);
  }
  // Incomplete scans (an SNR cut drops baselines): no crash, at most E - N + c independent loops per scan (closure
  // phases) and E - N (amplitudes), still gain-invariant, and the full-covariance chi^2 still does not depend on the set.
  {
    obs::Coverage cut = cov;
    cut.vis.clear();
    std::vector<cplx> Vc, Dc;
    for (size_t m = 0; m < cov.vis.size(); m++)
      if (m % 5 != 2) {
        cut.vis.push_back(cov.vis[m]);
        Vc.push_back(V[m]);
        Dc.push_back(D[m]);
      }
    const obs::ClosureSets Ac = obs::closure_sets(cut, 0), Bc = obs::closure_sets(cut, 3);
    size_t bound_cp = 0, bound_la = 0;
    // Loop-space dimensions per scan: phases E - N + c (c connected components; station phases span N - c), log
    // amplitudes E - N + b (b bipartite components; station log-gains span N - b).
    for (size_t t = 0; t < cut.times_h.size(); t++) {
      const int ns = int(cut.stations.size());
      std::vector<std::vector<int>> adj(ns);
      size_t E = 0;
      for (const obs::Visibility& v : cut.vis)
        if (v.t == int(t)) {
          adj[v.i].push_back(v.j);
          adj[v.j].push_back(v.i);
          E++;
        }
      std::vector<int> colour(ns, -1);
      int N = 0, c = 0, b = 0;
      for (int s0 = 0; s0 < ns; s0++) {
        if (adj[s0].empty() || colour[s0] >= 0) continue;
        c++;
        bool bip = true;
        std::vector<int> q{s0};
        colour[s0] = 0;
        for (size_t h = 0; h < q.size(); h++) {
          N++;
          for (int nb : adj[q[h]]) {
            if (colour[nb] < 0) {
              colour[nb] = 1 - colour[q[h]];
              q.push_back(nb);
            } else if (colour[nb] == colour[q[h]]) bip = false;
          }
        }
        b += bip;
      }
      bound_cp += E + c - N;
      bound_la += E + b - N;
    }
    double e = 0;
    const std::vector<cplx> Vcg = obs::apply_gains(cut, Vc, gains);
    for (const obs::Closure& c : Ac.phases) e = std::max(e, std::fabs(obs::wrap(obs::closure_phase(c, Vcg) - obs::closure_phase(c, Vc))));
    for (const obs::Closure& c : Ac.log_amps) e = std::max(e, std::fabs(obs::log_closure_amp(c, Vcg) - obs::log_closure_amp(c, Vc)));
    const double La = obs::loss(obs::Product::ClosurePhase, cut, Ac, Vc, 1, Dc, nullptr), Lb = obs::loss(obs::Product::ClosurePhase, cut, Bc, Vc, 1, Dc, nullptr);
    const double Ma = obs::loss(obs::Product::LogClosureAmp, cut, Ac, Vc, 1, Dc, nullptr), Mb = obs::loss(obs::Product::LogClosureAmp, cut, Bc, Vc, 1, Dc, nullptr);
    std::printf("    every 5th visibility dropped: %zu closure phases (bound %zu), %zu log closure amplitudes (bound %zu); gain "
                "change %.1e; chi^2 set A vs B %.6f / %.6f and %.6f / %.6f\n",
                Ac.phases.size(), bound_cp, Ac.log_amps.size(), bound_la, e, La, Lb, Ma, Mb);
    CHECK(Ac.phases.size() <= bound_cp, "closure phases within the loop-space dimension: %zu of %zu", Ac.phases.size(), bound_cp);
    CHECK(Ac.log_amps.size() == bound_la, "log closure amplitudes span the whole space: %zu of %zu", Ac.log_amps.size(), bound_la);
    CHECK(Ac.phases.size() > 0 && Ac.log_amps.size() > 0, "incomplete scans still give closures");
    CHECK(e < 1e-10, "incomplete-scan closures are gain-invariant: %.2e", e);
    // With missing baselines two greedy sets can span different subspaces (triangles alone may not reach every loop),
    // so their chi^2 can differ; report it, and check only that both are finite.
    CHECK(std::isfinite(La) && std::isfinite(Lb) && std::isfinite(Ma) && std::isfinite(Mb), "incomplete-scan closure losses are finite");
  }
  // Monte Carlo covariance of closures in the scan with the most stations, at high SNR.
  int tbest = 0;
  size_t nbest = 0;
  for (size_t t = 0; t < cov.times_h.size(); t++) {
    size_t c = 0;
    for (const obs::Closure& cl : A.phases) c += cl.t == int(t);
    if (c > nbest) {
      nbest = c;
      tbest = int(t);
    }
  }
  obs::Coverage hi = cov;
  for (obs::Visibility& v : hi.vis) v.sigma = 0.01 * std::abs(V[&v - hi.vis.data()]);  // SNR 100 on every baseline
  for (obs::Product p : {obs::Product::ClosurePhase, obs::Product::LogClosureAmp}) {
    std::vector<obs::Closure> cl;
    for (const obs::Closure& c : (p == obs::Product::ClosurePhase ? A.phases : A.log_amps))
      if (c.t == tbest) cl.push_back(c);
    const size_t k = cl.size();
    const std::vector<double> pred = obs::closure_covariance(cl, hi, V);
    const int draws = 20000;
    std::vector<double> mean(k, 0.0), emp(k * k, 0.0);
    std::vector<std::vector<double>> vals(draws, std::vector<double>(k));
    for (int d = 0; d < draws; d++) {
      std::vector<cplx> Dn(V.size());
      for (size_t m = 0; m < V.size(); m++) Dn[m] = V[m] + hi.vis[m].sigma * cplx(N01(rng), N01(rng));
      for (size_t a = 0; a < k; a++)
        vals[d][a] = p == obs::Product::ClosurePhase ? obs::wrap(obs::closure_phase(cl[a], Dn) - obs::closure_phase(cl[a], V))
                                                     : obs::log_closure_amp(cl[a], Dn) - obs::log_closure_amp(cl[a], V);
    }
    for (int d = 0; d < draws; d++)
      for (size_t a = 0; a < k; a++) mean[a] += vals[d][a] / draws;
    for (int d = 0; d < draws; d++)
      for (size_t a = 0; a < k; a++)
        for (size_t b = 0; b < k; b++) emp[a * k + b] += (vals[d][a] - mean[a]) * (vals[d][b] - mean[b]) / (draws - 1);
    double dmax = 0, err = 0;
    for (size_t a = 0; a < k; a++) dmax = std::max(dmax, pred[a * k + a]);
    for (size_t q = 0; q < k * k; q++) err = std::max(err, std::fabs(emp[q] - pred[q]) / dmax);
    std::printf("    %s, scan %d (%zu values), SNR 100, 20000 noise draws: empirical vs linearised covariance %.1e of the largest "
                "variance (MC error ~1%%)\n",
                obs::product_name(p), tbest, k, err);
    CHECK(err < 0.04, "%s covariance vs Monte Carlo: %.3f", obs::product_name(p), err);
  }
}

inline void test_loss_gradients() {
  // Losses of the four data products along theta_g and PA, from the visibility Jacobian, vs central differences.
  obs::TrackOptions o;
  o.jd0 = obs::julian_date(2017, 4, 11);
  o.cadence_min = 60;
  const obs::Coverage cov = obs::uv_tracks(obs::eht2017(), obs::m87(), o);
  const obs::ClosureSets cs = obs::closure_sets(cov);
  Gauss G;
  G.cx = 2.5;  // asymmetric, so closure phases are not trivial
  std::vector<double> xi, w;
  samples(14, 160, 23, xi, w);
  const size_t n = w.size();
  std::vector<double> I(n), dI(n);
  for (size_t s = 0; s < n; s++) {
    I[s] = G.I(xi[2 * s], xi[2 * s + 1]) + 0.3 * std::exp(-0.5 * (std::pow(xi[2 * s] + 3, 2) + std::pow(xi[2 * s + 1] - 2, 2)));
    dI[s] = G.dI(xi[2 * s], xi[2 * s + 1]);
  }
  const std::vector<double> uv = cov.uv();
  auto vis = [&](const obs::Geometry& g) { return obs::visibilities_cpu(obs::linear_samples(g, 1, xi, w, I, dI, {}), uv); };
  const obs::Geometry g0{3.8, 0.4, 0.05}, gd{3.95, 0.47, 0.05};
  const std::vector<cplx> VJd = vis(gd);
  std::vector<cplx> D(cov.vis.size());
  for (size_t m = 0; m < D.size(); m++) D[m] = VJd[m * 4];
  const std::vector<cplx> VJ = vis(g0);
  for (obs::Product p : {obs::Product::Visibility, obs::Product::Amplitude, obs::Product::ClosurePhase, obs::Product::LogClosureAmp}) {
    std::vector<double> grad;
    obs::loss(p, cov, cs, VJ, 4, D, &grad);
    double worst = 0;
    for (int k : {2, 3}) {
      const double h = k == 2 ? 1e-5 : 1e-6;
      obs::Geometry gp = g0, gm = g0;
      (k == 2 ? gp.theta_g : gp.pa) += h;
      (k == 2 ? gm.theta_g : gm.pa) -= h;
      const double fd = (obs::loss(p, cov, cs, vis(gp), 4, D, nullptr) - obs::loss(p, cov, cs, vis(gm), 4, D, nullptr)) / (2 * h);
      worst = std::max(worst, std::fabs(grad[k] - fd) / std::fabs(fd));
    }
    std::printf("    %s: d loss / d(theta_g, PA) vs central differences, worst relative %.1e\n", obs::product_name(p), worst);
    CHECK(worst < 1e-5, "%s loss gradient: %.2e", obs::product_name(p), worst);
  }
  // At zero residual (data = model at g0) the Gauss-Newton matrix is the Hessian: the (theta_g, PA) block against central
  // differences of the analytic gradient.
  std::vector<cplx> D0(cov.vis.size());
  for (size_t m = 0; m < D0.size(); m++) D0[m] = VJ[m * 4];
  for (obs::Product p : {obs::Product::Visibility, obs::Product::Amplitude, obs::Product::ClosurePhase, obs::Product::LogClosureAmp}) {
    std::vector<double> F, gp, gm;
    obs::loss(p, cov, cs, VJ, 4, D0, nullptr, &F);
    double worst = 0, scale = 0;
    for (int k : {2, 3}) scale = std::max(scale, F[k * 4 + k]);
    for (int l : {2, 3}) {
      const double h = l == 2 ? 1e-5 : 1e-6;
      obs::Geometry a = g0, b = g0;
      (l == 2 ? a.theta_g : a.pa) += h;
      (l == 2 ? b.theta_g : b.pa) -= h;
      obs::loss(p, cov, cs, vis(a), 4, D0, &gp);
      obs::loss(p, cov, cs, vis(b), 4, D0, &gm);
      for (int k : {2, 3}) worst = std::max(worst, std::fabs((gp[k] - gm[k]) / (2 * h) - F[k * 4 + l]) / scale);
    }
    std::printf("    %s: Gauss-Newton matrix vs the Hessian at zero residual (theta_g, PA block), worst %.1e of the largest diagonal\n",
                obs::product_name(p), worst);
    CHECK(worst < 1e-5, "%s Fisher: %.2e", obs::product_name(p), worst);
  }
  // Systematic budget: f = 0 leaves sigma alone; f > 0 adds f |D| in quadrature; the gradients stay exact (sigma is fixed
  // at the data), checked against central differences along theta_g and PA.
  {
    const obs::Coverage c0 = obs::with_systematic(cov, D, 0), c1 = obs::with_systematic(cov, D, 0.02);
    double e0 = 0, e1 = 0;
    for (size_t m = 0; m < cov.vis.size(); m++) {
      e0 = std::max(e0, std::fabs(c0.vis[m].sigma - cov.vis[m].sigma) / cov.vis[m].sigma);
      const double want = std::sqrt(std::pow(cov.vis[m].sigma, 2) + std::pow(0.02 * std::abs(D[m]), 2));
      e1 = std::max(e1, std::fabs(c1.vis[m].sigma - want) / want);
    }
    CHECK(e0 == 0 && e1 < 1e-14, "systematic budget: f = 0 changes sigma by %.1e, f = 0.02 off the formula by %.1e", e0, e1);
    const obs::ClosureSets cs1 = obs::closure_sets(c1);
    for (obs::Product p : {obs::Product::Visibility, obs::Product::Amplitude, obs::Product::ClosurePhase, obs::Product::LogClosureAmp}) {
      std::vector<double> grad;
      obs::loss(p, c1, cs1, VJ, 4, D, &grad);
      double worst = 0;
      for (int k : {2, 3}) {
        const double h = k == 2 ? 1e-5 : 1e-6;
        obs::Geometry gp = g0, gm = g0;
        (k == 2 ? gp.theta_g : gp.pa) += h;
        (k == 2 ? gm.theta_g : gm.pa) -= h;
        const double fd = (obs::loss(p, c1, cs1, vis(gp), 4, D, nullptr) - obs::loss(p, c1, cs1, vis(gm), 4, D, nullptr)) / (2 * h);
        worst = std::max(worst, std::fabs(grad[k] - fd) / std::fabs(fd));
      }
      std::printf("    %s with a 2%% systematic budget: d loss / d(theta_g, PA) vs central differences, worst relative %.1e\n",
                  obs::product_name(p), worst);
      CHECK(worst < 1e-5, "%s loss gradient with systematics: %.2e", obs::product_name(p), worst);
    }
  }
}

inline void test_fourier_table() {
  // Kaiser-Bessel Fourier table: f and grad_q f interpolated from the deconvolved grid against direct sums, for random
  // point skies inside |xi| <= L with random weights c and motion terms b (all three columns), at random q.
  const double L = 22, qmax = 0.12;
  unsigned seed = 9u;
  auto rnd = [&] { return (seed = seed * 1664525u + 1013904223u) / 4294967296.0; };
  for (const int W : {10, 14}) {
    const obs::FourierGrid g = obs::FourierGrid::covering(L, qmax, W);
    obs::LinearSamples ls;
    ls.P = 0;
    const int S = 400, C = ls.cols();
    double scale = 0;
    for (int s = 0; s < S; s++) {
      ls.X.insert(ls.X.end(), {L * (2 * rnd() - 1), L * (2 * rnd() - 1)});
      for (int k = 0; k < C; k++) {
        const double c = 2 * rnd() - 1, bx = 2 * rnd() - 1, by = 2 * rnd() - 1;
        ls.cb.insert(ls.cb.end(), {c, bx, by});
        scale += std::fabs(c) + 2 * obs::PI * qmax * (std::fabs(bx) + std::fabs(by));
      }
    }
    scale /= C;
    const std::vector<cplx> T = obs::visibilities_cpu(obs::deconvolve(ls, g.kb), g.uv());
    double e_f = 0, e_g = 0;
    bool inside = true;
    for (int t = 0; t < 200; t++) {
      const double qx = qmax * (2 * rnd() - 1), qy = qmax * (2 * rnd() - 1);
      for (int k = 0; k < C; k++) {
        std::vector<cplx> Tk(g.size());
        for (size_t j = 0; j < g.size(); j++) Tk[j] = T[j * C + k];
        cplx f, fx, fy;
        inside = inside && obs::table_interp(g, Tk.data(), qx, qy, f, fx, fy);
        cplx d = 0, dx = 0, dy = 0;
        for (int s = 0; s < S; s++) {
          const double* cb = ls.cb.data() + 3 * (C * s + k);
          const double x = ls.X[2 * s], y = ls.X[2 * s + 1];
          const cplx e = std::exp(cplx(0, -2 * obs::PI * (qx * x + qy * y)));
          const cplx a = cplx(cb[0], -2 * obs::PI * (qx * cb[1] + qy * cb[2]));
          d += a * e;
          dx += (cplx(0, -2 * obs::PI * cb[1]) + a * cplx(0, -2 * obs::PI * x)) * e;
          dy += (cplx(0, -2 * obs::PI * cb[2]) + a * cplx(0, -2 * obs::PI * y)) * e;
        }
        e_f = std::max(e_f, std::abs(f - d) / scale);
        e_g = std::max(e_g, std::max(std::abs(fx - dx), std::abs(fy - dy)) / (2 * obs::PI * L * scale));
      }
    }
    std::printf("    Kaiser-Bessel table, W = %d, 2x oversampled, %d x %d grid: f vs direct sum %.1e, grad_q f %.1e (of the weight sum)\n", W,
                g.n(), g.n(), e_f, e_g);
    CHECK(inside, "table interpolation left the grid");
    CHECK(e_f < (W == 14 ? 1e-11 : 1e-8) && e_g < (W == 14 ? 1e-11 : 1e-8), "W = %d: f %.2e, grad %.2e", W, e_f, e_g);
  }
}

inline void test_emulator() {
  // The emulator on an analytic family: a Gaussian sky whose centre and width move with (a, i), cell-centred samples
  // with analytic tangents. Checks: at the nodes the emulator equals the direct sum; its gradient is the exact derivative
  // of its own output (FD in all four parameters); between nodes, its error at 5 deg / 0.1 spacing (reported, bounded).
  const double L = 14;
  std::vector<double> xi, w;
  samples(L, 120, 0, xi, w);
  const size_t n = w.size();
  auto sky = [&](double a, double inc, std::vector<double>& I, std::vector<double>& dI) {
    const double cx = 2 * a - 1, cy = 1.5 * inc, s = 2.5 + a + inc;
    I.resize(n);
    dI.resize(2 * n);
    for (size_t k = 0; k < n; k++) {
      const double x = xi[2 * k] - cx, y = xi[2 * k + 1] - cy, r2 = x * x + y * y, e = std::exp(-r2 / (2 * s * s));
      I[k] = e;
      const double ds = r2 / (s * s * s) * e;  // dI/ds
      dI[2 * k] = e * (2 * x) / (s * s) + ds;  // dcx/da = 2, ds/da = 1
      dI[2 * k + 1] = e * (1.5 * y) / (s * s) + ds;  // dcy/di = 1.5, ds/di = 1
    }
  };
  obs::TrackOptions o;
  o.jd0 = obs::julian_date(2017, 4, 11);
  o.cadence_min = 120;
  const obs::Coverage cov = obs::uv_tracks(obs::eht2017(), obs::m87(), o);
  const std::vector<double> uv = cov.uv();
  const obs::Geometry g{3.8, 0.4, 0.05};
  obs::Emulator em;
  em.grid = obs::FourierGrid::covering(L, 4.2 * obs::UAS * 8.4e9);
  em.a = {0.3, 0.4, 0.5};
  em.inc = {0.4, 0.5, 0.6};
  em.allocate();
  const obs::Geometry unit{1, 0, 1};
  const std::vector<double> guv = em.grid.uv();
  for (size_t ia = 0; ia < em.a.size(); ia++)
    for (size_t ii = 0; ii < em.inc.size(); ii++) {
      std::vector<double> I, dI;
      sky(em.a[ia], em.inc[ii], I, dI);
      const std::vector<cplx> T = obs::visibilities_cpu(obs::deconvolve(obs::linear_samples(unit, 2, xi, w, I, dI, {}), em.grid.kb), guv);
      for (size_t j = 0; j < em.grid.size(); j++)
        for (int k = 0; k < 3; k++) em.table(ia, ii, k)[j] = T[5 * j + k];
    }
  em.cross_derivatives();
  auto direct = [&](double a, double inc, const obs::Geometry& gg) {
    std::vector<double> I, dI;
    sky(a, inc, I, dI);
    return obs::visibilities_cpu(obs::linear_samples(gg, 2, xi, w, I, dI, {}), uv);
  };
  auto rel = [&](const std::vector<cplx>& A, const std::vector<cplx>& B, int col) {
    double e = 0, s = 0;
    for (size_t m = 0; m < uv.size() / 2; m++) {
      e = std::max(e, std::abs(A[5 * m + col] - B[5 * m + col]));
      s = std::max(s, std::abs(B[5 * m + col]));
    }
    return e / s;
  };
  std::vector<cplx> E;
  CHECK(em.eval(0.4, 0.5, g, uv, E), "emulator eval at a node");
  const std::vector<cplx> D = direct(0.4, 0.5, g);
  double e_node = 0;
  for (int k = 0; k < 5; k++) e_node = std::max(e_node, rel(E, D, k));
  // Gradient = derivative of the emulator: central differences of its value column.
  const double av = 0.437, iv = 0.561;
  CHECK(em.eval(av, iv, g, uv, E), "emulator eval between nodes");
  double e_grad = 0;
  for (int k = 0; k < 4; k++) {
    const double h = 1e-5;
    double pa[4] = {av, iv, g.theta_g, g.pa}, pm[4] = {av, iv, g.theta_g, g.pa};
    pa[k] += h;
    pm[k] -= h;
    std::vector<cplx> Ep, Em;
    em.eval(pa[0], pa[1], {pa[2], pa[3], g.A}, uv, Ep);
    em.eval(pm[0], pm[1], {pm[2], pm[3], g.A}, uv, Em);
    double e = 0, s = 0;
    for (size_t m = 0; m < uv.size() / 2; m++) {
      e = std::max(e, std::abs((Ep[5 * m] - Em[5 * m]) / (2 * h) - E[5 * m + 1 + k]));
      s = std::max(s, std::abs(E[5 * m + 1 + k]));
    }
    e_grad = std::max(e_grad, e / s);
  }
  const std::vector<cplx> Dm = direct(av, iv, g);
  double e_mid = 0;
  for (int k = 0; k < 5; k++) e_mid = std::max(e_mid, rel(E, Dm, k));
  std::printf("    emulator (Gaussian family, 3 x 3 nodes, spacing 0.1): at a node %.1e, gradient vs FD of the emulator %.1e, "
              "between nodes %.1e (all columns, of the largest)\n",
              e_node, e_grad, e_mid);
  CHECK(e_node < 1e-11, "emulator at a node: %.2e", e_node);
  CHECK(e_grad < 1e-8, "emulator gradient vs its FD: %.2e", e_grad);
  CHECK(e_mid < 1e-2, "emulator between nodes: %.2e", e_mid);
}

inline void test_emulator_node_cache() {
  // Resumable builds: node files round-trip bit for bit, and a file is refused (tables untouched) when it is missing,
  // truncated, for another node, or built with other parameters.
  obs::Emulator em;
  em.grid = obs::FourierGrid::covering(14, 4.2 * obs::UAS * 8.4e9);
  em.a = {0.3, 0.4};
  em.inc = {0.4, 0.5};
  em.allocate();
  std::mt19937_64 rng(7);
  std::normal_distribution<double> N;
  for (cplx& t : em.T) t = cplx(N(rng), N(rng));
  const std::string dir = (std::filesystem::temp_directory_path() / "raymarcher-node-cache-test").string();
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const double meta[3] = {2048, 2, 202};
  const std::string p01 = dir + "/n01.bin";
  obs::save_emulator_node(em, 0, 1, meta, p01);
  obs::Emulator fresh = em;
  fresh.allocate();
  CHECK(obs::load_emulator_node(fresh, 0, 1, meta, p01), "node file reads back");
  size_t diff = 0;
  for (int k = 0; k < 3; k++)
    for (size_t j = 0; j < em.grid.size(); j++) diff += fresh.table(0, 1, k)[j] != em.table(0, 1, k)[j];
  CHECK(diff == 0, "node tables round-trip bit for bit (%zu differ)", diff);
  size_t other = 0;
  for (size_t j = 0; j < fresh.grid.size(); j++) other += fresh.table(1, 1, 0)[j] != cplx(0);
  CHECK(other == 0, "loading one node leaves the others untouched");
  obs::Emulator probe = em;
  probe.allocate();
  const double meta2[3] = {1024, 2, 202};
  CHECK(!obs::load_emulator_node(probe, 0, 1, meta2, p01), "node file refused for other build parameters");
  CHECK(!obs::load_emulator_node(probe, 1, 1, meta, p01), "node file refused for another node");
  CHECK(!obs::load_emulator_node(probe, 0, 1, meta, dir + "/missing.bin"), "missing node file refused");
  {
    std::ifstream in(p01, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::ofstream out(dir + "/short.bin", std::ios::binary);
    out.write(bytes.data(), std::streamsize(bytes.size() - 16));
  }
  CHECK(!obs::load_emulator_node(probe, 0, 1, meta, dir + "/short.bin"), "truncated node file refused");
  size_t touched = 0;
  for (const cplx& t : probe.T) touched += t != cplx(0);
  CHECK(touched == 0, "refused node files leave the tables untouched");
  CHECK(!std::filesystem::exists(p01 + ".tmp"), "no temporary file left behind");
  std::filesystem::remove_all(dir);
}

}  // namespace obs_test
