// fp64 validation suite orchestration and shared Phase 4 gradient-method assembly.
// Domain-specific checks live in validate_physics.cpp, validate_gradients.cpp, and validate_obs.cpp.

#include "validate_internal.h"

namespace rm_val {

/** Stratified jittered samples over [-L, L]^2: n x n cells, k x k sub-cells with one jittered point each. */
void stratified(double L, int n, int k, unsigned seed, std::vector<double>& xi, double& w) {
  const int side = n * k;
  xi.resize(size_t(2) * side * side);
  const double sub = 2 * L / side;
  w = sub * sub;
  unsigned s = seed;
  auto rnd = [&] { return (s = s * 1664525u + 1013904223u) / 4294967296.0; };
  for (int j = 0; j < side; j++)
    for (int i = 0; i < side; i++) {
      const size_t m = size_t(j) * side + i;
      xi[2 * m] = -L + (i + rnd()) * sub;
      xi[2 * m + 1] = -L + (j + rnd()) * sub;
    }
}


/**
 * The observed image (compiler/src/image-model.ts, observe) from samples xi with weights w and intensities I,
 * the Gaussian truncated at 5 sigma. With dI (P per sample) also the Jacobian jac[K p + k], K = P + 2: the P traced
 * directions, then theta_g and PA (exact through the kernel).
 */
void assemble(const ObsSpec& sp, const std::vector<double>& xi, const std::vector<double>& w, const std::vector<double>& I,
              const std::vector<double>* dI, int P, std::vector<double>& img, std::vector<double>* jac,
              const std::vector<double>* flow) {
  // flow (3 P per sample: V_x, V_y per direction, then div V per direction): the samples move with velocity V
  // along each traced direction, so dI must be the total derivative dI/dtheta + V . grad I, and the kernel and
  // the weight contribute I grad B . V and B I div V (the change of variables of the image integral).
  const int n = sp.n, K = P + 2;
  img.assign(size_t(n) * n, 0.0);
  if (jac) jac->assign(size_t(n) * n * K, 0.0);
  const double sigma = sp.beam / (2 * std::sqrt(2 * std::log(2.0))), s2 = sigma * sigma, norm = 1 / (2 * PI * s2);
  const double c = std::cos(sp.pa), sn = std::sin(sp.pa), scale = sp.A * sp.theta_g * sp.theta_g;
  const int reach = int(std::ceil(5 * sigma / sp.pixel)) + 1;
  const size_t ns = I.size();
  for (size_t s = 0; s < ns; s++) {
    bool any = I[s] != 0;
    for (int d = 0; dI && d < P && !any; d++) any = (*dI)[P * s + d] != 0;
    if (!any) continue;
    const double xx = xi[2 * s], yy = xi[2 * s + 1];
    const double rx = c * xx - sn * yy, ry = sn * xx + c * yy, qx = -sn * xx - c * yy, qy = c * xx - sn * yy;
    const double X = sp.theta_g * rx, Y = sp.theta_g * ry;
    const int ci = int(std::floor(X / sp.pixel + n / 2.0)), cj = int(std::floor(Y / sp.pixel + n / 2.0));
    for (int j = std::max(0, cj - reach); j <= std::min(n - 1, cj + reach); j++) {
      const double dy = (j + 0.5 - n / 2.0) * sp.pixel - Y;
      for (int i = std::max(0, ci - reach); i <= std::min(n - 1, ci + reach); i++) {
        const double dx = (i + 0.5 - n / 2.0) * sp.pixel - X;
        const double r2 = dx * dx + dy * dy;
        if (r2 > 25 * s2) continue;
        const double base = scale * w[s] * norm * std::exp(-r2 / (2 * s2));
        const size_t p = size_t(j) * n + i;
        img[p] += base * I[s];
        if (!jac) continue;
        double* J = jac->data() + K * p;
        for (int d = 0; d < P; d++) J[d] += base * (*dI)[P * s + d];
        if (flow && I[s] != 0) {
          const double* F = flow->data() + size_t(3 * P) * s;
          for (int d = 0; d < P; d++) {
            const double Vx = F[2 * d], Vy = F[2 * d + 1];
            J[d] += base * I[s] * (F[2 * P + d] + sp.theta_g * (dx * (c * Vx - sn * Vy) + dy * (sn * Vx + c * Vy)) / s2);
          }
        }
        J[P] += base * I[s] * (2 / sp.theta_g + (dx * rx + dy * ry) / s2);
        J[P + 1] += base * I[s] * sp.theta_g * (dx * qx + dy * qy) / s2;
      }
    }
  }
}

/**
 * Sample flow near the critical curve, a change of variables of the image integral that makes the gradient
 * estimator converge. Near the curve the n-th subring has width ~ exp(-gamma n), so dI/dtheta at a fixed sky point
 * grows like 1/(distance to the curve): its integral converges but its square does not, and the quadrature of the
 * derivative has unbounded variance. Moving the samples with the curve removes the 1/distance part (what remains
 * grows like log distance, whose square is integrable).

/** Adds the edge term: at boundary points xi* with coefficients coef[P e + d] (Delta y (I_left - I_right) times the velocity d x_star / d theta_d). */
void add_edge_term(const ObsSpec& sp, const std::vector<double>& pts, const std::vector<double>& coef, int P, std::vector<double>& jac) {
  const int n = sp.n, K = P + 2;
  const double sigma = sp.beam / (2 * std::sqrt(2 * std::log(2.0))), s2 = sigma * sigma, norm = 1 / (2 * PI * s2);
  const double c = std::cos(sp.pa), sn = std::sin(sp.pa), scale = sp.A * sp.theta_g * sp.theta_g;
  const int reach = int(std::ceil(5 * sigma / sp.pixel)) + 1;
  for (size_t e = 0; e < pts.size() / 2; e++) {
    const double X = sp.theta_g * (c * pts[2 * e] - sn * pts[2 * e + 1]), Y = sp.theta_g * (sn * pts[2 * e] + c * pts[2 * e + 1]);
    const int ci = int(std::floor(X / sp.pixel + n / 2.0)), cj = int(std::floor(Y / sp.pixel + n / 2.0));
    for (int j = std::max(0, cj - reach); j <= std::min(n - 1, cj + reach); j++) {
      const double dy = (j + 0.5 - n / 2.0) * sp.pixel - Y;
      for (int i = std::max(0, ci - reach); i <= std::min(n - 1, ci + reach); i++) {
        const double dx = (i + 0.5 - n / 2.0) * sp.pixel - X;
        const double r2 = dx * dx + dy * dy;
        if (r2 > 25 * s2) continue;
        const double B = scale * norm * std::exp(-r2 / (2 * s2));
        for (int d = 0; d < P; d++) jac[K * (size_t(j) * n + i) + d] += B * coef[P * e + d];
      }
    }
  }
}

double loss(const std::vector<double>& img, const std::vector<double>& data, double sigma_n) {
  double L = 0;
  for (size_t p = 0; p < img.size(); p++) L += 0.5 * (img[p] - data[p]) * (img[p] - data[p]) / (sigma_n * sigma_n);
  return L;
}


MethodSky method_sky(Gpu& gpu, double a_scene, double incl_scene, const std::vector<double>& xi_base, double w_base,
                            const MethodConfig& mc) {
  using Theta = Gpu::Theta;
  const double R = kSceneR, L = kSceneL, taper = kSceneTaper;
  const int base_n = int(std::lround(std::sqrt(xi_base.size() / 2.0))), refine = mc.refine, edge_rows = 1024, edge_cols = 2048,
            bisect_iters = 48;
  const double h_vel = 1e-5;
  const struct {
    double a, incl;
  } sc{a_scene, incl_scene};
  auto options = [&mc](double a) { return mc.fast_tracer ? fast_scene_options(a) : scene_options(a); };
  auto theta_at = [](double a, double incl) { return scene_theta(a, incl); };
  const Theta t0 = theta_at(sc.a, sc.incl);
  const rm::BatchOptions o0 = options(sc.a);
  std::vector<Theta> dirs(4, Theta{});
  dirs[0][1] = 1;
  dirs[1][2 + rm::THETA_INCLINATION] = 1;
  dirs[2][2 + rm::THETA_U] = 1;
  dirs[3][2 + rm::THETA_V] = 1;
  // --- The method: refined quadrature with tangents, plus the edge term. ---
  const auto t_m0 = std::chrono::steady_clock::now();
  auto since = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
  };
  // Ring flow: the capture boundary rho_c(phi) about its centroid, and d rho_c / d(a, i) by central differences.
  RingFlow flow;
  flow.P = 2;
  flow.n = 1440;
  flow.W = 1.5;  // MODELLING CHOICE of the estimator (changes only its variance)
  // around: bisect within around[k] +- curve_bracket (each ray starts at around[k] - bracket), to the same final
  // width as 52 halvings of [0.5, 14].
  auto boundary = [&](double ox, double oy, double a, double incl, size_t& bad, const std::vector<double>* around = nullptr) {
    const bool narrow = around && mc.curve_bracket > 0;
    std::vector<double> rays;
    for (int k = 0; k < flow.n; k++) {
      const double phi = -PI + 2 * PI * k / flow.n, c = std::cos(phi), sn = std::sin(phi);
      const double start = narrow ? (*around)[k] - mc.curve_bracket : 0;
      rays.insert(rays.end(), {ox + start * c, oy + start * sn, c, sn});
    }
    const double t0 = narrow ? 0 : 0.5, t1 = narrow ? 2 * mc.curve_bracket : 14;
    const int iters = narrow ? int(std::ceil(52 + std::log2(t1 / 13.5))) : 52;
    const std::vector<double> out = gpu.curve_bisect("kerr", options(a), theta_at(a, incl), rays, t0, t1, iters);
    std::vector<double> rho(flow.n);
    for (int k = 0; k < flow.n; k++) {
      rho[k] = out[2 * k] + (narrow ? (*around)[k] - mc.curve_bracket : 0);
      if (out[2 * k + 1] != 0) bad++;
    }
    return rho;
  };
  size_t bad = 0;
  {
    const std::vector<double> r0 = boundary(0, 0, sc.a, sc.incl, bad);
    double cx = 0, cy = 0;
    for (int k = 0; k < flow.n; k++) {
      const double phi = -PI + 2 * PI * k / flow.n;
      cx += r0[k] * std::cos(phi) / flow.n;
      cy += r0[k] * std::sin(phi) / flow.n;
    }
    flow.ox = cx;
    flow.oy = cy;
  }
  flow.rho = boundary(flow.ox, flow.oy, sc.a, sc.incl, bad);
  double flow_check = 0, vmax[2] = {0, 0};
  {
    std::vector<double> v_coarse(2 * flow.n);
    flow.v.assign(2 * flow.n, 0.0);
    for (int d = 0; d < 2; d++)
      for (double h : {1e-4, 1e-3}) {
        if (h > 5e-4 && !mc.velocity_check) continue;
        const std::vector<double> rp = d == 0 ? boundary(flow.ox, flow.oy, sc.a + h, sc.incl, bad, &flow.rho)
                                              : boundary(flow.ox, flow.oy, sc.a, sc.incl + h, bad, &flow.rho);
        const std::vector<double> rm_ = d == 0 ? boundary(flow.ox, flow.oy, sc.a - h, sc.incl, bad, &flow.rho)
                                               : boundary(flow.ox, flow.oy, sc.a, sc.incl - h, bad, &flow.rho);
        for (int k = 0; k < flow.n; k++) (h < 5e-4 ? flow.v : v_coarse)[2 * k + d] = (rp[k] - rm_[k]) / (2 * h);
      }
    if (!mc.velocity_check) v_coarse = flow.v;  // no check: flow_check reads 0
    for (int k = 0; k < flow.n; k++)
      for (int d = 0; d < 2; d++) vmax[d] = std::max(vmax[d], std::fabs(flow.v[2 * k + d]));
    for (int k = 0; k < flow.n; k++)
      for (int d = 0; d < 2; d++) flow_check = std::max(flow_check, std::fabs(flow.v[2 * k + d] - v_coarse[2 * k + d]) / vmax[d]);
  }
  const double curve_s = since(t_m0);
  const auto t_base = std::chrono::steady_clock::now();
  const double rho_min = *std::min_element(flow.rho.begin(), flow.rho.end());
  const double rho_max = *std::max_element(flow.rho.begin(), flow.rho.end());
  std::printf("  critical curve: centre (%.4f, %.4f) M, rho_c %.4f .. %.4f M, max |d rho_c/da| %.4f, |d rho_c/di| %.4f M/rad, "
              "velocity at h 1e-4 vs 1e-3 %.1e of max, %zu failed bisections\n",
              flow.ox, flow.oy, rho_min, rho_max, vmax[0], vmax[1], flow_check, bad);
  // Per-sample derivatives: plain (fixed sky point) and with the flow (total derivative along the moving sample).
  auto split = [&](const Gpu::SampleImage& S, const std::vector<double>& xs, size_t s, double* plain, double* moving, double* F) {
    flow.at(xs[2 * s], xs[2 * s + 1], F);
    for (int d = 0; d < 2; d++) {
      plain[d] = S.dI[4 * s + d];
      moving[d] = S.dI[4 * s + d] + (F[2 * d] * S.dI[4 * s + 2] + F[2 * d + 1] * S.dI[4 * s + 3]) / R;
    }
  };
  const Gpu::SampleImage base = gpu.render_samples("kerr", o0, t0, dirs, xi_base, taper, true, Precision::Double);
  const double base_s = since(t_base);
  const auto t_ref = std::chrono::steady_clock::now();
  // Refine cells whose branch differs from a 4-neighbour's, or whose |dI| (with the flow) is in the top 3%, dilated by one cell.
  auto branch = [&](const std::vector<int>& meta, size_t s) { return meta[3 * s] == rm::FATE_DISK ? 1 + meta[3 * s + 2] : 0; };
  const size_t nb = size_t(base_n) * base_n;
  std::vector<char> flag(nb, 0);
  std::vector<double> mags, dIf_b(2 * nb), F_b(6 * nb);
  for (size_t s = 0; s < nb; s++) {
    double plain[2];
    split(base, xi_base, s, plain, &dIf_b[2 * s], &F_b[6 * s]);
    mags.push_back(std::max(std::fabs(dIf_b[2 * s]), std::fabs(dIf_b[2 * s + 1])));
  }
  std::vector<double> sorted = mags;
  std::sort(sorted.begin(), sorted.end());
  const double cut = sorted[size_t(0.97 * (nb - 1))];
  for (int j = 0; j < base_n; j++)
    for (int i = 0; i < base_n; i++) {
      const size_t s = size_t(j) * base_n + i;
      bool f = mags[s] > cut;
      const int b = branch(base.meta, s);
      if (i > 0) f = f || branch(base.meta, s - 1) != b;
      if (i + 1 < base_n) f = f || branch(base.meta, s + 1) != b;
      if (j > 0) f = f || branch(base.meta, s - base_n) != b;
      if (j + 1 < base_n) f = f || branch(base.meta, s + base_n) != b;
      flag[s] = f;
    }
  std::vector<char> dil = flag;
  for (int j = 0; j < base_n; j++)
    for (int i = 0; i < base_n; i++)
      if (flag[size_t(j) * base_n + i])
        for (int dj = -1; dj <= 1; dj++)
          for (int di = -1; di <= 1; di++) {
            const int jj = j + dj, ii = i + di;
            if (jj >= 0 && jj < base_n && ii >= 0 && ii < base_n) dil[size_t(jj) * base_n + ii] = 1;
          }
  std::vector<double> xi_m, w_m, I_m, dI_m, dIf_m, F_m, xi_ref;
  const double cell = 2 * L / base_n, sub = cell / refine;
  unsigned seed = 303u;
  auto rnd = [&] { return (seed = seed * 1664525u + 1013904223u) / 4294967296.0; };
  size_t refined_cells = 0;
  for (int j = 0; j < base_n; j++)
    for (int i = 0; i < base_n; i++) {
      const size_t s = size_t(j) * base_n + i;
      if (!dil[s]) {
        xi_m.push_back(xi_base[2 * s]);
        xi_m.push_back(xi_base[2 * s + 1]);
        w_m.push_back(w_base);
        I_m.push_back(base.I[s]);
        dI_m.push_back(base.dI[4 * s]);
        dI_m.push_back(base.dI[4 * s + 1]);
        dIf_m.insert(dIf_m.end(), {dIf_b[2 * s], dIf_b[2 * s + 1]});
        F_m.insert(F_m.end(), F_b.begin() + 6 * s, F_b.begin() + 6 * s + 6);
        continue;
      }
      refined_cells++;
      for (int b = 0; b < refine; b++)
        for (int a = 0; a < refine; a++) {
          xi_ref.push_back(-L + i * cell + (a + rnd()) * sub);
          xi_ref.push_back(-L + j * cell + (b + rnd()) * sub);
        }
    }
  const Gpu::SampleImage ref = gpu.render_samples("kerr", o0, t0, dirs, xi_ref, taper, true, Precision::Double);
  for (size_t s = 0; s < ref.I.size(); s++) {
    xi_m.push_back(xi_ref[2 * s]);
    xi_m.push_back(xi_ref[2 * s + 1]);
    w_m.push_back(sub * sub);
    I_m.push_back(ref.I[s]);
    double plain[2], moving[2], F[6];
    split(ref, xi_ref, s, plain, moving, F);
    dI_m.insert(dI_m.end(), {plain[0], plain[1]});
    dIf_m.insert(dIf_m.end(), {moving[0], moving[1]});
    F_m.insert(F_m.end(), F, F + 6);
  }
  const double refine_s = since(t_ref);
  const auto t_edge = std::chrono::steady_clock::now();
  // Edge term: branch changes between neighbours along rows of a regular grid, located by bisection;
  // their velocity dx*/dtheta from bisection at theta +- h_vel (central difference).
  std::vector<double> grid_xi;
  const double dxg = 2 * L / edge_cols, dyg = 2 * L / edge_rows;
  for (int j = 0; j < edge_rows; j++)
    for (int i = 0; i < edge_cols; i++) {
      grid_xi.push_back(-L + (i + 0.5) * dxg);
      grid_xi.push_back(-L + (j + 0.5) * dyg);
    }
  const Gpu::SampleImage grid = gpu.render_samples("kerr", o0, t0, {}, grid_xi, taper, false, Precision::Double);
  std::vector<double> segs;
  for (int j = 0; j < edge_rows; j++)
    for (int i = 0; i + 1 < edge_cols; i++) {
      const size_t s = size_t(j) * edge_cols + i;
      const int b0 = branch(grid.meta, s), b1 = branch(grid.meta, s + 1);
      if (b0 == b1) continue;
      segs.insert(segs.end(), {grid_xi[2 * s], grid_xi[2 * s + 2], grid_xi[2 * s + 1], double(b0)});
    }
  const size_t ne = segs.size() / 4;
  const std::vector<double> at0 = gpu.edge_bisect("kerr", o0, t0, segs, bisect_iters, taper);
  std::vector<double> pts(2 * ne), coef(2 * ne, 0.0), coef_half(2 * ne, 0.0), coef_plain(2 * ne, 0.0);
  size_t dropped = 0;
  std::vector<char> ok(ne, 1);
  for (size_t e = 0; e < ne; e++) {
    pts[2 * e] = at0[4 * e];
    pts[2 * e + 1] = segs[4 * e + 2];
    if (at0[4 * e + 3] != 0) ok[e] = 0;
  }
  // With the flow the edge moves relative to the samples: the row crossing of a sample row moves at
  // dx*/dtheta + (dx*/dy) V_y - V_x. dx*/dy from bisection on the rows y +- 1e-5.
  std::vector<double> slope(ne, 0.0);
  {
    const double dyb = 1e-5;
    std::vector<double> sp_ = segs, sm_ = segs;
    for (size_t e = 0; e < ne; e++) {
      sp_[4 * e + 2] += dyb;
      sm_[4 * e + 2] -= dyb;
    }
    const std::vector<double> up = gpu.edge_bisect("kerr", o0, t0, sp_, bisect_iters, taper);
    const std::vector<double> dn = gpu.edge_bisect("kerr", o0, t0, sm_, bisect_iters, taper);
    for (size_t e = 0; e < ne; e++) {
      double F[6];
      flow.at(pts[2 * e], pts[2 * e + 1], F);
      const bool moving = F[0] != 0 || F[1] != 0 || F[2] != 0 || F[3] != 0;
      if (moving && (up[4 * e + 3] != 0 || dn[4 * e + 3] != 0)) ok[e] = 0;
      slope[e] = (up[4 * e] - dn[4 * e]) / (2 * dyb);
    }
  }
  for (int d = 0; d < 2; d++) {
    Theta tp = t0, tm = t0;
    tp[d == 0 ? 1 : 2 + rm::THETA_INCLINATION] += h_vel;
    tm[d == 0 ? 1 : 2 + rm::THETA_INCLINATION] -= h_vel;
    const rm::BatchOptions op = options(d == 0 ? sc.a + h_vel : sc.a), om = options(d == 0 ? sc.a - h_vel : sc.a);
    const std::vector<double> ap = gpu.edge_bisect("kerr", op, tp, segs, bisect_iters, taper);
    const std::vector<double> am = gpu.edge_bisect("kerr", om, tm, segs, bisect_iters, taper);
    for (size_t e = 0; e < ne; e++) {
      if (ap[4 * e + 3] != 0 || am[4 * e + 3] != 0) ok[e] = 0;
      const double v = (ap[4 * e] - am[4 * e]) / (2 * h_vel);
      double F[6];
      flow.at(pts[2 * e], pts[2 * e + 1], F);
      coef_plain[2 * e + d] = dyg * (at0[4 * e + 1] - at0[4 * e + 2]) * v;
      coef[2 * e + d] = dyg * (at0[4 * e + 1] - at0[4 * e + 2]) * (v + slope[e] * F[2 * d + 1] - F[2 * d]);
    }
  }
  for (size_t e = 0; e < ne; e++)
    if (!ok[e]) {
      dropped++;
      coef[2 * e] = coef[2 * e + 1] = coef_plain[2 * e] = coef_plain[2 * e + 1] = 0;
    }
  // Resolution check: the edge term from every other row only (twice the row spacing).
  for (size_t e = 0; e < ne; e++) {
    const int row = int(std::floor((segs[4 * e + 2] + L) / dyg));
    if (row % 2 == 0) {
      coef_half[2 * e] = 2 * coef[2 * e];
      coef_half[2 * e + 1] = 2 * coef[2 * e + 1];
    }
  }
  const double edge_s = since(t_edge);
  const double method_s = since(t_m0);
  std::printf("  method: %zu base + %zu refined cells (%zu samples), %zu edge crossings (%zu dropped), %.0f s (critical curve %.0f, "
              "base %.0f, refinement %.0f, edge term %.0f)\n",
              nb, refined_cells, I_m.size(), ne, dropped, method_s, curve_s, base_s, refine_s, edge_s);
  MethodSky out;
  out.xi_m = std::move(xi_m);
  out.w_m = std::move(w_m);
  out.I_m = std::move(I_m);
  out.dI_m = std::move(dI_m);
  out.dIf_m = std::move(dIf_m);
  out.F_m = std::move(F_m);
  out.base = base;
  out.dIf_b = std::move(dIf_b);
  out.F_b = std::move(F_b);
  out.pts = std::move(pts);
  out.coef = std::move(coef);
  out.coef_half = std::move(coef_half);
  out.coef_plain = std::move(coef_plain);
  out.flow = flow;
  out.rho_min = rho_min;
  out.rho_max = rho_max;
  out.vmax[0] = vmax[0];
  out.vmax[1] = vmax[1];
  out.flow_check = flow_check;
  out.method_s = method_s;
  out.curve_s = curve_s;
  out.base_s = base_s;
  out.refine_s = refine_s;
  out.edge_s = edge_s;
  out.bad = bad;
  out.nb = nb;
  out.refined_cells = refined_cells;
  out.ne = ne;
  out.dropped = dropped;
  return out;
}


}  // namespace rm_val

using namespace rm_val;

int run_validation(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys,
                   const std::string& out_dir, const std::string& generated_dir) {
  std::filesystem::create_directories(out_dir);
  const std::string commit = shell("git rev-parse --short HEAD");
  // Result files this suite and validation/compare.ts write do not count as changes to the code under test.
  const bool dirty = !shell("git status --porcelain -- . \":(exclude)validation/results\" \":(exclude)docs/benchmarks\"").empty();
  char date[32];
  const std::time_t now = std::time(nullptr);
  std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
  const std::string header = "\"gpu\": " + str(sys.gpu) + ", \"arch\": " + str(sys.arch) + ", \"driver\": " + str(sys.driver) +
                             ", \"cuda_driver_api\": " + str(sys.cuda_driver_api) + ", \"nvrtc\": " + str(sys.nvrtc) +
                             ", \"precision\": \"fp64\", \"git\": {\"commit\": " + str(commit) +
                             ", \"uncommitted_changes\": " + (dirty ? "true" : "false") + "}, \"date\": " + str(date);

  Gpu gpu(tracer, catalog);
  using Check = std::function<CheckResult()>;
  const std::vector<std::pair<const char*, Check>> checks = {
      {"deflection", [&] { return check_deflection(gpu); }},
      {"shadow-schwarzschild", [&] { return check_schwarzschild_shadow(gpu); }},
      {"shadow-kerr", [&] { return check_kerr_shadow(gpu); }},
      {"orbits", [&] { return check_orbits(gpu); }},
      {"reissner-nordstrom", [&] { return check_reissner_nordstrom(gpu); }},
      {"constraint-drift", [&] { return check_constraint_drift(tracer, catalog); }},
      {"convergence", [&] { return check_convergence(gpu); }},
      {"sensitivities", [&] { return check_sensitivities(gpu, generated_dir); }},
  };
  std::string summary = "[";
  bool all = true;
  // RM_VALIDATE_ONLY=<check> runs one check (for development; use with --out to a scratch folder).
  const char* only = std::getenv("RM_VALIDATE_ONLY");
  for (size_t i = 0; i < checks.size(); i++) {
    if (only && std::string(only) != checks[i].first) continue;
    std::printf("[%s]\n", checks[i].first);
    const auto t0 = std::chrono::steady_clock::now();
    const CheckResult r = checks[i].second();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::string metrics = "[";
    for (size_t k = 0; k < r.metrics.size(); k++) {
      metrics += (k ? ", " : "") + metric_json(r.metrics[k]);
      const Metric& m = r.metrics[k];
      std::printf("  %s %-95s %.3e %s (tolerance %.1e)\n", m.pass ? "PASS" : "FAIL", m.name.c_str(), m.value,
                  m.unit.c_str(), m.tolerance);
    }
    metrics += "]";
    std::ofstream(std::filesystem::path(out_dir) / (r.id + ".json"))
        << "{\n  \"check\": " << str(r.id) << ",\n  \"title\": " << str(r.title) << ",\n  \"description\": "
        << str(r.description) << ",\n  \"pass\": " << (r.pass() ? "true" : "false") << ",\n  \"metrics\": " << metrics
        << ",\n  " << header << ",\n  \"runtime_s\": " << num(seconds) << ",\n  \"data\": " << r.data << "\n}\n";
    summary += std::string(i ? ", " : "") + "{\"check\": " + str(r.id) + ", \"title\": " + str(r.title) +
               ", \"pass\": " + (r.pass() ? "true" : "false") + ", \"metrics\": " + metrics + "}";
    all = all && r.pass();
  }
  std::ofstream(std::filesystem::path(out_dir) / "fp64-suite.json")
      << "{\n  \"suite\": \"fp64 validation (docs/phase-2-plan.md step 5), CUDA NVRTC double-precision modules\",\n  \"pass\": "
      << (all ? "true" : "false") << ",\n  " << header << ",\n  \"checks\": " << summary << "]\n}\n";
  std::printf("%s\n", all ? "ALL CHECKS PASSED" : "SOME CHECKS FAILED");
  return all ? 0 : 1;
}
