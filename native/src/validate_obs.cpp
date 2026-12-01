// Phase 4 interferometric observables, bias checks, and (a, i) emulator validation.

#include "validate_internal.h"

using namespace rm_val;

int run_observables(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys, const std::string& out_path) {
  // Phase 4 step 6: the interferometric observation model on the step-5 method. GPU vs CPU visibilities, the
  // obs.h beam image vs gate 1's assemble, and the gradients of four data-domain losses (complex visibilities,
  // amplitudes, closure phases, log closure amplitudes) on idealised EHT 2017 M87 coverage, against central
  // differences of 2048^2-sample data (two jitter sets, as gate 1).
  Gpu gpu(tracer, catalog);
  const double L = kSceneL, taper = kSceneTaper;
  const int base_n = 512, dense_n = 2048;
  struct Scene {
    double a, incl;
  };
  const std::vector<Scene> scenes = {{0.94, 60 * DEG}, {0.5, 30 * DEG}};
  const char* pnames[4] = {"spin", "inclination", "theta_g", "position angle"};
  const obs::Product products[4] = {obs::Product::Visibility, obs::Product::Amplitude, obs::Product::ClosurePhase,
                                    obs::Product::LogClosureAmp};
  std::vector<double> xi_dense, xi_dense2, xi_base;
  double w_dense, w_base;
  stratified(L, dense_n, 1, 101u, xi_dense, w_dense);
  stratified(L, dense_n, 1, 707u, xi_dense2, w_dense);
  stratified(L, base_n, 1, 202u, xi_base, w_base);
  const std::vector<double> wd(xi_dense.size() / 2, w_dense);
  // Coverage: idealised 2017 Apr 11 M87 track (24 h, 10 min, elevation >= 10 deg; obs::TrackOptions), all labelled.
  obs::TrackOptions to;
  to.jd0 = obs::julian_date(2017, 4, 11);
  const obs::Coverage cov_all = obs::uv_tracks(obs::eht2017(), obs::m87(), to);
  const double flux = 0.6;           // Jy, MODELLING CHOICE of the test data (about M87*'s compact flux at 230 GHz)
  const double snr_cut = 3;          // visibilities below this SNR in the data are dropped (labelled)
  bool all_pass = true;
  std::string metrics_json = "[", scenes_json = "[";
  auto add_metric = [&](const Metric& m) {
    metrics_json += std::string(metrics_json.size() > 1 ? ", " : "") + metric_json(m);
    all_pass = all_pass && (m.pass || !m.gating);
  };
  auto reported = [](Metric m) {
    m.gating = false;
    return m;
  };
  for (const Scene& sc : scenes) {
    std::printf("scene a = %.2f, i = %.0f deg\n", sc.a, sc.incl / DEG);
    const MethodSky ms = method_sky(gpu, sc.a, sc.incl, xi_base, w_base);
    std::printf("  method: %zu samples, %zu edge crossings (%zu dropped), %.0f s\n", ms.I_m.size(), ms.ne, ms.dropped, ms.method_s);
    auto dense = [&](double a, double incl, const std::vector<double>& xs) {
      return gpu.render_samples("kerr", scene_options(a), scene_theta(a, incl), {}, xs, taper, false, Precision::Double).I;
    };
    const std::vector<double> I_d0 = dense(sc.a, sc.incl, xi_dense), I_d0b = dense(sc.a, sc.incl, xi_dense2);
    double sum0 = 0;
    for (double v : I_d0) sum0 += v * w_dense;
    obs::Geometry g0{3.8, 0.4, 0};
    g0.A = flux / (g0.theta_g * g0.theta_g * sum0);
    obs::Geometry gt = g0;
    gt.theta_g *= 1.03;
    gt.pa += 0.1;
    const std::vector<double> I_true = dense(sc.a + 0.04, sc.incl + 3 * DEG, xi_dense);
    auto value_vis = [&](const obs::Geometry& g, const std::vector<double>& xs, const std::vector<double>& I, const std::vector<double>& uv,
                         const std::vector<double>* ws = nullptr) {
      const std::vector<obs::cplx> VJ = gpu.visibilities(obs::linear_samples(g, 0, xs, ws ? *ws : wd, I, {}, {}), uv);
      std::vector<obs::cplx> V(uv.size() / 2);
      for (size_t m = 0; m < V.size(); m++) V[m] = VJ[3 * m];
      return V;
    };
    // Data and the SNR cut.
    const std::vector<obs::cplx> D_all = value_vis(gt, xi_dense, I_true, cov_all.uv());
    obs::Coverage cov = cov_all;
    cov.vis.clear();
    std::vector<obs::cplx> D;
    for (size_t m = 0; m < cov_all.vis.size(); m++)
      if (std::abs(D_all[m]) >= snr_cut * cov_all.vis[m].sigma) {
        cov.vis.push_back(cov_all.vis[m]);
        D.push_back(D_all[m]);
      }
    const obs::ClosureSets cs = obs::closure_sets(cov);
    const std::vector<double> uv = cov.uv();
    std::printf("  data: %.2f Jy, %zu of %zu visibilities with SNR >= %.0f, %zu closure phases, %zu log closure amplitudes\n", flux,
                cov.vis.size(), cov_all.vis.size(), snr_cut, cs.phases.size(), cs.log_amps.size());

    // Method: linear samples with the flow and the edge term; and without the flow (diagnostic).
    const obs::LinearSamples ls = obs::linear_samples(g0, 2, ms.xi_m, ms.w_m, ms.I_m, ms.dIf_m, ms.F_m, ms.pts, ms.coef);
    const obs::LinearSamples ls_plain = obs::linear_samples(g0, 2, ms.xi_m, ms.w_m, ms.I_m, ms.dI_m, {}, ms.pts, ms.coef_plain);
    double vis_ms = 0;
    const std::vector<obs::cplx> VJ = gpu.visibilities(ls, uv, &vis_ms), VJp = gpu.visibilities(ls_plain, uv);
    std::printf("  GPU visibilities: %zu samples x %zu visibilities x %d columns in %.0f ms (fp64)\n", ls.size(), cov.vis.size(), ls.cols(),
                vis_ms);
    // GPU vs CPU on a subset (every 64th sample, every 8th visibility).
    {
      obs::LinearSamples sub;
      sub.P = ls.P;
      for (size_t s = 0; s < ls.size(); s += 64) {
        sub.X.insert(sub.X.end(), ls.X.begin() + 2 * s, ls.X.begin() + 2 * s + 2);
        sub.cb.insert(sub.cb.end(), ls.cb.begin() + 3 * ls.cols() * s, ls.cb.begin() + 3 * ls.cols() * (s + 1));
      }
      std::vector<double> uvs;
      for (size_t m = 0; m < uv.size() / 2; m += 8) uvs.insert(uvs.end(), {uv[2 * m], uv[2 * m + 1]});
      const std::vector<obs::cplx> a = gpu.visibilities(sub, uvs), b = obs::visibilities_cpu(sub, uvs);
      double worst = 0;
      for (int k = 0; k < sub.cols(); k++) {
        double mx = 0, e = 0;
        for (size_t j = 0; j < uvs.size() / 2; j++) {
          mx = std::max(mx, std::abs(b[j * sub.cols() + k]));
          e = std::max(e, std::abs(a[j * sub.cols() + k] - b[j * sub.cols() + k]));
        }
        worst = std::max(worst, e / mx);
      }
      std::printf("  GPU vs CPU visibilities (%zu samples, %zu visibilities, all columns): %.1e of the largest per column\n", sub.size(),
                  uvs.size() / 2, worst);
      add_metric(at_most("a = " + num(sc.a) + ": GPU visibility kernel vs CPU direct sum (relative to the largest per column)", worst,
                         1e-12, "relative"));
    }
    // obs.h beam image vs gate 1's assemble (+ add_edge_term), 20 uas beam, 5 sigma cut.
    {
      const ObsSpec sp{64, 3, 20, g0.theta_g, g0.pa, g0.A};
      std::vector<double> img, jac, jac_e;
      assemble(sp, ms.xi_m, ms.w_m, ms.I_m, &ms.dIf_m, 2, img, &jac, &ms.F_m);
      jac_e.assign(jac.size(), 0.0);
      add_edge_term(sp, ms.pts, ms.coef, 2, jac_e);
      const std::vector<double> B = obs::beam_image(ls, 64, 3, 20, 5);
      double worst = 0;
      for (int k = 0; k < 5; k++) {
        double mx = 0, e = 0;
        for (int p = 0; p < 64 * 64; p++) {
          const double ref = k == 0 ? img[p] : jac[4 * p + k - 1] + (k <= 2 ? jac_e[4 * p + k - 1] : 0);
          mx = std::max(mx, std::fabs(ref));
          e = std::max(e, std::fabs(B[p * 5 + k] - ref));
        }
        worst = std::max(worst, e / mx);
      }
      std::printf("  obs.h beam image vs gate 1's assemble (value and all four columns): %.1e of the largest per column\n", worst);
      add_metric(at_most("a = " + num(sc.a) + ": obs.h beam image and Jacobian vs gate 1's assemble", worst, 1e-12, "relative"));
    }

    // Truth renders for spin and inclination.
    // Primary, "moving samples": at theta_0 +- h e_d the dense samples move to xi = u +- h V_d(u) with weights w J(u), J the
    // exact Jacobian of that finite radial map, J = (1 + h V_rho / rho)(1 + h dV_rho/drho) (dV_rho/drho by a central
    // difference along the ray, not the method's analytic divergence). Each is an exact quadrature of the same image
    // integral, but the photon-ring subrings no longer flip between samples, which is what made fixed-sample differences
    // noisy. h = 3.2e-2, 1.6e-2, 8e-3 on two jitter sets.
    // Cross-check, "fixed samples" (gate 1's truth): one jitter set, h = 3.2e-2 and 1.6e-2.
    const double h_fd[3] = {3.2e-2, 1.6e-2, 8e-3};
    const RingFlow& flow = ms.flow;
    auto moved = [&](const std::vector<double>& xs, int d, double h, std::vector<double>& xo, std::vector<double>& wo) {
      const size_t n = xs.size() / 2;
      xo.resize(2 * n);
      wo.resize(n);
      double F[6], Fp[6], Fm[6];
      for (size_t s = 0; s < n; s++) {
        const double x = xs[2 * s], y = xs[2 * s + 1];
        flow.at(x, y, F);
        xo[2 * s] = x + h * F[2 * d];
        xo[2 * s + 1] = y + h * F[2 * d + 1];
        double J = 1;
        if (F[2 * d] != 0 || F[2 * d + 1] != 0) {
          const double rx = x - flow.ox, ry = y - flow.oy, rho = std::hypot(rx, ry), ex = rx / rho, ey = ry / rho, eps = 1e-6;
          flow.at(x + eps * ex, y + eps * ey, Fp);
          flow.at(x - eps * ex, y - eps * ey, Fm);
          const double Vr = F[2 * d] * ex + F[2 * d + 1] * ey;
          const double dVr = ((Fp[2 * d] * ex + Fp[2 * d + 1] * ey) - (Fm[2 * d] * ex + Fm[2 * d + 1] * ey)) / (2 * eps);
          J = (1 + h * Vr / rho) * (1 + h * dVr);
        }
        wo[s] = wd[s] * J;
      }
    };
    std::vector<obs::cplx> Vp[2][2][3], Vm[2][2][3], Fp_[2][2], Fm_[2][2];
    for (int sd = 0; sd < 2; sd++)
      for (int d = 0; d < 2; d++)
        for (int hh = 0; hh < 3; hh++) {
          const double h = h_fd[hh];
          const std::vector<double>& xs = sd ? xi_dense2 : xi_dense;
          const double ap = d == 0 ? sc.a + h : sc.a, am = d == 0 ? sc.a - h : sc.a;
          const double ip = d == 1 ? sc.incl + h : sc.incl, im = d == 1 ? sc.incl - h : sc.incl;
          std::vector<double> xp, wp, xm, wm;
          moved(xs, d, h, xp, wp);
          moved(xs, d, -h, xm, wm);
          Vp[sd][d][hh] = value_vis(g0, xp, dense(ap, ip, xp), uv, &wp);
          Vm[sd][d][hh] = value_vis(g0, xm, dense(am, im, xm), uv, &wm);
        }
    for (int d = 0; d < 2; d++)
      for (int hh = 0; hh < 2; hh++) {
        const double h = h_fd[hh];
        const double ap = d == 0 ? sc.a + h : sc.a, am = d == 0 ? sc.a - h : sc.a;
        const double ip = d == 1 ? sc.incl + h : sc.incl, im = d == 1 ? sc.incl - h : sc.incl;
        Fp_[d][hh] = value_vis(g0, xi_dense, dense(ap, ip, xi_dense), uv);
        Fm_[d][hh] = value_vis(g0, xi_dense, dense(am, im, xi_dense), uv);
      }
    // The exact theta_g and PA columns on the dense samples themselves (separates the formula from the method's quadrature).
    const std::vector<obs::cplx> VJ_dense = gpu.visibilities(obs::linear_samples(g0, 0, xi_dense, wd, I_d0, {}, {}), uv);
    // Model-vs-dense mismatch of the visibilities themselves (method samples vs 2048^2 samples, seed 1).
    const std::vector<obs::cplx> V_d0 = value_vis(g0, xi_dense, I_d0, uv), V_d0b = value_vis(g0, xi_dense2, I_d0b, uv);
    // The method's Jacobian columns with the values of a 2048^2 jitter set in column 0.
    auto hybrid = [&](const std::vector<obs::cplx>& V0) {
      std::vector<obs::cplx> h = VJ;
      for (size_t m = 0; m < V0.size(); m++) h[5 * m] = V0[m];
      return h;
    };
    const std::vector<obs::cplx> VJh[2] = {hybrid(V_d0), hybrid(V_d0b)};
    {
      double num_ = 0, den = 0;
      for (size_t m = 0; m < uv.size() / 2; m++) {
        num_ += std::norm(VJ[5 * m] - V_d0[m]) / std::pow(cov.vis[m].sigma, 2);
        den += 1;
      }
      std::printf("  method vs 2048^2 visibilities: rms %.2f sigma\n", std::sqrt(num_ / den));
    }
    auto wrap_loss = [&](obs::Product p, const std::vector<obs::cplx>& V) {
      std::vector<obs::cplx> VJ1(V.size());
      for (size_t m = 0; m < V.size(); m++) VJ1[m] = V[m];
      return obs::loss(p, cov, cs, VJ1, 1, D, nullptr);
    };
    std::string prod_json = "[";
    for (obs::Product p : products) {
      std::vector<double> grad, grad_p, fisher, grad_dense;
      const double L0 = obs::loss(p, cov, cs, VJ, 5, D, &grad, &fisher);
      obs::loss(p, cov, cs, VJp, 5, D, &grad_p);
      obs::loss(p, cov, cs, VJ_dense, 3, D, &grad_dense);
      double fd[2][4][3] = {}, fd_fixed[2][2] = {};
      for (int d = 0; d < 2; d++)
        for (int hh = 0; hh < 2; hh++) fd_fixed[d][hh] = (wrap_loss(p, Fp_[d][hh]) - wrap_loss(p, Fm_[d][hh])) / (2 * h_fd[hh]);
      for (int sd = 0; sd < 2; sd++) {
        for (int d = 0; d < 2; d++)
          for (int hh = 0; hh < 3; hh++)
            fd[sd][d][hh] = (wrap_loss(p, Vp[sd][d][hh]) - wrap_loss(p, Vm[sd][d][hh])) / (2 * h_fd[hh]);
        const std::vector<double>& xs = sd ? xi_dense2 : xi_dense;
        const std::vector<double>& I0 = sd ? I_d0b : I_d0;
        for (int k = 2; k < 4; k++)
          for (int hh = 0; hh < 2; hh++) {
            const double h = (k == 2 ? 1e-4 * g0.theta_g : 1e-4) / (hh ? 2 : 1);
            obs::Geometry gp = g0, gm = g0;
            (k == 2 ? gp.theta_g : gp.pa) += h;
            (k == 2 ? gm.theta_g : gm.pa) -= h;
            fd[sd][k][hh] = (wrap_loss(p, value_vis(gp, xs, I0, uv)) - wrap_loss(p, value_vis(gm, xs, I0, uv))) / (2 * h);
          }
      }
      std::printf("  %s (1/2 chi^2 = %.4e):\n", obs::product_name(p), L0);
      // Jacobian alone: the method's columns with each jitter set's own values, against that set's truth, so that the
      // forward model's quadrature error (method samples vs 2048^2) drops out to first order.
      std::vector<double> gh[2];
      double Lh = 0;
      for (int sd = 0; sd < 2; sd++) Lh += 0.5 * obs::loss(p, cov, cs, VJh[sd], 5, D, &gh[sd]);
      // MAP bias of the method's forward model: noiseless data equal to the 2048^2 sky at theta_0 (set 1). The maximum of
      // the method's loss sits at theta_0 - F^-1 g, F the Gauss-Newton matrix; in posterior sigma per parameter,
      // sigma_k = sqrt((F^-1)_kk). Floor: the same with set 2's values as the model (2048^2 quadrature noise).
      double bias[4], floor_[4];
      {
        std::vector<double> gb, gf, Fb;
        obs::loss(p, cov, cs, VJ, 5, V_d0, &gb, &Fb);
        obs::loss(p, cov, cs, VJh[1], 5, V_d0, &gf);
        std::vector<double> M(16);
        for (int k = 0; k < 4; k++)
          for (int l = 0; l < 4; l++) M[k * 4 + l] = Fb[(1 + k) * 5 + 1 + l];
        obs::cholesky(M, 4);
        auto solve = [&](const std::vector<double>& r) { return obs::backward_solve_t(M, 4, obs::forward_solve(M, 4, r)); };
        const std::vector<double> db = solve({gb[1], gb[2], gb[3], gb[4]}), df = solve({gf[1], gf[2], gf[3], gf[4]});
        for (int k = 0; k < 4; k++) {
          std::vector<double> ek(4, 0.0);
          ek[k] = 1;
          const double sig = std::sqrt(solve(ek)[k]);
          bias[k] = -db[k] / sig;
          floor_[k] = -df[k] / sig;
        }
        std::printf("    MAP bias with noiseless data at theta_0, posterior sigma (spin, inclination, theta_g, PA): %+.3f %+.3f %+.3f "
                    "%+.3f | 2048^2 floor %+.3f %+.3f %+.3f %+.3f\n",
                    bias[0], bias[1], bias[2], bias[3], floor_[0], floor_[1], floor_[2], floor_[3]);
      }
      std::string par_json = "[";
      for (int k = 0; k < 4; k++) {
        double ts[2], tc[2];
        for (int sd = 0; sd < 2; sd++) {
          ts[sd] = k < 2 ? (4 * fd[sd][k][1] - fd[sd][k][0]) / 3 : fd[sd][k][1];
          tc[sd] = k < 2 ? (4 * fd[sd][k][2] - fd[sd][k][1]) / 3 : fd[sd][k][1];
        }
        const double truth = 0.5 * (ts[0] + ts[1]);
        const double se = 0.5 * std::fabs(ts[0] - ts[1]) / std::fabs(truth);
        const double rich = std::fabs(0.5 * (tc[0] + tc[1]) - truth) / std::fabs(truth);
        const double method = grad[1 + k], rel = std::fabs(method - truth) / std::fabs(truth);
        const double rel_plain = std::fabs(grad_p[1 + k] - truth) / std::fabs(truth);
        // Fixed-sample truth (spin, inclination) and the exact columns on the dense samples (theta_g, PA), seed 1.
        const double cross = k < 2 ? (4 * fd_fixed[k][1] - fd_fixed[k][0]) / 3 : grad_dense[k - 1];
        const double cross_ref = k < 2 ? truth : fd[0][k][1];
        const double rel_cross = std::fabs(cross - cross_ref) / std::fabs(cross_ref);
        // The same error as a shift of the maximum, in posterior standard deviations (Gauss-Newton Fisher diagonal).
        const double Fkk = fisher[(1 + k) * 5 + 1 + k];
        const double shift = std::fabs(method - truth) / std::sqrt(Fkk);
        const bool pass = rel <= 0.01, se_ok = se <= 0.003;
        // Jacobian error per jitter set, and its scale: the Cauchy-Schwarz bound sqrt(2 L F_kk) on |dL/dtheta_k|.
        const double dj0 = gh[0][1 + k] - ts[0], dj1 = gh[1][1 + k] - ts[1];
        const double cs_scale = std::sqrt(2 * Lh * Fkk);
        const double jac = std::fabs(0.5 * (dj0 + dj1)) / cs_scale, jac_se = 0.5 * std::fabs(dj0 - dj1) / cs_scale;
        const double jac_rel = std::fabs(0.5 * (dj0 + dj1)) / std::fabs(truth);
        std::printf("    d/d(%s): method %.6e, truth %.6e (standard error %.1e%s, Richardson check %.1e); error %.3e %s, a shift of "
                    "%.1e sigma | %s %.1e | without the ring flow %.3e\n",
                    pnames[k], method, truth, se, se_ok ? "" : " TOO LARGE", rich, rel, pass ? "PASS" : "FAIL", shift,
                    k < 2 ? "fixed-sample truth vs moving-sample truth" : "exact column on the dense samples vs FD", rel_cross, rel_plain);
        std::printf("      Jacobian alone: error %.2e of the Cauchy-Schwarz scale (standard error %.1e), %.2e of the truth; %s | MAP bias "
                    "%+.3f sigma (floor %+.3f) %s\n",
                    jac, jac_se, jac_rel, jac <= 0.01 && jac_se <= 0.003 ? "PASS" : "FAIL", bias[k], floor_[k],
                    std::fabs(bias[k]) <= 0.1 ? "PASS" : "FAIL");
        char name[240];
        std::snprintf(name, sizeof name, "a = %.2f, i = %.0f deg, EHT 2017 M87 coverage: d(%s loss)/d(%s) vs FD of 2048^2-sample data",
                      sc.a, sc.incl / DEG, obs::product_name(p), pnames[k]);
        add_metric(reported(at_most(name, rel, 0.01, "relative",
                                    "reported, not gating: the total error mixes the forward model's quadrature error (method "
                                    "samples vs 2048^2, gated below as a MAP bias) with the Jacobian's (gated below); truth standard "
                                    "error " + num(se) + ", Richardson check " + num(rich) + "; as a shift of the maximum " +
                                        num(shift) + " posterior sigma")));
        std::snprintf(name, sizeof name, "a = %.2f, i = %.0f deg: d(%s loss)/d(%s) truth standard error (two jitter sets)", sc.a,
                      sc.incl / DEG, obs::product_name(p), pnames[k]);
        add_metric(reported(at_most(name, se, 0.003, "relative", "reported, not gating: the standard error of the total-gradient truth above")));
        std::snprintf(name, sizeof name,
                      "a = %.2f, i = %.0f deg, EHT 2017 M87 coverage: d(%s loss)/d(%s), the method's Jacobian with 2048^2 values vs FD, "
                      "per jitter set",
                      sc.a, sc.incl / DEG, obs::product_name(p), pnames[k]);
        add_metric(at_most(name, jac, 0.01, "of sqrt(2 L F_kk)",
                           "the Cauchy-Schwarz bound on |dL/dtheta_k|; relative to the truth " + num(jac_rel)));
        std::snprintf(name, sizeof name, "a = %.2f, i = %.0f deg: d(%s loss)/d(%s), Jacobian error standard error (two jitter sets)",
                      sc.a, sc.incl / DEG, obs::product_name(p), pnames[k]);
        add_metric(at_most(name, jac_se, 0.003, "of sqrt(2 L F_kk)"));
        std::snprintf(name, sizeof name,
                      "a = %.2f, i = %.0f deg, EHT 2017 M87 coverage, %s loss: MAP bias in %s with noiseless 2048^2 data at theta_0", sc.a,
                      sc.incl / DEG, obs::product_name(p), pnames[k]);
        add_metric(at_most(name, std::fabs(bias[k]), 0.1, "posterior sigma",
                           "maximum of the method's loss at theta_0 - F^-1 g, F the Gauss-Newton matrix; 2048^2 floor " + num(floor_[k])));
        if (k >= 2) {
          std::snprintf(name, sizeof name, "a = %.2f, i = %.0f deg: d(%s loss)/d(%s), exact column on the dense samples vs FD", sc.a,
                        sc.incl / DEG, obs::product_name(p), pnames[k]);
          add_metric(at_most(name, rel_cross, 1e-4, "relative"));
        }
        par_json += std::string(k ? ", " : "") + "{\"parameter\": " + str(pnames[k]) + ", \"method\": " + num(method) +
                    ", \"truth\": " + num(truth) + ", \"truth_per_seed\": [" + num(ts[0]) + ", " + num(ts[1]) +
                    "], \"truth_standard_error\": " + num(se) + ", \"truth_richardson_check\": " + num(rich) +
                    ", \"relative_error\": " + num(rel) + ", \"shift_posterior_sigma\": " + num(shift) +
                    ", \"cross_check\": " + num(rel_cross) + ", \"relative_error_without_ring_flow\": " + num(rel_plain) +
                    ", \"jacobian_error_of_cauchy_schwarz_scale\": " + num(jac) + ", \"jacobian_error_standard_error\": " + num(jac_se) +
                    ", \"jacobian_error_relative\": " + num(jac_rel) + ", \"map_bias_posterior_sigma\": " + num(bias[k]) +
                    ", \"map_bias_floor_posterior_sigma\": " + num(floor_[k]) + "}";
      }
      prod_json += std::string(prod_json.size() > 1 ? ", " : "") + "{\"product\": " + str(obs::product_name(p)) + ", \"loss\": " +
                   num(L0) + ", \"parameters\": " + par_json + "]}";
    }
    scenes_json += std::string(scenes_json.size() > 1 ? ", " : "") + "{\"spin\": " + num(sc.a) + ", \"inclination_deg\": " +
                   num(sc.incl / DEG) + ", \"A\": " + num(g0.A) + ", \"visibilities\": " + std::to_string(cov.vis.size()) +
                   ", \"visibilities_before_snr_cut\": " + std::to_string(cov_all.vis.size()) + ", \"closure_phases\": " +
                   std::to_string(cs.phases.size()) + ", \"log_closure_amplitudes\": " + std::to_string(cs.log_amps.size()) +
                   ", \"method_samples\": " + std::to_string(ls.size()) + ", \"visibility_kernel_ms\": " + num(vis_ms) +
                   ", \"products\": " + prod_json + "]}";
  }
  const std::string commit = shell("git rev-parse --short HEAD");
  const bool dirty = !shell("git status --porcelain -- . \":(exclude)validation/results\" \":(exclude)docs/benchmarks\"").empty();
  char date[32];
  const std::time_t now = std::time(nullptr);
  std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
  std::ofstream(out_path)
      << "{\n  \"check\": \"observables\",\n  \"title\": \"Step 6: interferometric observation model and data-domain loss gradients\",\n"
         "  \"description\": \"Kerr scenes and gradient method as gate 1 (validation/results/image-gradient-gate.json). Coverage: "
         "EHT 2017 stations (src/obs.h; positions from the ehtim array file, SEFDs illustrative), M87 J2000, an idealised 24 h "
         "track on 2017 Apr 11 (10 min scans of 300 s, elevation >= 10 deg, 228.1 GHz, 2 GHz bandwidth, eta_Q 0.88). Data: the "
         "2048^2-sample sky at (a + 0.04, i + 3 deg, 1.03 theta_g, PA + 0.1), total flux 0.6 Jy, no noise; visibilities below "
         "SNR 3 dropped. Losses: 1/2 chi^2 of complex visibilities, amplitudes (thermal sigma per component), and of minimal "
         "independent closure phases and log closure amplitudes with their full linearised covariance at the data. Truth: "
         "central differences of each loss on 2048^2-sample data, two jitter sets; for spin and inclination the dense samples "
         "move with the ring flow, xi = u +- h V(u) with the exact Jacobian of that finite map (so each side is an exact "
         "quadrature and photon-ring subrings do not flip between samples), Richardson of h = 3.2e-2 and 1.6e-2 (checked "
         "against 1.6e-2 and 8e-3), cross-checked against gate 1's fixed-sample truth on one set; theta_g and PA at 5e-5 "
         "relative, cross-checked by the exact columns on the dense samples. The truth standard error must be at most 0.3%. "
         "Each error is also given as the shift of the maximum in posterior standard deviations, |dg| / sqrt(F_kk), F the "
         "Gauss-Newton Fisher diagonal of that loss. That total error is reported but does not gate: it mixes two errors, "
         "which gate separately. (1) The Jacobian: the method's columns with each jitter set's own 2048^2 values in column 0, "
         "against that set's truth, as a fraction of the Cauchy-Schwarz bound sqrt(2 L F_kk) on |dL/dtheta_k| (at most 1%, "
         "standard error at most 0.3%); (2) the forward model: the MAP bias of the method's loss with noiseless data equal to "
         "the 2048^2 sky at theta_0, -F^-1 g with the full Gauss-Newton matrix, in posterior sigma (at most 0.1). Also: GPU "
         "visibility kernel vs the CPU direct sum, and the obs.h beam image vs gate 1's assemble.\",\n"
         "  \"pass\": "
      << (all_pass ? "true" : "false") << ",\n  \"metrics\": " << metrics_json << "],\n  \"gpu\": " << str(sys.gpu) << ", \"driver\": "
      << str(sys.driver) << ", \"nvrtc\": " << str(sys.nvrtc) << ", \"precision\": \"fp64\",\n  \"git\": {\"commit\": " << str(commit)
      << ", \"uncommitted_changes\": " << (dirty ? "true" : "false") << "}, \"date\": " << str(date) << ",\n  \"scenes\": " << scenes_json
      << "]\n}\n";
  std::printf("%s\nwrote %s\n", all_pass ? "OBSERVABLES PASSED" : "OBSERVABLES FAILED", out_path.c_str());
  return all_pass ? 0 : 1;
}

int run_observables_bias(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys,
                         const std::string& out_path) {
  // Phase 4 step 6, the forward model's MAP bias with a systematic error budget, and its dependence on the method's
  // sample count (for step 7's budget). Noiseless data: the 2048^2 sky at theta_0 (jitter set 1). The maximum of the
  // method's loss is at theta_0 - F^-1 g, F the full Gauss-Newton matrix of the method's columns; in posterior sigma,
  // sqrt((F^-1)_kk). Floor: the 512^2 method's Jacobian with jitter set 2's values as the model.
  // Gate (fixed before the run): f = 1%, 512^2 base, both base jitter sets, |bias| <= 0.1 sigma, and the floor <= 0.1 sigma.
  Gpu gpu(tracer, catalog);
  const double L = kSceneL;
  const int dense_n = 2048;
  const std::vector<int> base_ns = {128, 256, 512};
  const unsigned base_seeds[2] = {202u, 505u};
  const double f_sys[3] = {0.0, 0.01, 0.02};  // MODELLING CHOICE: fractional systematic budget; f = 1% gates
  const int f_gate = 1;
  struct Scene {
    double a, incl;
  };
  const std::vector<Scene> scenes = {{0.94, 60 * DEG}, {0.5, 30 * DEG}};
  const char* pnames[4] = {"spin", "inclination", "theta_g", "position angle"};
  const obs::Product products[4] = {obs::Product::Visibility, obs::Product::Amplitude, obs::Product::ClosurePhase,
                                    obs::Product::LogClosureAmp};
  std::vector<double> xi_dense, xi_dense2;
  double w_dense;
  stratified(L, dense_n, 1, 101u, xi_dense, w_dense);
  stratified(L, dense_n, 1, 707u, xi_dense2, w_dense);
  const std::vector<double> wd(xi_dense.size() / 2, w_dense);
  obs::TrackOptions to;
  to.jd0 = obs::julian_date(2017, 4, 11);
  const obs::Coverage cov_all = obs::uv_tracks(obs::eht2017(), obs::m87(), to);
  const double flux = 0.6, snr_cut = 3;  // as run_observables (labelled there)
  bool all_pass = true;
  std::string metrics_json = "[", scenes_json = "[";
  auto add_metric = [&](Metric m, bool gating) {
    m.gating = gating;
    metrics_json += std::string(metrics_json.size() > 1 ? ", " : "") + metric_json(m);
    all_pass = all_pass && (m.pass || !gating);
  };
  // MAP bias and posterior sigma per parameter for one loss.
  auto map_bias = [&](obs::Product p, const obs::Coverage& c, const obs::ClosureSets& cs, const std::vector<obs::cplx>& VJ,
                      const std::vector<obs::cplx>& D, double* bias, double* sig) {
    std::vector<double> g, F;
    obs::loss(p, c, cs, VJ, 5, D, &g, &F);
    std::vector<double> M(16);
    for (int k = 0; k < 4; k++)
      for (int l = 0; l < 4; l++) M[k * 4 + l] = F[(1 + k) * 5 + 1 + l];
    obs::cholesky(M, 4);
    auto solve = [&](const std::vector<double>& r) { return obs::backward_solve_t(M, 4, obs::forward_solve(M, 4, r)); };
    const std::vector<double> d = solve({g[1], g[2], g[3], g[4]});
    for (int k = 0; k < 4; k++) {
      std::vector<double> ek(4, 0.0);
      ek[k] = 1;
      sig[k] = std::sqrt(solve(ek)[k]);
      bias[k] = -d[k] / sig[k];
    }
  };
  for (const Scene& sc : scenes) {
    std::printf("scene a = %.2f, i = %.0f deg\n", sc.a, sc.incl / DEG);
    auto dense = [&](const std::vector<double>& xs) {
      return gpu.render_samples("kerr", scene_options(sc.a), scene_theta(sc.a, sc.incl), {}, xs, kSceneTaper, false, Precision::Double).I;
    };
    const std::vector<double> I_d1 = dense(xi_dense), I_d2 = dense(xi_dense2);
    double sum0 = 0;
    for (double v : I_d1) sum0 += v * w_dense;
    obs::Geometry g0{3.8, 0.4, 0};
    g0.A = flux / (g0.theta_g * g0.theta_g * sum0);
    auto values = [&](const std::vector<double>& xs, const std::vector<double>& I, const std::vector<double>& uv) {
      const std::vector<obs::cplx> VJ = gpu.visibilities(obs::linear_samples(g0, 0, xs, wd, I, {}, {}), uv);
      std::vector<obs::cplx> V(uv.size() / 2);
      for (size_t m = 0; m < V.size(); m++) V[m] = VJ[3 * m];
      return V;
    };
    const std::vector<obs::cplx> D_all = values(xi_dense, I_d1, cov_all.uv());
    obs::Coverage cov_th = cov_all;
    cov_th.vis.clear();
    std::vector<obs::cplx> D;
    for (size_t m = 0; m < cov_all.vis.size(); m++)
      if (std::abs(D_all[m]) >= snr_cut * cov_all.vis[m].sigma) {
        cov_th.vis.push_back(cov_all.vis[m]);
        D.push_back(D_all[m]);
      }
    const std::vector<double> uv = cov_th.uv();
    const std::vector<obs::cplx> V2 = values(xi_dense2, I_d2, uv);
    const obs::ClosureSets cs = obs::closure_sets(cov_th);
    obs::Coverage covs[3];
    for (int fi = 0; fi < 3; fi++) covs[fi] = obs::with_systematic(cov_th, D, f_sys[fi]);
    std::printf("  data: noiseless 2048^2 sky at theta_0, %.2f Jy, %zu visibilities with thermal SNR >= %.0f, %zu closure phases, %zu "
                "log closure amplitudes\n",
                flux, cov_th.vis.size(), snr_cut, cs.phases.size(), cs.log_amps.size());
    std::string runs_json = "[";
    std::vector<obs::cplx> VJ_ref;  // 512^2, base set 1: the floor's Jacobian
    for (int n : base_ns)
      for (int si = 0; si < 2; si++) {
        std::vector<double> xi_base;
        double w_base;
        stratified(L, n, 1, base_seeds[si], xi_base, w_base);
        std::printf("  base %d^2, jitter set %d:\n", n, si + 1);
        const MethodSky ms = method_sky(gpu, sc.a, sc.incl, xi_base, w_base);
        const obs::LinearSamples ls = obs::linear_samples(g0, 2, ms.xi_m, ms.w_m, ms.I_m, ms.dIf_m, ms.F_m, ms.pts, ms.coef);
        double vis_ms = 0;
        const std::vector<obs::cplx> VJ = gpu.visibilities(ls, uv, &vis_ms);
        if (n == 512 && si == 0) VJ_ref = VJ;
        double rms = 0;
        for (size_t m = 0; m < D.size(); m++) rms += std::norm(VJ[5 * m] - D[m]) / std::pow(cov_th.vis[m].sigma, 2) / D.size();
        std::printf("    visibilities: %.0f ms; method vs 2048^2 rms %.3f thermal sigma\n", vis_ms, std::sqrt(rms));
        std::string res_json = "[";
        for (int fi = 0; fi < 3; fi++)
          for (obs::Product p : products) {
            double bias[4], sig[4];
            map_bias(p, covs[fi], cs, VJ, D, bias, sig);
            const bool gate = n == 512 && fi == f_gate;
            std::printf("    f = %.0f%%, %-24s bias (sigma): %+.3f %+.3f %+.3f %+.3f | sigma: %.2e %.2e %.2e %.2e%s\n", 100 * f_sys[fi],
                        obs::product_name(p), bias[0], bias[1], bias[2], bias[3], sig[0], sig[1], sig[2], sig[3],
                        gate ? (std::max({std::fabs(bias[0]), std::fabs(bias[1]), std::fabs(bias[2]), std::fabs(bias[3])}) <= 0.1 ? "  PASS"
                                                                                                                                   : "  FAIL")
                             : "");
            for (int k = 0; k < 4; k++) {
              char name[260];
              std::snprintf(name, sizeof name,
                            "a = %.2f, i = %.0f deg, %s loss, %.0f%% systematic budget, %d^2 base (jitter set %d): MAP bias in %s", sc.a,
                            sc.incl / DEG, obs::product_name(p), 100 * f_sys[fi], n, si + 1, pnames[k]);
              add_metric(at_most(name, std::fabs(bias[k]), 0.1, "posterior sigma",
                                 "posterior sigma " + num(sig[k]) + (gate ? "" : "; reported, not gating")),
                         gate);
            }
            res_json += std::string(res_json.size() > 1 ? ", " : "") + "{\"systematic\": " + num(f_sys[fi]) + ", \"product\": " +
                        str(obs::product_name(p)) + ", \"bias_sigma\": [" + num(bias[0]) + ", " + num(bias[1]) + ", " + num(bias[2]) +
                        ", " + num(bias[3]) + "], \"posterior_sigma\": [" + num(sig[0]) + ", " + num(sig[1]) + ", " + num(sig[2]) +
                        ", " + num(sig[3]) + "]}";
          }
        runs_json += std::string(runs_json.size() > 1 ? ", " : "") + "{\"base\": " + std::to_string(n) + ", \"jitter_set\": " +
                     std::to_string(si + 1) + ", \"samples\": " + std::to_string(ms.I_m.size()) + ", \"edge_crossings\": " +
                     std::to_string(ms.ne) + ", \"method_s\": " + num(ms.method_s) + ", \"critical_curve_s\": " + num(ms.curve_s) +
                     ", \"base_s\": " + num(ms.base_s) + ", \"refinement_s\": " + num(ms.refine_s) + ", \"edge_term_s\": " +
                     num(ms.edge_s) + ", \"visibility_kernel_ms\": " + num(vis_ms) + ", \"rms_vs_2048_thermal_sigma\": " +
                     num(std::sqrt(rms)) + ", \"results\": " + res_json + "]}";
      }
    // Floor: the 2048^2 reference's own quadrature noise, set 2's values with the 512^2 Jacobian against set 1's data.
    std::vector<obs::cplx> VJf = VJ_ref;
    for (size_t m = 0; m < V2.size(); m++) VJf[5 * m] = V2[m];
    std::string floor_json = "[";
    for (int fi = 0; fi < 3; fi++)
      for (obs::Product p : products) {
        double bias[4], sig[4];
        map_bias(p, covs[fi], cs, VJf, D, bias, sig);
        std::printf("  2048^2 floor, f = %.0f%%, %-24s bias (sigma): %+.3f %+.3f %+.3f %+.3f\n", 100 * f_sys[fi], obs::product_name(p),
                    bias[0], bias[1], bias[2], bias[3]);
        for (int k = 0; k < 4; k++) {
          char name[260];
          std::snprintf(name, sizeof name, "a = %.2f, i = %.0f deg, %s loss, %.0f%% systematic budget: 2048^2 floor of the MAP bias in %s",
                        sc.a, sc.incl / DEG, obs::product_name(p), 100 * f_sys[fi], pnames[k]);
          add_metric(at_most(name, std::fabs(bias[k]), 0.1, "posterior sigma",
                             fi == f_gate ? "the reference must resolve the tolerance" : "reported, not gating"),
                     fi == f_gate);
        }
        floor_json += std::string(floor_json.size() > 1 ? ", " : "") + "{\"systematic\": " + num(f_sys[fi]) + ", \"product\": " +
                      str(obs::product_name(p)) + ", \"bias_sigma\": [" + num(bias[0]) + ", " + num(bias[1]) + ", " + num(bias[2]) +
                      ", " + num(bias[3]) + "]}";
      }
    scenes_json += std::string(scenes_json.size() > 1 ? ", " : "") + "{\"spin\": " + num(sc.a) + ", \"inclination_deg\": " +
                   num(sc.incl / DEG) + ", \"visibilities\": " + std::to_string(cov_th.vis.size()) + ", \"runs\": " + runs_json +
                   "], \"floor\": " + floor_json + "]}";
  }
  const std::string commit = shell("git rev-parse --short HEAD");
  const bool dirty = !shell("git status --porcelain -- . \":(exclude)validation/results\" \":(exclude)docs/benchmarks\"").empty();
  char date[32];
  const std::time_t now = std::time(nullptr);
  std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
  std::ofstream(out_path)
      << "{\n  \"check\": \"observables-bias\",\n  \"title\": \"Step 6: forward-model MAP bias with a systematic error budget\",\n"
         "  \"description\": \"Scenes, coverage and method as validation/results/observables.json. Noiseless data: the 2048^2-sample "
         "sky at theta_0 (jitter set 1), 0.6 Jy, thermal SNR >= 3. Noise: thermal plus a fractional systematic budget f |D| in "
         "quadrature, evaluated at the data (f = 0, 1%, 2%; a modelling choice). Bias: the maximum of the method's loss at "
         "theta_0 - F^-1 g, F the full Gauss-Newton matrix of the method's columns, in posterior sigma sqrt((F^-1)_kk). Methods: "
         "base 128^2, 256^2 and 512^2 with refinement, two base jitter sets each. Floor: the 512^2 Jacobian with jitter set 2's "
         "2048^2 values as the model. Gate (fixed before the run): f = 1%, 512^2, both jitter sets, |bias| <= 0.1 sigma, and the "
         "floor <= 0.1 sigma; everything else is reported.\",\n  \"pass\": "
      << (all_pass ? "true" : "false") << ",\n  \"metrics\": " << metrics_json << "],\n  \"gpu\": " << str(sys.gpu) << ", \"driver\": "
      << str(sys.driver) << ", \"nvrtc\": " << str(sys.nvrtc) << ", \"precision\": \"fp64\",\n  \"git\": {\"commit\": " << str(commit)
      << ", \"uncommitted_changes\": " << (dirty ? "true" : "false") << "}, \"date\": " << str(date) << ",\n  \"scenes\": " << scenes_json
      << "]\n}\n";
  std::printf("%s\nwrote %s\n", all_pass ? "OBSERVABLES BIAS PASSED" : "OBSERVABLES BIAS FAILED", out_path.c_str());
  return all_pass ? 0 : 1;
}


static MethodConfig node_config(int refine) {
  MethodConfig mc{true, false, 0.01};
  mc.refine = refine;
  return mc;
}

/**
 * Emulator tables from the fast method at every (a, i) node, on one base jitter set (seed 202) for all nodes (so their
 * jitter errors are correlated, not independent), q grid for |q| <= qmax (cycles per M). Default 2048^2 refined 2 x 2
 * (--sample-budget: about 0.03 sigma of MAP-bias jitter noise per set at 0.6 Jy and a 1% budget).
 * With cache_dir, each node's tables go to their own file there as soon as they are computed, and a node whose file is
 * already there (same grid, node and build parameters) is read instead of traced, so an interrupted build resumes.
 */
static obs::Emulator build_emulator(Gpu& gpu, const std::vector<double>& a_nodes, const std::vector<double>& i_nodes, double qmax,
                                    int base_n = 2048, int refine = 2, const std::string& cache_dir = "") {
  obs::Emulator em;
  em.grid = obs::FourierGrid::covering(kSceneL, qmax);
  em.a = a_nodes;
  em.inc = i_nodes;
  em.allocate();
  std::vector<double> xi;
  double w;
  stratified(kSceneL, base_n, 1, 202u, xi, w);
  const std::vector<double> guv = em.grid.uv();
  const obs::Geometry unit{1, 0, 1};
  const auto t0 = std::chrono::steady_clock::now();
  const double meta[3] = {double(base_n), double(refine), 202.0};
  size_t cached = 0;
  for (size_t ia = 0; ia < em.a.size(); ia++)
    for (size_t ii = 0; ii < em.inc.size(); ii++) {
      std::string node_path;
      if (!cache_dir.empty()) {
        char name[96];
        std::snprintf(name, sizeof name, "/node-a%.12f-i%.12f.bin", em.a[ia], em.inc[ii]);
        node_path = cache_dir + name;
        if (obs::load_emulator_node(em, ia, ii, meta, node_path)) {
          cached++;
          continue;
        }
      }
      std::printf("  node a = %.4f, i = %.2f deg (%zu of %zu)\n", em.a[ia], em.inc[ii] / DEG, em.node(ia, ii) + 1, em.a.size() * em.inc.size());
      const MethodSky ms = method_sky(gpu, em.a[ia], em.inc[ii], xi, w, node_config(refine));
      const obs::LinearSamples ls =
          obs::deconvolve(obs::linear_samples(unit, 2, ms.xi_m, ms.w_m, ms.I_m, ms.dIf_m, ms.F_m, ms.pts, ms.coef), em.grid.kb);
      const std::vector<obs::cplx> T = gpu.visibilities(ls, guv);
      for (size_t j = 0; j < em.grid.size(); j++)
        for (int k = 0; k < 3; k++) em.table(ia, ii, k)[j] = T[5 * j + k];
      if (!node_path.empty()) obs::save_emulator_node(em, ia, ii, meta, node_path);
    }
  em.cross_derivatives();
  std::printf("  emulator: %zu nodes (%zu read from the cache), %d x %d q grid, %.0f s\n", em.a.size() * em.inc.size(), cached, em.grid.n(),
              em.grid.n(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return em;
}

int run_emulator_check(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys, const std::string& out_path) {
  // Phase 4 step 7: the emulator on a 4 x 4 patch of nodes around each scene (spin nodes 0.25 apart in log(1 - a),
  // inclination 5 deg; 2048^2 refined 2 x 2), against the direct method (same configuration) at a test point in the
  // central cell, so that every corner's cross derivative is central. Visibilities in thermal sigma and the f = 1% MAP
  // bias with noiseless 2048^2 data at the test point; the difference of two biases is, to first order, independent of
  // the data. Gate (run 2, fixed before it): visibilities within 0.01 sigma rms (twice the 2048^2 jitter noise, 0.002-0.005
  // sigma) and every MAP bias within 0.05 sigma of the direct method's. Reported: the direct method's own spread between
  // two base jitter sets at the test point, and the emulator's evaluation time.
  // Run 1 (3 x 3 patch, 512^2 nodes, test cell on the patch edge; 2026-11-10) failed: visibilities 0.024 / 0.078 sigma, MAP
  // biases up to 0.25 / 0.52 sigma from the direct method's, at the 512^2 jitter noise (two sets differ by up to 0.25 sigma).
  Gpu gpu(tracer, catalog);
  obs::TrackOptions to;
  to.jd0 = obs::julian_date(2017, 4, 11);
  const obs::Coverage cov_all = obs::uv_tracks(obs::eht2017(), obs::m87(), to);
  const double qmax = 6 * obs::UAS * 1e10;  // theta_g <= 6 uas/M, baselines <= 10 G lambda
  const char* pnames[4] = {"spin", "inclination", "theta_g", "position angle"};
  const obs::Product products[4] = {obs::Product::Visibility, obs::Product::Amplitude, obs::Product::ClosurePhase,
                                    obs::Product::LogClosureAmp};
  struct Case {
    double a0, i0, at, it;
  };
  const std::vector<Case> cases = {{0.94, 60 * DEG, 1 - 0.06 * std::exp(0.05), 61 * DEG}, {0.5, 30 * DEG, 1 - 0.5 * std::exp(0.05), 31 * DEG}};
  bool all_pass = true;
  std::string metrics_json = "[";
  auto add_metric = [&](const Metric& m) {
    metrics_json += std::string(metrics_json.size() > 1 ? ", " : "") + metric_json(m);
    all_pass = all_pass && (m.pass || !m.gating);
  };
  auto map_bias = [&](obs::Product p, const obs::Coverage& c, const obs::ClosureSets& cs, const std::vector<obs::cplx>& VJ,
                      const std::vector<obs::cplx>& D, double* bias) {
    std::vector<double> g, F;
    obs::loss(p, c, cs, VJ, 5, D, &g, &F);
    std::vector<double> M(16);
    for (int k = 0; k < 4; k++)
      for (int l = 0; l < 4; l++) M[k * 4 + l] = F[(1 + k) * 5 + 1 + l];
    obs::cholesky(M, 4);
    auto solve = [&](const std::vector<double>& r) { return obs::backward_solve_t(M, 4, obs::forward_solve(M, 4, r)); };
    const std::vector<double> d = solve({g[1], g[2], g[3], g[4]});
    for (int k = 0; k < 4; k++) {
      std::vector<double> ek(4, 0.0);
      ek[k] = 1;
      bias[k] = -d[k] / std::sqrt(solve(ek)[k]);
    }
  };
  std::vector<double> xi_base, xi_base2, xi_dense;
  double w_base, w_dense;
  stratified(kSceneL, 2048, 1, 202u, xi_base, w_base);
  stratified(kSceneL, 2048, 1, 505u, xi_base2, w_base);
  stratified(kSceneL, 2048, 1, 101u, xi_dense, w_dense);
  const std::vector<double> wd(xi_dense.size() / 2, w_dense);
  for (const Case& c : cases) {
    std::printf("patch around a = %.2f, i = %.0f deg; test point a = %.3f, i = %.1f deg\n", c.a0, c.i0 / DEG, c.at, c.it / DEG);
    const double x0 = std::log(1 - c.a0);
    const std::vector<double> an = {1 - std::exp(x0 + 0.375), 1 - std::exp(x0 + 0.125), 1 - std::exp(x0 - 0.125), 1 - std::exp(x0 - 0.375)};
    const std::vector<double> in = {c.i0 - 7.5 * DEG, c.i0 - 2.5 * DEG, c.i0 + 2.5 * DEG, c.i0 + 7.5 * DEG};
    const obs::Emulator em = build_emulator(gpu, an, in, qmax);
    // Data: noiseless 2048^2 sky at the test point; A fixed by 0.6 Jy there.
    const std::vector<double> I_d = gpu.render_samples("kerr", fast_scene_options(c.at), scene_theta(c.at, c.it), {}, xi_dense, kSceneTaper,
                                                       false, Precision::Double).I;
    double sum0 = 0;
    for (double v : I_d) sum0 += v * w_dense;
    obs::Geometry g0{3.8, 0.4, 0};
    g0.A = 0.6 / (g0.theta_g * g0.theta_g * sum0);
    std::vector<obs::cplx> D_all;
    {
      const std::vector<double> uv_all = cov_all.uv();
      const std::vector<obs::cplx> VJ = gpu.visibilities(obs::linear_samples(g0, 0, xi_dense, wd, I_d, {}, {}), uv_all);
      for (size_t m = 0; m < uv_all.size() / 2; m++) D_all.push_back(VJ[3 * m]);
    }
    obs::Coverage cov_th = cov_all;
    cov_th.vis.clear();
    std::vector<obs::cplx> D;
    for (size_t m = 0; m < cov_all.vis.size(); m++)
      if (std::abs(D_all[m]) >= 3 * cov_all.vis[m].sigma) {
        cov_th.vis.push_back(cov_all.vis[m]);
        D.push_back(D_all[m]);
      }
    const obs::Coverage cov = obs::with_systematic(cov_th, D, 0.01);
    const obs::ClosureSets cs = obs::closure_sets(cov_th);
    const std::vector<double> uv = cov.uv();
    // Direct fast method at the test point, same base.
    std::printf("  direct method at the test point:\n");
    const MethodSky ms = method_sky(gpu, c.at, c.it, xi_base, w_base, node_config(2));
    const std::vector<obs::cplx> Vd =
        gpu.visibilities(obs::linear_samples(g0, 2, ms.xi_m, ms.w_m, ms.I_m, ms.dIf_m, ms.F_m, ms.pts, ms.coef), uv);
    std::printf("  direct method at the test point, second base jitter set:\n");
    const MethodSky ms2 = method_sky(gpu, c.at, c.it, xi_base2, w_base, node_config(2));
    const std::vector<obs::cplx> Vd2 =
        gpu.visibilities(obs::linear_samples(g0, 2, ms2.xi_m, ms2.w_m, ms2.I_m, ms2.dIf_m, ms2.F_m, ms2.pts, ms2.coef), uv);
    std::vector<obs::cplx> Ve;
    const auto te = std::chrono::steady_clock::now();
    const bool ok = em.eval(c.at, c.it, g0, uv, Ve);
    const double eval_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - te).count();
    if (!ok) {
      std::printf("  emulator eval failed (outside its grid)\n");
      return 1;
    }
    double e_val = 0, e_col[4] = {0, 0, 0, 0}, r_col[4] = {0, 0, 0, 0};
    for (size_t m = 0; m < uv.size() / 2; m++) {
      e_val += std::norm(Ve[5 * m] - Vd[5 * m]) / std::pow(cov.vis[m].sigma, 2);
      for (int k = 0; k < 4; k++) {
        e_col[k] += std::norm(Ve[5 * m + 1 + k] - Vd[5 * m + 1 + k]);
        r_col[k] += std::norm(Vd[5 * m + 1 + k]);
      }
    }
    e_val = std::sqrt(e_val / (uv.size() / 2));
    std::printf("  emulator vs direct: visibilities %.3f sigma (f = 1%%); columns (relative rms) spin %.1e, inclination %.1e, theta_g %.1e, "
                "PA %.1e; emulator evaluation %.1f ms for %zu visibilities (CPU, one thread)\n",
                e_val, std::sqrt(e_col[0] / r_col[0]), std::sqrt(e_col[1] / r_col[1]), std::sqrt(e_col[2] / r_col[2]),
                std::sqrt(e_col[3] / r_col[3]), eval_ms, uv.size() / 2);
    const std::string sname = "a = " + num(c.at) + ", i = " + num(c.it / DEG) + " deg (patch around a = " + num(c.a0) + "): ";
    double e_self = 0;
    for (size_t m = 0; m < uv.size() / 2; m++) e_self += std::norm(Vd2[5 * m] - Vd[5 * m]) / std::pow(cov.vis[m].sigma, 2);
    e_self = std::sqrt(e_self / (uv.size() / 2));
    std::printf("  direct method, base jitter set 1 vs 2: visibilities %.3f sigma\n", e_self);
    add_metric(at_most(sname + "emulator vs direct method, visibilities (rms, 1% systematic budget)", e_val, 0.01, "sigma",
                       "emulator evaluation " + num(eval_ms) + " ms for " + std::to_string(uv.size() / 2) + " visibilities"));
    for (obs::Product p : products) {
      double bd[4], be[4], b2[4];
      map_bias(p, cov, cs, Vd, D, bd);
      map_bias(p, cov, cs, Ve, D, be);
      map_bias(p, cov, cs, Vd2, D, b2);
      std::printf("    %-24s MAP bias direct %+.3f %+.3f %+.3f %+.3f | emulator %+.3f %+.3f %+.3f %+.3f | direct, set 2 %+.3f %+.3f %+.3f %+.3f\n",
                  obs::product_name(p), bd[0], bd[1], bd[2], bd[3], be[0], be[1], be[2], be[3], b2[0], b2[1], b2[2], b2[3]);
      for (int k = 0; k < 4; k++)
        add_metric(at_most(sname + obs::product_name(p) + " loss: MAP bias in " + pnames[k] + ", emulator minus direct", std::fabs(be[k] - bd[k]),
                           0.05, "posterior sigma", "direct " + num(bd[k]) + ", emulator " + num(be[k]) + ", direct with jitter set 2 " + num(b2[k])));
    }
  }
  const std::string commit = shell("git rev-parse --short HEAD");
  const bool dirty = !shell("git status --porcelain -- . \":(exclude)validation/results\" \":(exclude)docs/benchmarks\"").empty();
  char date[32];
  const std::time_t now = std::time(nullptr);
  std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
  std::ofstream(out_path) << "{\n  \"check\": \"emulator\",\n  \"title\": \"Step 7: (a, i) emulator of the method's visibilities on a patch\",\n"
                             "  \"description\": \"src/obs.h Emulator: Kaiser-Bessel Fourier tables (W = 14, 2x oversampled) of the fast method "
                             "(MethodConfig, 2048^2 base seed 202 refined 2 x 2) at 4 x 4 (a, i) nodes, spin 0.25 apart in log(1 - a), "
                             "inclination 5 deg, bicubic Hermite in (a, i). Against the direct method (same configuration) at a test point in the "
                             "central cell; EHT 2017 M87 coverage, 0.6 Jy, thermal SNR >= 3, 1% systematic budget, noiseless 2048^2 data at the "
                             "test point. Gate: visibilities <= 0.01 sigma rms, every MAP bias within 0.05 sigma of the direct method's. The "
                             "direct method with a second base jitter set is reported in each note.\",\n  \"pass\": "
                          << (all_pass ? "true" : "false") << ",\n  \"metrics\": " << metrics_json << "],\n  \"gpu\": " << str(sys.gpu)
                          << ", \"driver\": " << str(sys.driver) << ", \"nvrtc\": " << str(sys.nvrtc)
                          << ", \"precision\": \"fp64\",\n  \"git\": {\"commit\": " << str(commit)
                          << ", \"uncommitted_changes\": " << (dirty ? "true" : "false") << "}, \"date\": " << str(date) << "\n}\n";
  std::printf("%s\nwrote %s\n", all_pass ? "EMULATOR CHECK PASSED" : "EMULATOR CHECK FAILED", out_path.c_str());
  return all_pass ? 0 : 1;
}

int run_sample_budget(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog) {
  // Phase 4 step 7: how the method's jitter noise falls with the base size, for the emulator's per-node budget. Fast
  // method at the emulator check's test points with base 512^2 / 1024^2 / 2048^2 (refinement 8 / 4 / 2, the same
  // effective 4096^2 in flagged cells), two base jitter sets each: rms visibility difference between the sets, and the
  // difference of their f = 1% MAP biases, -F^-1 J^T Sigma^-1 (V_1 - V_2) to first order (independent of the data, so
  // the 2048^2 reference's own floor does not limit it).
  Gpu gpu(tracer, catalog);
  obs::TrackOptions to;
  to.jd0 = obs::julian_date(2017, 4, 11);
  const obs::Coverage cov_all = obs::uv_tracks(obs::eht2017(), obs::m87(), to);
  const obs::Product products[4] = {obs::Product::Visibility, obs::Product::Amplitude, obs::Product::ClosurePhase,
                                    obs::Product::LogClosureAmp};
  struct Pt {
    double a, incl;
  };
  for (const Pt& pt : {Pt{0.93, 58 * DEG}, Pt{0.56, 32 * DEG}}) {
    std::printf("point a = %.2f, i = %.0f deg\n", pt.a, pt.incl / DEG);
    obs::Geometry g0{3.8, 0.4, 0};
    std::vector<obs::cplx> V[3][2];
    obs::Coverage cov;
    std::vector<double> uv;
    for (int b = 0; b < 3; b++) {
      const int n = 512 << b, refine = 8 >> b;
      for (int sd = 0; sd < 2; sd++) {
        std::vector<double> xi;
        double w;
        stratified(kSceneL, n, 1, sd ? 505u : 202u, xi, w);
        MethodConfig mc{true, false, 0.01};
        mc.refine = refine;
        std::printf("  base %d^2, refinement %d, jitter set %d:\n", n, refine, sd + 1);
        const MethodSky ms = method_sky(gpu, pt.a, pt.incl, xi, w, mc);
        if (g0.A == 0) {
          double s = 0;
          for (size_t k = 0; k < ms.I_m.size(); k++) s += ms.I_m[k] * ms.w_m[k];
          g0.A = 0.6 / (g0.theta_g * g0.theta_g * s);
          // coverage: thermal SNR >= 3 on this first model, then the 1% budget
          const std::vector<double> uv_all = cov_all.uv();
          const std::vector<obs::cplx> VJ =
              gpu.visibilities(obs::linear_samples(g0, 0, ms.xi_m, ms.w_m, ms.I_m, {}, {}), uv_all);
          obs::Coverage th = cov_all;
          th.vis.clear();
          std::vector<obs::cplx> D;
          for (size_t m = 0; m < cov_all.vis.size(); m++)
            if (std::abs(VJ[3 * m]) >= 3 * cov_all.vis[m].sigma) {
              th.vis.push_back(cov_all.vis[m]);
              D.push_back(VJ[3 * m]);
            }
          cov = obs::with_systematic(th, D, 0.01);
          uv = cov.uv();
        }
        V[b][sd] = gpu.visibilities(obs::linear_samples(g0, 2, ms.xi_m, ms.w_m, ms.I_m, ms.dIf_m, ms.F_m, ms.pts, ms.coef), uv);
      }
      const obs::ClosureSets cs = obs::closure_sets(cov);
      double e = 0;
      for (size_t m = 0; m < uv.size() / 2; m++) e += std::norm(V[b][0][5 * m] - V[b][1][5 * m]) / std::pow(cov.vis[m].sigma, 2);
      std::printf("  base %d^2: jitter set 1 vs 2, visibilities %.3f sigma rms; MAP-bias difference (sigma, spin inclination theta_g PA):\n",
                  n, std::sqrt(e / (uv.size() / 2)));
      for (obs::Product p : products) {
        // data = set 2's model: the bias of set 1 relative to set 2, -F^-1 g
        std::vector<double> g, F;
        obs::loss(p, cov, cs, V[b][0], 5, std::vector<obs::cplx>([&] {
                    std::vector<obs::cplx> D2(uv.size() / 2);
                    for (size_t m = 0; m < D2.size(); m++) D2[m] = V[b][1][5 * m];
                    return D2;
                  }()),
                  &g, &F);
        std::vector<double> M(16);
        for (int k = 0; k < 4; k++)
          for (int l = 0; l < 4; l++) M[k * 4 + l] = F[(1 + k) * 5 + 1 + l];
        obs::cholesky(M, 4);
        auto solve = [&](const std::vector<double>& r) { return obs::backward_solve_t(M, 4, obs::forward_solve(M, 4, r)); };
        const std::vector<double> d = solve({g[1], g[2], g[3], g[4]});
        double bias[4];
        for (int k = 0; k < 4; k++) {
          std::vector<double> ek(4, 0.0);
          ek[k] = 1;
          bias[k] = -d[k] / std::sqrt(solve(ek)[k]);
        }
        std::printf("    %-24s %+.3f %+.3f %+.3f %+.3f\n", obs::product_name(p), bias[0], bias[1], bias[2], bias[3]);
      }
    }
  }
  return 0;
}

/** MAP bias -F^-1 g of a loss in posterior sigma per parameter (full Gauss-Newton matrix of VJ's columns). */
static void map_bias_sigma(obs::Product p, const obs::Coverage& c, const obs::ClosureSets& cs, const std::vector<obs::cplx>& VJ,
                           const std::vector<obs::cplx>& D, double* bias) {
  std::vector<double> g, F;
  obs::loss(p, c, cs, VJ, 5, D, &g, &F);
  std::vector<double> M(16);
  for (int k = 0; k < 4; k++)
    for (int l = 0; l < 4; l++) M[k * 4 + l] = F[(1 + k) * 5 + 1 + l];
  obs::cholesky(M, 4);
  auto solve = [&](const std::vector<double>& r) { return obs::backward_solve_t(M, 4, obs::forward_solve(M, 4, r)); };
  const std::vector<double> d = solve({g[1], g[2], g[3], g[4]});
  for (int k = 0; k < 4; k++) {
    std::vector<double> ek(4, 0.0);
    ek[k] = 1;
    bias[k] = -d[k] / std::sqrt(solve(ek)[k]);
  }
}

int run_emulator_spacing(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const std::string& save_dir) {
  // Phase 4 step 7: which direction needs denser emulator nodes? The emulator check's first patch (a = 0.94, i = 60 deg;
  // run 2 at spin 0.25 in log(1 - a) and 5 deg: 0.013 sigma vs the direct method, whose own jitter spread is 0.002) rebuilt
  // with inclination 2.5 deg, then with spin 0.125, against the same direct run at the same test point. Each emulator
  // is saved to save_dir.
  Gpu gpu(tracer, catalog);
  obs::TrackOptions to;
  to.jd0 = obs::julian_date(2017, 4, 11);
  const obs::Coverage cov_all = obs::uv_tracks(obs::eht2017(), obs::m87(), to);
  const double qmax = 6 * obs::UAS * 1e10;
  const obs::Product products[4] = {obs::Product::Visibility, obs::Product::Amplitude, obs::Product::ClosurePhase,
                                    obs::Product::LogClosureAmp};
  const double a0 = 0.94, i0 = 60 * DEG, x0 = std::log(1 - a0), at = 1 - 0.06 * std::exp(0.05), it = 61 * DEG;
  std::vector<double> xi_base, xi_dense;
  double w_base, w_dense;
  stratified(kSceneL, 2048, 1, 202u, xi_base, w_base);
  stratified(kSceneL, 2048, 1, 101u, xi_dense, w_dense);
  const std::vector<double> wd(xi_dense.size() / 2, w_dense);
  const std::vector<double> I_d =
      gpu.render_samples("kerr", fast_scene_options(at), scene_theta(at, it), {}, xi_dense, kSceneTaper, false, Precision::Double).I;
  double sum0 = 0;
  for (double v : I_d) sum0 += v * w_dense;
  obs::Geometry g0{3.8, 0.4, 0};
  g0.A = 0.6 / (g0.theta_g * g0.theta_g * sum0);
  std::vector<obs::cplx> D_all;
  {
    const std::vector<double> uv_all = cov_all.uv();
    const std::vector<obs::cplx> VJ = gpu.visibilities(obs::linear_samples(g0, 0, xi_dense, wd, I_d, {}, {}), uv_all);
    for (size_t m = 0; m < uv_all.size() / 2; m++) D_all.push_back(VJ[3 * m]);
  }
  obs::Coverage cov_th = cov_all;
  cov_th.vis.clear();
  std::vector<obs::cplx> D;
  for (size_t m = 0; m < cov_all.vis.size(); m++)
    if (std::abs(D_all[m]) >= 3 * cov_all.vis[m].sigma) {
      cov_th.vis.push_back(cov_all.vis[m]);
      D.push_back(D_all[m]);
    }
  const obs::Coverage cov = obs::with_systematic(cov_th, D, 0.01);
  const obs::ClosureSets cs = obs::closure_sets(cov_th);
  const std::vector<double> uv = cov.uv();
  std::printf("direct method at a = %.4f, i = %.1f deg:\n", at, it / DEG);
  const MethodSky ms = method_sky(gpu, at, it, xi_base, w_base, node_config(2));
  const std::vector<obs::cplx> Vd =
      gpu.visibilities(obs::linear_samples(g0, 2, ms.xi_m, ms.w_m, ms.I_m, ms.dIf_m, ms.F_m, ms.pts, ms.coef), uv);
  struct Layout {
    const char* name;
    double dx, di;
  };
  for (const Layout& L : {Layout{"inclination 2.5 deg, spin 0.25", 0.25, 2.5 * DEG}, Layout{"inclination 5 deg, spin 0.125", 0.125, 5 * DEG}}) {
    std::printf("layout %s:\n", L.name);
    const std::vector<double> an = {1 - std::exp(x0 + 1.5 * L.dx), 1 - std::exp(x0 + 0.5 * L.dx), 1 - std::exp(x0 - 0.5 * L.dx),
                                    1 - std::exp(x0 - 1.5 * L.dx)};
    const std::vector<double> in = {i0 - 1.5 * L.di, i0 - 0.5 * L.di, i0 + 0.5 * L.di, i0 + 1.5 * L.di};
    const obs::Emulator em = build_emulator(gpu, an, in, qmax);
    const std::string path = save_dir + "/emulator-spacing-" + std::to_string(int(L.dx * 1000)) + "-" + std::to_string(int(L.di / DEG * 10)) + ".bin";
    obs::save_emulator(em, path);
    std::vector<obs::cplx> Ve;
    if (!em.eval(at, it, g0, uv, Ve)) {
      std::printf("  test point outside the emulator\n");
      return 1;
    }
    double e_val = 0;
    for (size_t m = 0; m < uv.size() / 2; m++) e_val += std::norm(Ve[5 * m] - Vd[5 * m]) / std::pow(cov.vis[m].sigma, 2);
    std::printf("  saved %s; emulator vs direct: visibilities %.4f sigma\n", path.c_str(), std::sqrt(e_val / (uv.size() / 2)));
    for (obs::Product p : products) {
      double bd[4], be[4];
      map_bias_sigma(p, cov, cs, Vd, D, bd);
      map_bias_sigma(p, cov, cs, Ve, D, be);
      std::printf("    %-24s MAP bias, emulator minus direct: %+.3f %+.3f %+.3f %+.3f\n", obs::product_name(p), be[0] - bd[0], be[1] - bd[1],
                  be[2] - bd[2], be[3] - bd[3]);
    }
  }
  return 0;
}

int run_emulator_midcell(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const std::string& dir, bool axes) {
  // Phase 4 step 7: --emulator-spacing put its test point a tenth of a cell from a node in the densified direction, so it
  // did not see that direction's mid-cell error. The saved 2.5 deg / 0.25 emulator (dir/emulator-spacing-250-25.bin) is
  // tested at the central cell's centre and two other points, each with its own noiseless 2048^2 data and a direct run
  // (2048^2 refined 2 x 2, base seed 202). Gate as in --emulator-check: visibilities <= 0.01 sigma rms, every MAP bias
  // within 0.05 sigma of the direct method's.
  // With axes (--emulator-axes): points on a spin node (inclination interpolation only) and on inclination nodes (spin
  // interpolation only), where the cross term f_ai has zero weight, to split the mid-cell error by direction.
  Gpu gpu(tracer, catalog);
  const obs::Emulator em = obs::load_emulator(dir + "/emulator-spacing-250-25.bin");
  obs::TrackOptions to;
  to.jd0 = obs::julian_date(2017, 4, 11);
  const obs::Coverage cov_all = obs::uv_tracks(obs::eht2017(), obs::m87(), to);
  const obs::Product products[4] = {obs::Product::Visibility, obs::Product::Amplitude, obs::Product::ClosurePhase,
                                    obs::Product::LogClosureAmp};
  const double x0 = std::log(1 - 0.94);
  std::vector<double> xi_base, xi_dense;
  double w_base, w_dense;
  stratified(kSceneL, 2048, 1, 202u, xi_base, w_base);
  stratified(kSceneL, 2048, 1, 101u, xi_dense, w_dense);
  const std::vector<double> wd(xi_dense.size() / 2, w_dense);
  struct Point {
    double dx, i;  // log(1 - a) - x0, inclination
    const char* where;
  };
  const std::vector<Point> points =
      axes ? std::vector<Point>{{-0.125, 60 * DEG, "spin node, inclination t = 0.5"},
                                {0, 58.75 * DEG, "spin t = 0.5, inclination node"},
                                {0, 61.25 * DEG, "spin t = 0.5, the other inclination node"}}
           : std::vector<Point>{{0, 60 * DEG, "cell centre (spin t = 0.5, inclination t = 0.5)"},
                                {0.05, 60 * DEG, "spin t = 0.7, inclination t = 0.5"},
                                {-0.0625, 59.375 * DEG, "spin t = 0.25, inclination t = 0.25"}};
  bool all_pass = true;
  for (const Point& P : points) {
    const double at = 1 - std::exp(x0 + P.dx), it = P.i;
    std::printf("test point a = %.4f, i = %.3f deg (%s):\n", at, it / DEG, P.where);
    const std::vector<double> I_d =
        gpu.render_samples("kerr", fast_scene_options(at), scene_theta(at, it), {}, xi_dense, kSceneTaper, false, Precision::Double).I;
    double sum0 = 0;
    for (double v : I_d) sum0 += v * w_dense;
    obs::Geometry g0{3.8, 0.4, 0};
    g0.A = 0.6 / (g0.theta_g * g0.theta_g * sum0);
    std::vector<obs::cplx> D_all;
    {
      const std::vector<double> uv_all = cov_all.uv();
      const std::vector<obs::cplx> VJ = gpu.visibilities(obs::linear_samples(g0, 0, xi_dense, wd, I_d, {}, {}), uv_all);
      for (size_t m = 0; m < uv_all.size() / 2; m++) D_all.push_back(VJ[3 * m]);
    }
    obs::Coverage cov_th = cov_all;
    cov_th.vis.clear();
    std::vector<obs::cplx> D;
    for (size_t m = 0; m < cov_all.vis.size(); m++)
      if (std::abs(D_all[m]) >= 3 * cov_all.vis[m].sigma) {
        cov_th.vis.push_back(cov_all.vis[m]);
        D.push_back(D_all[m]);
      }
    const obs::Coverage cov = obs::with_systematic(cov_th, D, 0.01);
    const obs::ClosureSets cs = obs::closure_sets(cov_th);
    const std::vector<double> uv = cov.uv();
    const MethodSky ms = method_sky(gpu, at, it, xi_base, w_base, node_config(2));
    const std::vector<obs::cplx> Vd =
        gpu.visibilities(obs::linear_samples(g0, 2, ms.xi_m, ms.w_m, ms.I_m, ms.dIf_m, ms.F_m, ms.pts, ms.coef), uv);
    std::vector<obs::cplx> Ve;
    if (!em.eval(at, it, g0, uv, Ve)) {
      std::printf("  test point outside the emulator\n");
      return 1;
    }
    double e_val = 0;
    for (size_t m = 0; m < uv.size() / 2; m++) e_val += std::norm(Ve[5 * m] - Vd[5 * m]) / std::pow(cov.vis[m].sigma, 2);
    e_val = std::sqrt(e_val / (uv.size() / 2));
    double worst = 0;
    std::printf("  emulator vs direct: visibilities %.4f sigma\n", e_val);
    for (obs::Product p : products) {
      double bd[4], be[4];
      map_bias_sigma(p, cov, cs, Vd, D, bd);
      map_bias_sigma(p, cov, cs, Ve, D, be);
      for (int k = 0; k < 4; k++) worst = std::max(worst, std::abs(be[k] - bd[k]));
      std::printf("    %-24s MAP bias, emulator minus direct: %+.3f %+.3f %+.3f %+.3f\n", obs::product_name(p), be[0] - bd[0], be[1] - bd[1],
                  be[2] - bd[2], be[3] - bd[3]);
    }
    const bool pass = e_val <= 0.01 && worst <= 0.05;
    all_pass = all_pass && pass;
    std::printf("  worst MAP-bias difference %.3f sigma: %s\n", worst, pass ? "pass" : "FAIL");
  }
  std::printf("%s\n", all_pass ? "all points pass" : "some points FAIL");
  return all_pass ? 0 : 1;
}

int run_emulator_verify(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const std::string& dir, double a0, double i0_deg) {
  // Phase 4 step 7: the a = 0.94, i = 60 deg patch with both directions densified (spin 0.125 in log(1 - a), inclination
  // 2.5 deg; 4 x 4 nodes, 2048^2 refined 2 x 2, base seed 202), saved to dir/emulator-verify-125-25.bin (loaded if it is
  // already there). Tested at three points of the central cell (centre and two off-centre points), each with its own
  // noiseless 2048^2 data, against the mean of two direct runs (base seeds 202 and 505), since a single direct run carries
  // a few thousandths of sigma of jitter noise (--emulator-scan-spin). Gate as in --emulator-check: visibilities <= 0.01
  // sigma rms, every MAP bias within 0.05 sigma of the reference's.
  // The patch centre is (a0, i0_deg): --emulator-verify a = 0.94, i = 60 deg; -low a = 0.5, i = 30; -high a = 0.98, i = 20.
  // Nodes are cached in dir/nodes-verify-125-25<tag>, so an interrupted build resumes.
  Gpu gpu(tracer, catalog);
  obs::TrackOptions to;
  to.jd0 = obs::julian_date(2017, 4, 11);
  const obs::Coverage cov_all = obs::uv_tracks(obs::eht2017(), obs::m87(), to);
  const double qmax = 6 * obs::UAS * 1e10;
  const obs::Product products[4] = {obs::Product::Visibility, obs::Product::Amplitude, obs::Product::ClosurePhase,
                                    obs::Product::LogClosureAmp};
  const double x0 = std::log(1 - a0), i0 = i0_deg * DEG, dx = 0.125, di = 2.5 * DEG;
  const std::string tag = a0 == 0.94 ? std::string() : "-a" + std::to_string(std::lround(a0 * 100));
  const std::string path = dir + "/emulator-verify-125-25" + tag + ".bin", cache = dir + "/nodes-verify-125-25" + tag;
  std::filesystem::create_directories(cache);
  obs::Emulator em;
  if (std::ifstream(path, std::ios::binary).good()) {
    em = obs::load_emulator(path);
    std::printf("loaded %s\n", path.c_str());
  } else {
    const std::vector<double> an = {1 - std::exp(x0 + 1.5 * dx), 1 - std::exp(x0 + 0.5 * dx), 1 - std::exp(x0 - 0.5 * dx),
                                    1 - std::exp(x0 - 1.5 * dx)};
    const std::vector<double> in = {i0 - 1.5 * di, i0 - 0.5 * di, i0 + 0.5 * di, i0 + 1.5 * di};
    em = build_emulator(gpu, an, in, qmax, 2048, 2, cache);
    obs::save_emulator(em, path);
    std::printf("saved %s\n", path.c_str());
  }
  std::vector<double> xi_1, xi_2, xi_dense;
  double w_base, w_dense;
  stratified(kSceneL, 2048, 1, 202u, xi_1, w_base);
  stratified(kSceneL, 2048, 1, 505u, xi_2, w_base);
  stratified(kSceneL, 2048, 1, 101u, xi_dense, w_dense);
  const std::vector<double> wd(xi_dense.size() / 2, w_dense);
  struct Point {
    double x, i;  // log(1 - a) - x0, inclination
    const char* where;
  };
  const Point points[3] = {{0, i0, "cell centre (spin t = 0.5, inclination t = 0.5)"},
                           {0.25 * dx, i0 - 0.25 * di, "spin t = 0.75, inclination t = 0.25"},
                           {-0.25 * dx, i0 + 0.25 * di, "spin t = 0.25, inclination t = 0.75"}};
  bool all_pass = true;
  for (const Point& P : points) {
    const double at = 1 - std::exp(x0 + P.x), it = P.i;
    std::printf("test point a = %.5f, i = %.3f deg (%s):\n", at, it / DEG, P.where);
    const std::vector<double> I_d =
        gpu.render_samples("kerr", fast_scene_options(at), scene_theta(at, it), {}, xi_dense, kSceneTaper, false, Precision::Double).I;
    double sum0 = 0;
    for (double v : I_d) sum0 += v * w_dense;
    obs::Geometry g0{3.8, 0.4, 0};
    g0.A = 0.6 / (g0.theta_g * g0.theta_g * sum0);
    std::vector<obs::cplx> D_all;
    {
      const std::vector<double> uv_all = cov_all.uv();
      const std::vector<obs::cplx> VJ = gpu.visibilities(obs::linear_samples(g0, 0, xi_dense, wd, I_d, {}, {}), uv_all);
      for (size_t m = 0; m < uv_all.size() / 2; m++) D_all.push_back(VJ[3 * m]);
    }
    obs::Coverage cov_th = cov_all;
    cov_th.vis.clear();
    std::vector<obs::cplx> D;
    for (size_t m = 0; m < cov_all.vis.size(); m++)
      if (std::abs(D_all[m]) >= 3 * cov_all.vis[m].sigma) {
        cov_th.vis.push_back(cov_all.vis[m]);
        D.push_back(D_all[m]);
      }
    const obs::Coverage cov = obs::with_systematic(cov_th, D, 0.01);
    const obs::ClosureSets cs = obs::closure_sets(cov_th);
    const std::vector<double> uv = cov.uv();
    const size_t M = uv.size() / 2;
    auto direct = [&](const std::vector<double>& xi) {
      const MethodSky ms = method_sky(gpu, at, it, xi, w_base, node_config(2));
      return gpu.visibilities(obs::linear_samples(g0, 2, ms.xi_m, ms.w_m, ms.I_m, ms.dIf_m, ms.F_m, ms.pts, ms.coef), uv);
    };
    const std::vector<obs::cplx> V1 = direct(xi_1), V2 = direct(xi_2);
    std::vector<obs::cplx> Vr(V1.size());
    for (size_t j = 0; j < V1.size(); j++) Vr[j] = 0.5 * (V1[j] + V2[j]);
    std::vector<obs::cplx> Ve;
    if (!em.eval(at, it, g0, uv, Ve)) {
      std::printf("  test point outside the emulator\n");
      return 1;
    }
    auto rms = [&](const std::vector<obs::cplx>& A, const std::vector<obs::cplx>& B) {
      double e = 0;
      for (size_t m = 0; m < M; m++) e += std::norm(A[5 * m] - B[5 * m]) / std::pow(cov.vis[m].sigma, 2);
      return std::sqrt(e / M);
    };
    const double e_val = rms(Ve, Vr);
    std::printf("  visibilities: emulator vs mean of sets %.4f, vs set 1 %.4f, vs set 2 %.4f; set 1 vs set 2 %.4f sigma\n", e_val,
                rms(Ve, V1), rms(Ve, V2), rms(V1, V2));
    double worst = 0, worst_self = 0;
    for (obs::Product p : products) {
      double br[4], be[4], b1[4], b2[4];
      map_bias_sigma(p, cov, cs, Vr, D, br);
      map_bias_sigma(p, cov, cs, Ve, D, be);
      map_bias_sigma(p, cov, cs, V1, D, b1);
      map_bias_sigma(p, cov, cs, V2, D, b2);
      for (int k = 0; k < 4; k++) {
        worst = std::max(worst, std::abs(be[k] - br[k]));
        worst_self = std::max(worst_self, std::abs(b1[k] - b2[k]));
      }
      std::printf("    %-24s MAP bias, emulator minus reference: %+.3f %+.3f %+.3f %+.3f | set 1 minus set 2: %+.3f %+.3f %+.3f %+.3f\n",
                  obs::product_name(p), be[0] - br[0], be[1] - br[1], be[2] - br[2], be[3] - br[3], b1[0] - b2[0], b1[1] - b2[1],
                  b1[2] - b2[2], b1[3] - b2[3]);
    }
    const bool pass = e_val <= 0.01 && worst <= 0.05;
    all_pass = all_pass && pass;
    std::printf("  worst MAP-bias difference %.3f sigma (sets against each other %.3f): %s\n", worst, worst_self, pass ? "pass" : "FAIL");
  }
  std::printf("%s\n", all_pass ? "all points pass" : "some points FAIL");
  return all_pass ? 0 : 1;
}

int run_emulator_build(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const std::string& dir) {
  // Phase 4 step 7: the full (a, i) emulator table at the verified spacing (--emulator-verify, -low, -high: 0.125 in
  // log(1 - a) by 2.5 deg passes at a = 0.5, 0.94, 0.98). Range (the user's choice, 2026-11-24): inclination 10-60 deg
  // with one padding node at each end (7.5 and 62.5 deg) so every cell in range has central cross derivatives; spin from
  // a = 0.01 down in log(1 - a) to just past a = 0.99 plus one padding node (40 nodes, a = 0.01 ... 0.9924). No padding
  // below a = 0.01: it would cross a = 0, where dr_ISCO/da is not finite, so the lowest spin cell (a = 0.01-0.13) has
  // one-sided cross derivatives at its lower edge. 2048^2 refined 2 x 2, base seed 202; each node cached in
  // dir/nodes-table-125-25 as it finishes, so a restart resumes; the table goes to dir/emulator-table-125-25.bin.
  Gpu gpu(tracer, catalog);
  const double qmax = 6 * obs::UAS * 1e10;
  std::vector<double> an, in;
  for (int k = 0; k <= 39; k++) an.push_back(1 - 0.99 * std::exp(-0.125 * k));  // increasing a, as Emulator requires
  for (size_t k = 1; k < an.size(); k++)
    if (!(an[k] > an[k - 1])) throw std::logic_error("emulator spin nodes must increase");
  for (int k = 0; k <= 22; k++) in.push_back((7.5 + 2.5 * k) * DEG);
  const std::string cache = dir + "/nodes-table-125-25", path = dir + "/emulator-table-125-25.bin";
  std::filesystem::create_directories(cache);
  std::printf("emulator table: %zu spin nodes (a = %.4f ... %.4f), %zu inclination nodes (%.1f ... %.1f deg), %zu nodes\n", an.size(),
              an.front(), an.back(), in.size(), in.front() / DEG, in.back() / DEG, an.size() * in.size());
  const obs::Emulator em = build_emulator(gpu, an, in, qmax, 2048, 2, cache);
  obs::save_emulator(em, path);
  std::printf("saved %s\n", path.c_str());
  return 0;
}

int run_emulator_patch(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const std::string& dir, int emission_model) {
  // Phase 4 step 8 misspecification test: the --emulator-verify patch's 4 x 4 nodes (a = 0.94, i = 60 deg; 0.125 in
  // log(1 - a) by 2.5 deg; 2048^2 refined 2 x 2, base seed 202) built with an alternative emission model of rm/emission.h,
  // which the kernels get from the RM_EMISSION_MODEL environment variable. Saved to dir/emulator-verify-125-25-em<n>.bin,
  // nodes cached in dir/nodes-verify-125-25-em<n>. Data simulated from it are fitted with the model-0 patch.
  const char* env = std::getenv("RM_EMISSION_MODEL");
  if (!env || std::atoi(env) != emission_model || emission_model < 1 || emission_model > 2)
    throw std::runtime_error("--emulator-patch-model n needs RM_EMISSION_MODEL=n in the environment, n = 1 or 2");
  Gpu gpu(tracer, catalog);
  const double qmax = 6 * obs::UAS * 1e10;
  const double x0 = std::log(1 - 0.94), i0 = 60 * DEG, dx = 0.125, di = 2.5 * DEG;
  const std::vector<double> an = {1 - std::exp(x0 + 1.5 * dx), 1 - std::exp(x0 + 0.5 * dx), 1 - std::exp(x0 - 0.5 * dx),
                                  1 - std::exp(x0 - 1.5 * dx)};
  const std::vector<double> in = {i0 - 1.5 * di, i0 - 0.5 * di, i0 + 0.5 * di, i0 + 1.5 * di};
  const std::string tag = "-em" + std::to_string(emission_model);
  const std::string path = dir + "/emulator-verify-125-25" + tag + ".bin", cache = dir + "/nodes-verify-125-25" + tag;
  std::filesystem::create_directories(cache);
  std::printf("emulator patch with emission model %d: 16 nodes\n", emission_model);
  const obs::Emulator em = build_emulator(gpu, an, in, qmax, 2048, 2, cache);
  obs::save_emulator(em, path);
  std::printf("saved %s\n", path.c_str());
  return 0;
}

int run_emulator_scan(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, bool spin, double i_fixed) {
  // With spin (--emulator-scan-spin): the same along x = log(1 - a) at i = i_fixed, x = x0 - 0.15 ... x0 + 0.15 in steps
  // of 0.025 around a = 0.94 (x0), so the 0.25 spin cell [x0 - 0.125, x0 + 0.125] of the saved emulator; the column is
  // dV/dx = -(1 - a) dV/da.
  // Phase 4 step 7: why does halving the inclination spacing barely help at mid-cell (--emulator-midcell)? Direct runs
  // (2048^2 refined 2 x 2, base seed 202) at a = 0.94 and i = 58.5 ... 61.5 deg in 0.25 deg steps, so one 2.5 deg cell
  // [58.75, 61.25] with a step outside each end. Reported, in thermal sigma rms with a 1% budget at the cell centre's data:
  //  - smoothness: residual of a quartic least-squares fit to V(i) over the 13 runs (a smooth method leaves ~0);
  //  - the inclination column vs central differences of the values, scaled to its Hermite weight over the cell (h / 8);
  //  - at the cell's interior points, the direct run minus the cubic Hermite from the end nodes, (a) with the traced
  //    columns, (b) with central-difference derivatives, (c) linear in the values;
  //  - each direct run vs the noiseless 2048^2 data at its own point (the method's own error).
  Gpu gpu(tracer, catalog);
  obs::TrackOptions to;
  to.jd0 = obs::julian_date(2017, 4, 11);
  const obs::Coverage cov_all = obs::uv_tracks(obs::eht2017(), obs::m87(), to);
  const double x0 = std::log(1 - 0.94), step = spin ? 0.025 : 0.25 * DEG, i_lo = 58.5 * DEG;
  const int K = 13, n0 = 1, n1 = 11;  // nodes at k = 1 and k = 11 (58.75 and 61.25 deg, or x0 -/+ 0.125)
  auto a_of = [&](int k) { return spin ? 1 - std::exp(x0 - 0.15 + k * step) : 0.94; };
  auto i_of = [&](int k) { return spin ? i_fixed : i_lo + k * step; };
  std::vector<double> xi_base, xi_dense;
  double w_base, w_dense;
  stratified(kSceneL, 2048, 1, 202u, xi_base, w_base);
  stratified(kSceneL, 2048, 1, 101u, xi_dense, w_dense);
  const std::vector<double> wd(xi_dense.size() / 2, w_dense);
  auto dense_vis = [&](double a, double inc, obs::Geometry& g, bool set_flux, const std::vector<double>& uvq) {
    const std::vector<double> I_d =
        gpu.render_samples("kerr", fast_scene_options(a), scene_theta(a, inc), {}, xi_dense, kSceneTaper, false, Precision::Double).I;
    if (set_flux) {
      double sum0 = 0;
      for (double v : I_d) sum0 += v * w_dense;
      g.A = 0.6 / (g.theta_g * g.theta_g * sum0);
    }
    const std::vector<obs::cplx> VJ = gpu.visibilities(obs::linear_samples(g, 0, xi_dense, wd, I_d, {}, {}), uvq);
    std::vector<obs::cplx> V;
    for (size_t m = 0; m < uvq.size() / 2; m++) V.push_back(VJ[3 * m]);
    return V;
  };
  // coverage, budget and flux normalisation from the cell centre (k = 6, 60 deg); one A for every run
  obs::Geometry g0{3.8, 0.4, 0};
  const std::vector<obs::cplx> D_all = dense_vis(a_of(6), i_of(6), g0, true, cov_all.uv());
  obs::Coverage cov_th = cov_all;
  cov_th.vis.clear();
  std::vector<obs::cplx> D;
  for (size_t m = 0; m < cov_all.vis.size(); m++)
    if (std::abs(D_all[m]) >= 3 * cov_all.vis[m].sigma) {
      cov_th.vis.push_back(cov_all.vis[m]);
      D.push_back(D_all[m]);
    }
  const obs::Coverage cov = obs::with_systematic(cov_th, D, 0.01);
  const std::vector<double> uv = cov.uv();
  const size_t M = uv.size() / 2;
  std::vector<std::vector<obs::cplx>> V(K), Vi(K);
  for (int k = 0; k < K; k++) {
    const double a = a_of(k), inc = i_of(k);
    std::printf("direct run %d/%d at a = %.5f, i = %.2f deg\n", k + 1, K, a, inc / DEG);
    const MethodSky ms = method_sky(gpu, a, inc, xi_base, w_base, node_config(2));
    const std::vector<obs::cplx> VJ =
        gpu.visibilities(obs::linear_samples(g0, 2, ms.xi_m, ms.w_m, ms.I_m, ms.dIf_m, ms.F_m, ms.pts, ms.coef), uv);
    for (size_t m = 0; m < M; m++) {
      V[k].push_back(VJ[5 * m]);
      Vi[k].push_back(spin ? -(1 - a) * VJ[5 * m + 1] : VJ[5 * m + 2]);
    }
    const std::vector<obs::cplx> Dk = dense_vis(a, inc, g0, false, uv);
    double e = 0;
    for (size_t m = 0; m < M; m++) e += std::norm(V[k][m] - Dk[m]) / std::pow(cov.vis[m].sigma, 2);
    std::printf("  direct vs its own noiseless data: %.4f sigma\n", std::sqrt(e / M));
  }
  auto rms = [&](const std::vector<obs::cplx>& x) {
    double e = 0;
    for (size_t m = 0; m < M; m++) e += std::norm(x[m]) / std::pow(cov.vis[m].sigma, 2);
    return std::sqrt(e / M);
  };
  // quartic least squares in t = (k - 6) / 6, per visibility (real and imaginary parts together)
  {
    std::vector<double> A(K * 5);
    for (int k = 0; k < K; k++)
      for (int j = 0; j < 5; j++) A[k * 5 + j] = std::pow((k - 6) / 6.0, j);
    std::vector<double> N(25, 0.0);
    for (int r = 0; r < 5; r++)
      for (int c = 0; c < 5; c++)
        for (int k = 0; k < K; k++) N[r * 5 + c] += A[k * 5 + r] * A[k * 5 + c];
    obs::cholesky(N, 5);
    std::vector<std::vector<obs::cplx>> res(K, std::vector<obs::cplx>(M));
    for (size_t m = 0; m < M; m++) {
      for (int part = 0; part < 2; part++) {
        std::vector<double> rhs(5, 0.0);
        for (int j = 0; j < 5; j++)
          for (int k = 0; k < K; k++) rhs[j] += A[k * 5 + j] * (part ? V[k][m].imag() : V[k][m].real());
        const std::vector<double> c = obs::backward_solve_t(N, 5, obs::forward_solve(N, 5, rhs));
        for (int k = 0; k < K; k++) {
          double fit = 0;
          for (int j = 0; j < 5; j++) fit += A[k * 5 + j] * c[j];
          const double r = (part ? V[k][m].imag() : V[k][m].real()) - fit;
          res[k][m] += part ? obs::cplx(0, r) : obs::cplx(r, 0);
        }
      }
    }
    std::printf("smoothness, quartic fit residual by run:");
    for (int k = 0; k < K; k++) std::printf(" %.4f", rms(res[k]));
    std::printf(" sigma\n");
  }
  // the inclination column vs central differences, scaled by h / 8 (h = 2.5 deg)
  const double h = (n1 - n0) * step;
  std::vector<std::vector<obs::cplx>> Dfd(K);
  std::printf("column minus central difference, times h/8:");
  for (int k = 1; k + 1 < K; k++) {
    Dfd[k].resize(M);
    std::vector<obs::cplx> d(M);
    for (size_t m = 0; m < M; m++) {
      Dfd[k][m] = (V[k + 1][m] - V[k - 1][m]) / (2 * step);
      d[m] = (Vi[k][m] - Dfd[k][m]) * (h / 8);
    }
    std::printf(" %.4f", rms(d));
  }
  std::printf(" sigma\n");
  std::printf("interior points, direct minus interpolation from the end nodes (Hermite with columns | Hermite with central "
              "differences | linear):\n");
  for (int k = n0 + 1; k < n1; k++) {
    const double t = double(k - n0) / (n1 - n0);
    const double h00 = 2 * t * t * t - 3 * t * t + 1, h10 = t * t * t - 2 * t * t + t, h01 = -2 * t * t * t + 3 * t * t, h11 = t * t * t - t * t;
    std::vector<obs::cplx> ec(M), ef(M), el(M);
    for (size_t m = 0; m < M; m++) {
      const obs::cplx base = h00 * V[n0][m] + h01 * V[n1][m];
      ec[m] = V[k][m] - (base + h * (h10 * Vi[n0][m] + h11 * Vi[n1][m]));
      ef[m] = V[k][m] - (base + h * (h10 * Dfd[n0][m] + h11 * Dfd[n1][m]));
      el[m] = V[k][m] - ((1 - t) * V[n0][m] + t * V[n1][m]);
    }
    std::printf("  a = %.5f, i = %.2f deg (t = %.1f): %.4f | %.4f | %.4f sigma\n", a_of(k), i_of(k) / DEG, t, rms(ec), rms(ef), rms(el));
  }
  return 0;
}

int run_emulator_probe(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog) {
  // Phase 4 step 7: can the method's visibilities be tabulated in (a, i)? Direct runs (fast method, same 512^2 base)
  // along a (step 0.02) and i (step 2.5 deg) through each scene; cubic Hermite interpolation from nodes with the values
  // and the traced columns, at node spacings 2 and 4 steps, against the direct run at the test point. Errors in thermal
  // sigma (rms over EHT 2017 M87 coverage, 0.6 Jy, 1% systematic budget); the noise floor is the direct method at the
  // centre with another base jitter set.
  Gpu gpu(tracer, catalog);
  const MethodConfig mc{true, false, 0.01};
  std::vector<double> xi_a, xi_b;
  double w_a, w_b;
  stratified(kSceneL, 512, 1, 202u, xi_a, w_a);
  stratified(kSceneL, 512, 1, 505u, xi_b, w_b);
  obs::TrackOptions to;
  to.jd0 = obs::julian_date(2017, 4, 11);
  const obs::Coverage cov = obs::uv_tracks(obs::eht2017(), obs::m87(), to);
  const std::vector<double> uv = cov.uv();
  const size_t J = uv.size() / 2;
  for (const double a0 : {0.94, 0.5}) {
    const double i0 = (a0 > 0.9 ? 60 : 30) * DEG;
    std::printf("scene a = %.2f, i = %.0f deg\n", a0, i0 / DEG);
    obs::Geometry g{3.8, 0.4, 0};
    auto run = [&](double a, double incl, const std::vector<double>& xi, double w) {
      const MethodSky ms = method_sky(gpu, a, incl, xi, w, mc);
      if (g.A == 0) {
        double s = 0;
        for (size_t k = 0; k < ms.I_m.size(); k++) s += ms.I_m[k] * ms.w_m[k];
        g.A = 0.6 / (g.theta_g * g.theta_g * s);
      }
      return gpu.visibilities(obs::linear_samples(g, 2, ms.xi_m, ms.w_m, ms.I_m, ms.dIf_m, ms.F_m, ms.pts, ms.coef), uv);
    };
    const std::vector<obs::cplx> Vc = run(a0, i0, xi_a, w_a);
    std::vector<double> sig(J);
    for (size_t m = 0; m < J; m++) sig[m] = std::hypot(cov.vis[m].sigma, 0.01 * std::abs(Vc[5 * m]));
    auto rms = [&](const std::vector<obs::cplx>& A, const std::vector<obs::cplx>& B, int col) {
      double e = 0;
      for (size_t m = 0; m < J; m++) e += std::norm(A[5 * m + col] - B[5 * m + col]) / (sig[m] * sig[m]);
      return std::sqrt(e / J);
    };
    const std::vector<obs::cplx> Vn = run(a0, i0, xi_b, w_b);
    std::printf("  noise floor (other base jitter set at the centre): value %.3f sigma; spin column %.3f sigma per unit spin, "
                "inclination column %.3f sigma per rad\n",
                rms(Vc, Vn, 0), rms(Vc, Vn, 1), rms(Vc, Vn, 2));
    for (int d = 0; d < 2; d++) {
      const double step = d == 0 ? 0.02 : 2.5 * DEG;
      std::vector<std::vector<obs::cplx>> V(5);
      for (int k = -2; k <= 2; k++)
        V[k + 2] = k == 0 ? Vc : run(a0 + (d == 0 ? k * step : 0), i0 + (d == 1 ? k * step : 0), xi_a, w_a);
      // Hermite between nodes p and q (indices into V) at test index t, spacing h = (q - p) step.
      auto hermite = [&](int p, int q, int t) {
        const double h = (q - p) * step, s = double(t - p) / (q - p);
        const double h00 = 2 * s * s * s - 3 * s * s + 1, h10 = s * s * s - 2 * s * s + s, h01 = -2 * s * s * s + 3 * s * s,
                     h11 = s * s * s - s * s;
        // derivatives of the basis in s, for the interpolated derivative column
        const double d00 = 6 * s * s - 6 * s, d10 = 3 * s * s - 4 * s + 1, d01 = -6 * s * s + 6 * s, d11 = 3 * s * s - 2 * s;
        std::vector<obs::cplx> out(V[p].size());
        for (size_t m = 0; m < J; m++) {
          const obs::cplx f0 = V[p][5 * m], f1 = V[q][5 * m], g0 = V[p][5 * m + 1 + d], g1 = V[q][5 * m + 1 + d];
          out[5 * m] = h00 * f0 + h10 * h * g0 + h01 * f1 + h11 * h * g1;
          out[5 * m + 1 + d] = (d00 * f0 + d10 * h * g0 + d01 * f1 + d11 * h * g1) / h;
        }
        return out;
      };
      const char* pn = d == 0 ? "spin" : "inclination";
      for (const int sp : {2, 4}) {
        double ev = 0, ec = 0;
        int nt = 0;
        for (int p = 0; p + sp <= 4; p += sp)
          for (int t = p + 1; t < p + sp; t++) {
            const std::vector<obs::cplx> Vi = hermite(p, p + sp, t);
            ev = std::max(ev, rms(Vi, V[t], 0));
            ec = std::max(ec, rms(Vi, V[t], 1 + d));
            nt++;
          }
        std::printf("  along %s, node spacing %g%s: Hermite vs direct at %d test points, worst value %.3f sigma, worst %s column %.3f "
                    "sigma per %s\n",
                    pn, sp * (d == 0 ? step : step / DEG), d == 0 ? "" : " deg", nt, ev, pn, ec, d == 0 ? "unit spin" : "rad");
      }
    }
  }
  return 0;
}

/** Per-sample adjoint: R_s = sum_p rd_p dImg_p / d(w_s I_s), so d L / d theta = sum_s w_s R_s dI_s/dtheta. */
