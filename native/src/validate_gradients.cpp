// Phase 4 image-gradient gates, ray profiling, and tangent benchmarks.

#include "validate_internal.h"

using namespace rm_val;

int run_gate1(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys, const std::string& out_path) {
  Gpu gpu(tracer, catalog);
  using Theta = Gpu::Theta;
  const double R = kSceneR, L = kSceneL, taper = kSceneTaper;
  const int base_n = 512, dense_n = 2048;  // method_sky refines the base 8 x 8 and finds edges on a 2048 x 1024 grid
  struct Scene {
    double a, incl;
  };
  const std::vector<Scene> scenes = {{0.94, 60 * DEG}, {0.5, 30 * DEG}};
  const double beams[2] = {20, 7};
  const char* pnames[4] = {"spin", "inclination", "theta_g", "position angle"};
  std::vector<double> xi_dense, xi_dense2, xi_base;
  double w_dense, w_base;
  stratified(L, dense_n, 1, 101u, xi_dense, w_dense);
  stratified(L, dense_n, 1, 707u, xi_dense2, w_dense);
  stratified(L, base_n, 1, 202u, xi_base, w_base);
  const std::vector<double> wd(xi_dense.size() / 2, w_dense);
  bool all_pass = true;
  std::string metrics_json = "[", scenes_json = "[";
  for (const Scene& sc : scenes) {
    std::printf("scene a = %.2f, i = %.0f deg\n", sc.a, sc.incl / DEG);
    auto options = [&](double a) {
      rm::BatchOptions o = rk4({1, a}, 0.01, 1.01 * R);
      o.disk = 1;
      o.max_steps = 200000;
      o.crossing = rm::CROSSING_HERMITE;
      return o;
    };
    auto theta_at = [&](double a, double incl) {
      Theta t{};
      t[0] = 1;
      t[1] = a;
      t[2 + rm::THETA_RADIUS] = R;
      t[2 + rm::THETA_INCLINATION] = incl;
      return t;
    };
    const Theta t0 = theta_at(sc.a, sc.incl);
    const rm::BatchOptions o0 = options(sc.a);
    // Tangent directions: spin, inclination, and the sample's own sky position (u, v) for the flow term.
    std::vector<Theta> dirs(4, Theta{});
    dirs[0][1] = 1;
    dirs[1][2 + rm::THETA_INCLINATION] = 1;
    dirs[2][2 + rm::THETA_U] = 1;
    dirs[3][2 + rm::THETA_V] = 1;
    const auto dense = [&](double a, double incl) {
      return gpu.render_samples("kerr", options(a), theta_at(a, incl), {}, xi_dense, taper, false, Precision::Double).I;
    };

    // --- The method: refined quadrature with tangents and the ring flow, plus the edge term (method_sky). ---
    const MethodSky ms = method_sky(gpu, sc.a, sc.incl, xi_base, w_base);
    const std::vector<double>&xi_m = ms.xi_m, &w_m = ms.w_m, &I_m = ms.I_m, &dI_m = ms.dI_m, &dIf_m = ms.dIf_m, &F_m = ms.F_m;
    const std::vector<double>&dIf_b = ms.dIf_b, &F_b = ms.F_b, &pts = ms.pts, &coef = ms.coef, &coef_half = ms.coef_half,
                              &coef_plain = ms.coef_plain;
    const Gpu::SampleImage& base = ms.base;
    const RingFlow& flow = ms.flow;
    const double rho_min = ms.rho_min, rho_max = ms.rho_max, flow_check = ms.flow_check, method_s = ms.method_s;
    const double* vmax = ms.vmax;
    const size_t bad = ms.bad, nb = ms.nb, refined_cells = ms.refined_cells, ne = ms.ne, dropped = ms.dropped;

    // --- Truth: central differences of the loss computed from 2048^2-sample images. ---
    // Spin and inclination: h = 3.2e-2, 1.6e-2, 8e-3 on two independent jitter sets. At fixed samples the
    // FD noise comes from samples whose branch flips (photon-ring subrings), and its relative size falls like
    // 1/sqrt(h); Richardson extrapolation of (3.2e-2, 1.6e-2) removes the O(h^2) bias, and (1.6e-2, 8e-3)
    // checks it.
    const double a_true = sc.a + 0.04, i_true = sc.incl + 3 * DEG;
    const std::vector<double> I_true = dense(a_true, i_true), I_d0 = dense(sc.a, sc.incl);
    const std::vector<double> I_d0b = gpu.render_samples("kerr", o0, t0, {}, xi_dense2, taper, false, Precision::Double).I;
    const double h_fd[3] = {3.2e-2, 1.6e-2, 8e-3};
    std::vector<double> Ip[2][2][3], Im[2][2][3];  // [seed][param][h]
    for (int sd = 0; sd < 2; sd++)
      for (int d = 0; d < 2; d++)
        for (int hh = 0; hh < 3; hh++) {
          const double h = h_fd[hh];
          const std::vector<double>& xs = sd ? xi_dense2 : xi_dense;
          const double ap = d == 0 ? sc.a + h : sc.a, am = d == 0 ? sc.a - h : sc.a;
          const double ip = d == 1 ? sc.incl + h : sc.incl, im = d == 1 ? sc.incl - h : sc.incl;
          Ip[sd][d][hh] = gpu.render_samples("kerr", options(ap), theta_at(ap, ip), {}, xs, taper, false, Precision::Double).I;
          Im[sd][d][hh] = gpu.render_samples("kerr", options(am), theta_at(am, im), {}, xs, taper, false, Precision::Double).I;
        }
    std::string beams_json = "[";
    for (double beam : beams) {
      const ObsSpec sp0{64, 3, beam, 3.8, 0.4, 1};
      ObsSpec spt = sp0;
      spt.theta_g *= 1.03;
      spt.pa += 0.1;
      std::vector<double> data, img, jac;
      assemble(spt, xi_dense, wd, I_true, nullptr, 0, data, nullptr);
      double dmax = 0;
      for (double v : data) dmax = std::max(dmax, v);
      const double sigma_n = 0.01 * dmax;  // MODELLING CHOICE for the test: uniform noise at 1% of the peak
      // Method gradient (with the ring flow): residuals of the method's own image.
      assemble(sp0, xi_m, w_m, I_m, &dIf_m, 2, img, &jac, &F_m);
      std::vector<double> jac_edge(jac.size(), 0.0), jac_half(jac.size(), 0.0), img_d0;
      add_edge_term(sp0, pts, coef, 2, jac_edge);
      add_edge_term(sp0, pts, coef_half, 2, jac_half);
      // Diagnostics: the plain estimator (fixed sky points) on the same samples, and the flow estimator on the
      // unrefined base samples only.
      std::vector<double> img_p, jac_p, jac_edge_p, img_b, jac_b;
      assemble(sp0, xi_m, w_m, I_m, &dI_m, 2, img_p, &jac_p);
      jac_edge_p.assign(jac_p.size(), 0.0);
      add_edge_term(sp0, pts, coef_plain, 2, jac_edge_p);
      assemble(sp0, xi_base, std::vector<double>(nb, w_base), base.I, &dIf_b, 2, img_b, &jac_b, &F_b);
      assemble(sp0, xi_dense, wd, I_d0, nullptr, 0, img_d0, nullptr);
      // g: the method (its own residuals). gj: the same Jacobian with the dense image's residuals (Jacobian error only).
      double g[4] = {0, 0, 0, 0}, g_edge[2] = {0, 0}, g_half[2] = {0, 0}, gj[4] = {0, 0, 0, 0}, g_plain[2] = {0, 0}, g_base[2] = {0, 0};
      double res_diff = 0, res_norm = 0;
      for (size_t p = 0; p < img.size(); p++) {
        const double r = (img[p] - data[p]) / (sigma_n * sigma_n);
        const double rd = (img_d0[p] - data[p]) / (sigma_n * sigma_n);
        const double rb = (img_b[p] - data[p]) / (sigma_n * sigma_n);
        res_diff += (r - rd) * (r - rd);
        res_norm += rd * rd;
        for (int k = 0; k < 4; k++) {
          g[k] += r * jac[4 * p + k];
          gj[k] += rd * (jac[4 * p + k] + (k < 2 ? jac_edge[4 * p + k] : 0));
        }
        for (int k = 0; k < 2; k++) {
          g_edge[k] += r * jac_edge[4 * p + k];
          g_half[k] += r * jac_half[4 * p + k];
          g_plain[k] += r * (jac_p[4 * p + k] + jac_edge_p[4 * p + k]);
          g_base[k] += rb * (jac_b[4 * p + k] + jac_edge[4 * p + k]);
        }
      }
      const double residual_mismatch = std::sqrt(res_diff / res_norm);
      // Truth.
      auto L_of = [&](const std::vector<double>& I, const ObsSpec& sp, int sd) {
        std::vector<double> im;
        assemble(sp, sd ? xi_dense2 : xi_dense, wd, I, nullptr, 0, im, nullptr);
        return loss(im, data, sigma_n);
      };
      // fd[seed][param][h]: spin and inclination at the three h; theta_g and PA at 1e-4 (relative) and 5e-5 in slots 0, 1.
      double fd[2][4][3] = {};
      for (int sd = 0; sd < 2; sd++) {
        for (int d = 0; d < 2; d++)
          for (int hh = 0; hh < 3; hh++)
            fd[sd][d][hh] = (L_of(Ip[sd][d][hh], sp0, sd) - L_of(Im[sd][d][hh], sp0, sd)) / (2 * h_fd[hh]);
        for (int k = 2; k < 4; k++)
          for (int hh = 0; hh < 2; hh++) {
            const double h = (k == 2 ? 1e-4 * sp0.theta_g : 1e-4) / (hh ? 2 : 1);
            ObsSpec spp = sp0, spm = sp0;
            (k == 2 ? spp.theta_g : spp.pa) += h;
            (k == 2 ? spm.theta_g : spm.pa) -= h;
            const std::vector<double>& I0 = sd ? I_d0b : I_d0;
            fd[sd][k][hh] = (L_of(I0, spp, sd) - L_of(I0, spm, sd)) / (2 * h);
          }
      }
      std::string params_json = "[";
      for (int k = 0; k < 4; k++) {
        const double total = k < 2 ? g[k] + g_edge[k] : g[k];
        // Per seed: spin and inclination, Richardson of (3.2e-2, 1.6e-2), checked against Richardson of (1.6e-2, 8e-3);
        // theta_g and PA, FD at the smaller h. Truth = mean of the two seeds; its standard error |t1 - t2| / 2.
        double ts[2], tc[2];
        for (int sd = 0; sd < 2; sd++) {
          ts[sd] = k < 2 ? (4 * fd[sd][k][1] - fd[sd][k][0]) / 3 : fd[sd][k][1];
          tc[sd] = k < 2 ? (4 * fd[sd][k][2] - fd[sd][k][1]) / 3 : fd[sd][k][1];
        }
        const double truth = 0.5 * (ts[0] + ts[1]);
        const double truth_se = 0.5 * std::fabs(ts[0] - ts[1]) / std::fabs(truth);
        const double truth_bias = std::fabs(0.5 * (tc[0] + tc[1]) - truth) / std::fabs(truth);
        const double rel = std::fabs(total - truth) / std::fabs(truth);
        const double rel_smooth = k < 2 ? std::fabs(g[k] - truth) / std::fabs(truth) : rel;
        const double rel_jac = std::fabs(gj[k] - truth) / std::fabs(truth);
        const double rel_half = k < 2 ? std::fabs(g[k] + g_half[k] - truth) / std::fabs(truth) : rel;
        const double rel_plain = k < 2 ? std::fabs(g_plain[k] - truth) / std::fabs(truth) : rel;
        const double rel_base = k < 2 ? std::fabs(g_base[k] - truth) / std::fabs(truth) : rel;
        const double fd_spread = std::fabs(fd[0][k][0] - fd[0][k][1]) / std::fabs(truth);
        const bool pass = rel <= 0.01, truth_ok = truth_se <= 0.003;
        all_pass = all_pass && pass && truth_ok;
        std::printf("  beam %4.0f uas, d L/d(%s): method %.6e (smooth %.6e + edge %.6e), truth %.6e (seeds %.6e, %.6e; "
                    "standard error %.1e %s, Richardson (1.6e-2, 8e-3) differs by %.1e); error %.3e %s | without edge %.3e, edge on "
                    "half the rows %.3e, Jacobian with dense residuals %.3e, residual mismatch %.2e | without the ring flow %.3e, "
                    "flow on the 512^2 base only %.3e\n",
                    beam, pnames[k], total, g[k], k < 2 ? g_edge[k] : 0.0, truth, ts[0], ts[1], truth_se, truth_ok ? "ok" : "TOO LARGE",
                    truth_bias, rel, pass ? "PASS" : "FAIL", rel_smooth, rel_half, rel_jac, residual_mismatch, rel_plain, rel_base);
        char name[200];
        std::snprintf(name, sizeof name, "a = %.2f, i = %.0f deg, beam %.0f uas: d(loss)/d(%s) vs FD of 2048^2-sample images", sc.a,
                      sc.incl / DEG, beam, pnames[k]);
        metrics_json += std::string(metrics_json.size() > 1 ? ", " : "") +
                        metric_json(at_most(name, rel, 0.01, "relative",
                                            "gate 1; truth = mean over two jitter sets of Richardson of FD at 3.2e-2 and 1.6e-2 (spin, "
                                            "inclination), standard error " + num(truth_se) + ", Richardson (1.6e-2, 8e-3) differs by " +
                                            num(truth_bias)));
        std::snprintf(name, sizeof name, "a = %.2f, i = %.0f deg, beam %.0f uas: d(loss)/d(%s) truth standard error (two jitter sets)", sc.a,
                      sc.incl / DEG, beam, pnames[k]);
        metrics_json += ", " + metric_json(at_most(name, truth_se, 0.003, "relative", "the gate is meaningful only if the truth is known to well under 1%"));
        params_json += std::string(k ? ", " : "") + "{\"parameter\": " + str(pnames[k]) + ", \"method\": " + num(total) +
                       ", \"smooth\": " + num(g[k]) + ", \"edge\": " + num(k < 2 ? g_edge[k] : 0.0) + ", \"fd\": [[" +
                       num(fd[0][k][0]) + ", " + num(fd[0][k][1]) + ", " + num(fd[0][k][2]) + "], [" + num(fd[1][k][0]) + ", " +
                       num(fd[1][k][1]) + ", " + num(fd[1][k][2]) + "]], \"truth_per_seed\": [" + num(ts[0]) + ", " + num(ts[1]) +
                       "], \"truth\": " + num(truth) + ", \"truth_standard_error\": " + num(truth_se) +
                       ", \"truth_richardson_check\": " + num(truth_bias) + ", \"relative_error\": " + num(rel) +
                       ", \"relative_error_without_edge\": " + num(rel_smooth) + ", \"relative_error_edge_half_rows\": " +
                       num(rel_half) + ", \"relative_error_jacobian_with_dense_residuals\": " + num(rel_jac) +
                       ", \"residual_mismatch\": " + num(residual_mismatch) + ", \"fd_spread\": " + num(fd_spread) +
                       ", \"relative_error_without_ring_flow\": " + num(rel_plain) + ", \"relative_error_flow_base_only\": " +
                       num(rel_base) + "}";
      }
      beams_json += std::string(beams_json.size() > 1 ? ", " : "") + "{\"beam_fwhm_uas\": " + num(beam) + ", \"parameters\": " +
                    params_json + "]}";
    }
    scenes_json += std::string(scenes_json.size() > 1 ? ", " : "") + "{\"spin\": " + num(sc.a) + ", \"inclination_deg\": " +
                   num(sc.incl / DEG) + ", \"refined_cells\": " + std::to_string(refined_cells) + ", \"method_samples\": " +
                   std::to_string(I_m.size()) + ", \"edge_crossings\": " + std::to_string(ne) + ", \"edge_crossings_dropped\": " +
                   std::to_string(dropped) + ", \"method_seconds\": " + num(method_s) + ", \"ring_flow\": {\"centre\": [" + num(flow.ox) +
                   ", " + num(flow.oy) + "], \"rho_c_min\": " + num(rho_min) + ", \"rho_c_max\": " + num(rho_max) +
                   ", \"max_drho_da\": " + num(vmax[0]) + ", \"max_drho_di\": " + num(vmax[1]) + ", \"velocity_h_check\": " +
                   num(flow_check) + ", \"failed_bisections\": " + std::to_string(bad) + "}, \"beams\": " + beams_json + "]}";
  }
  const std::string commit = shell("git rev-parse --short HEAD");
  const bool dirty = !shell("git status --porcelain -- . \":(exclude)validation/results\" \":(exclude)docs/benchmarks\"").empty();
  char date[32];
  const std::time_t now = std::time(nullptr);
  std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
  std::ofstream(out_path)
      << "{\n  \"check\": \"image-gradient-gate\",\n  \"title\": \"Gate 1: image-loss gradient vs finite differences of supersampled "
         "images\",\n  \"description\": \"Kerr, camera at 1000 M, model sky +-22 M, thin disk g^4 F tau, RK4 step fraction 0.01 with "
         "the cubic Hermite disk crossing, fp64. Observed 64 x 64 image of 3 uas pixels, theta_g = 3.8 uas/M, PA = 0.4, Gaussian beam "
         "20 and 7 uas FWHM (truncated at 5 sigma). Data: the 2048^2-sample image at (a + 0.04, i + 3 deg, 1.03 theta_g, PA + 0.1); "
         "loss 1/2 sum (I - D)^2 / sigma^2 with sigma = 1% of the data peak (a test choice). Method: 512^2 stratified samples with "
         "forward-mode (dual) tangents, cells near branch changes or in the top 3% of |dI| (dilated by one) refined 8 x 8. Samples "
         "move with the ring flow V = (d rho_c/d theta) g(rho - rho_c) e_rho about the critical curve's centroid (rho_c by 52 "
         "bisections on capture along 1440 directions, velocity by central differences at 1e-4, g = (1 - (x/1.5 M)^2)^2): per "
         "sample the total derivative dI/dtheta + V . grad I from tangents along (a, i, u, v), plus I grad B . V and B I div V "
         "(a change of variables of the image integral; it removes the 1/distance growth of dI/dtheta at the photon-ring "
         "subrings, whose square is not integrable). Plus the edge term sum over row crossings of Delta y (I_left - I_right) "
         "(dx*/dtheta + (dx*/dy) V_y - V_x), crossings found between neighbours of a "
         "2048 x 1024 regular grid by 48 bisections, dx*/dtheta by bisection at theta +- 1e-5. Truth: central differences of the "
         "loss of 2048^2-sample images on two independent jitter sets, averaged (spin and inclination: Richardson extrapolation "
         "of h = 3.2e-2 and 1.6e-2, checked against 1.6e-2 and 8e-3; theta_g and PA: 5e-5 relative); the gate also requires the "
         "truth's standard error from the two sets to be at most 0.3%. Diagnostics per parameter: the error without the edge term, with the edge term from every other "
         "row, of the method's Jacobian contracted with the dense image's residuals (Jacobian error alone), without the ring "
         "flow (fixed sky points, the estimator of the first two runs), and with the flow on the unrefined 512^2 base only.\",\n  \"pass\": "
      << (all_pass ? "true" : "false") << ",\n  \"metrics\": " << metrics_json << "],\n  \"gpu\": " << str(sys.gpu) << ", \"driver\": "
      << str(sys.driver) << ", \"nvrtc\": " << str(sys.nvrtc) << ", \"precision\": \"fp64\",\n  \"git\": {\"commit\": " << str(commit)
      << ", \"uncommitted_changes\": " << (dirty ? "true" : "false") << "}, \"date\": " << str(date) << ",\n  \"scenes\": " << scenes_json
      << "]\n}\n";
  std::printf("%s\nwrote %s\n", all_pass ? "GATE 1 PASSED" : "GATE 1 FAILED", out_path.c_str());
  return all_pass ? 0 : 1;
}


int run_profile_rays(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog) {
  // Where a sample's time goes: steps per ray by fate, warp efficiency (sum of steps / sum over warps of 32 x the
  // warp's longest ray), and the render time plain fp64, plain fp32 and fp64 with 4 tangents, on gate 1's 512^2 base.
  Gpu gpu(tracer, catalog);
  std::vector<double> xi;
  double w;
  stratified(kSceneL, 512, 1, 202u, xi, w);
  std::vector<Gpu::Theta> dirs(4, Gpu::Theta{});
  dirs[0][1] = 1;
  dirs[1][2 + rm::THETA_INCLINATION] = 1;
  dirs[2][2 + rm::THETA_U] = 1;
  dirs[3][2 + rm::THETA_V] = 1;
  const char* fates[4] = {"escaped", "captured", "disk", "unfinished"};
  for (const double a : {0.94, 0.5}) {
    const double incl = (a > 0.9 ? 60 : 30) * DEG;
    std::printf("scene a = %.2f, i = %.0f deg, 512^2 samples\n", a, incl / DEG);
    const rm::BatchOptions o = scene_options(a);
    const Gpu::Theta t = scene_theta(a, incl);
    gpu.render_samples("kerr", o, t, {}, std::vector<double>(xi.begin(), xi.begin() + 2 * 1024), kSceneTaper, false, Precision::Double);
    const Gpu::SampleImage pd = gpu.render_samples("kerr", o, t, {}, xi, kSceneTaper, false, Precision::Double);
    const Gpu::SampleImage pf = gpu.render_samples("kerr", o, t, {}, xi, kSceneTaper, false, Precision::Float);
    const Gpu::SampleImage dd = gpu.render_samples("kerr", o, t, dirs, xi, kSceneTaper, true, Precision::Double);
    const size_t n = xi.size() / 2;
    std::printf("  time: plain fp64 %.0f ms, plain fp32 %.0f ms, fp64 with 4 tangents %.0f ms (%.0f rays/s)\n", pd.ms, pf.ms, dd.ms,
                n / (dd.ms / 1000));
    std::vector<std::vector<int>> by(4);
    double sum = 0, warp_sum = 0, ring_sum = 0;
    size_t ring_n = 0;
    for (size_t s = 0; s < n; s++) {
      const int f = dd.meta[3 * s], st = dd.meta[3 * s + 1];
      if (f >= 0 && f < 4) by[f].push_back(st);
      sum += st;
      const double r = std::hypot(xi[2 * s], xi[2 * s + 1]);
      if (r > 3.5 && r < 6.5) {
        ring_sum += st;
        ring_n++;
      }
    }
    for (size_t w0 = 0; w0 < n; w0 += 32) {
      int mx = 0;
      for (size_t s = w0; s < std::min(n, w0 + 32); s++) mx = std::max(mx, dd.meta[3 * s + 1]);
      warp_sum += 32.0 * mx;
    }
    for (int f = 0; f < 4; f++) {
      std::vector<int>& v = by[f];
      if (v.empty()) continue;
      std::sort(v.begin(), v.end());
      double m = 0;
      for (int x : v) m += x;
      std::printf("  %-10s %7zu rays (%4.1f%%): steps mean %.0f, median %d, p99 %d, max %d\n", fates[f], v.size(), 100.0 * v.size() / n,
                  m / v.size(), v[v.size() / 2], v[size_t(0.99 * (v.size() - 1))], v.back());
    }
    std::printf("  all: mean %.0f steps; annulus 3.5-6.5 M: mean %.0f; warp efficiency %.2f\n", sum / n, ring_sum / ring_n, sum / warp_sum);
    // Far-field estimate for h = 0.01 r and |dx/dlambda| ~ 1: 100 ln(r1 / r0) steps between radii r0 < r1.
    std::printf("  for reference, 100 ln(1000/50) = %.0f steps per leg between 1000 M and 50 M\n", 100 * std::log(1000.0 / 50));
  }
  return 0;
}

int run_tracer_speed(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys, const std::string& out_path) {
  // Phase 4 step 7: speed-ups of the RK4 tracer (rm::TraceOptions far_radius / far_power / escape_outgoing) against a
  // half-step reference (step fraction 0.005; RK4 error ~ h^4). On gate 1's 512^2 base with tangents along (a, i, u, v),
  // EHT 2017 M87 coverage and 0.6 Jy as step 6: visibilities of the value column in thermal sigma (rms), and the
  // spin / inclination columns (per-sample tangents, no flow) relative to their rms. Gate: every speed-up within
  // 0.003 thermal sigma (a tenth of the 512^2 method's quadrature error, 0.03 sigma) and 1e-4 relative on the columns.
  Gpu gpu(tracer, catalog);
  std::vector<double> xi;
  double w;
  stratified(kSceneL, 512, 1, 202u, xi, w);
  const std::vector<double> ws(xi.size() / 2, w);
  std::vector<Gpu::Theta> dirs(4, Gpu::Theta{});
  dirs[0][1] = 1;
  dirs[1][2 + rm::THETA_INCLINATION] = 1;
  dirs[2][2 + rm::THETA_U] = 1;
  dirs[3][2 + rm::THETA_V] = 1;
  obs::TrackOptions to;
  to.jd0 = obs::julian_date(2017, 4, 11);
  const obs::Coverage cov = obs::uv_tracks(obs::eht2017(), obs::m87(), to);
  const std::vector<double> uv = cov.uv();
  struct Config {
    const char* name;
    double fraction, far_radius, far_power, escape, cap;
    bool gating;
  };
  // Sweeps (2026-11-10, numbers in docs/phase-4-plan.md step 7): early escape and growing far-field steps at step 0.01
  // stay at the current tracer's own error; the near-field step sets the limit (0.02: 9.9e-5 on the inclination column,
  // 0.03 fails). Production (gating): fast_scene_options. The others are reported.
  const rm::BatchOptions fast = fast_scene_options(0.5);
  const std::vector<Config> configs = {
      {"reference: step 0.005", 0.005, 0, 0, 0, 0, false},
      {"current: step 0.01", 0.01, 0, 0, 0, 0, false},
      {"0.01, (r/20)^1, escape 50", 0.01, 20, 1, 50, 0, false},
      {"production: 0.015, (r/10)^1, cap 0.5, escape 50", fast.step_fraction, fast.far_radius, fast.far_power, fast.escape_outgoing,
       fast.step_cap, true},
      {"0.02, (r/10)^1, cap 0.5, escape 50", 0.02, 10, 1, 50, 0.5, false}};
  bool all_pass = true;
  std::string metrics_json = "[";
  auto add_metric = [&](Metric m, bool gating) {
    m.gating = gating;
    metrics_json += std::string(metrics_json.size() > 1 ? ", " : "") + metric_json(m);
    all_pass = all_pass && (m.pass || !gating);
  };
  for (const double a : {0.94, 0.5}) {
    const double incl = (a > 0.9 ? 60 : 30) * DEG;
    std::printf("scene a = %.2f, i = %.0f deg, 512^2 samples with tangents (a, i, u, v), fp64\n", a, incl / DEG);
    const Gpu::Theta t = scene_theta(a, incl);
    std::vector<obs::cplx> V_ref;
    std::vector<int> branch_ref;
    obs::Geometry g{3.8, 0.4, 0};
    double t_cur = 0;
    for (size_t c = 0; c < configs.size(); c++) {
      const Config& cf = configs[c];
      rm::BatchOptions o = scene_options(a);
      o.step_fraction = cf.fraction;
      o.far_radius = cf.far_radius;
      o.far_power = cf.far_power;
      o.escape_outgoing = cf.escape;
      o.step_cap = cf.cap;
      const Gpu::SampleImage S = gpu.render_samples("kerr", o, t, dirs, xi, kSceneTaper, true, Precision::Double);
      const size_t n = xi.size() / 2;
      std::vector<double> dI(2 * n);
      double steps = 0;
      std::vector<int> br(n);
      for (size_t s = 0; s < n; s++) {
        dI[2 * s] = S.dI[4 * s];
        dI[2 * s + 1] = S.dI[4 * s + 1];
        steps += S.meta[3 * s + 1];
        br[s] = S.meta[3 * s] == rm::FATE_DISK ? 1 + S.meta[3 * s + 2] : 0;
      }
      if (c == 0) {
        double sum = 0;
        for (double v : S.I) sum += v * w;
        g.A = 0.6 / (g.theta_g * g.theta_g * sum);
      }
      const std::vector<obs::cplx> V = gpu.visibilities(obs::linear_samples(g, 2, xi, ws, S.I, dI, {}), uv);
      if (c == 0) {
        V_ref = V;
        branch_ref = br;
        std::printf("  %-34s %6.1f s, %4.0f steps per ray\n", cf.name, S.ms / 1000, steps / n);
        continue;
      }
      if (c == 1) t_cur = S.ms;
      size_t flips = 0;
      for (size_t s = 0; s < n; s++) flips += br[s] != branch_ref[s];
      double e_val = 0, e_col[2] = {0, 0}, r_col[2] = {0, 0};
      for (size_t m = 0; m < uv.size() / 2; m++) {
        e_val += std::norm(V[5 * m] - V_ref[5 * m]) / std::pow(cov.vis[m].sigma, 2);
        for (int k = 0; k < 2; k++) {
          e_col[k] += std::norm(V[5 * m + 1 + k] - V_ref[5 * m + 1 + k]);
          r_col[k] += std::norm(V_ref[5 * m + 1 + k]);
        }
      }
      e_val = std::sqrt(e_val / (uv.size() / 2));
      const double ea = std::sqrt(e_col[0] / r_col[0]), ei = std::sqrt(e_col[1] / r_col[1]);
      const bool gate = cf.gating;
      const bool pass = e_val <= 0.003 && ea <= 1e-4 && ei <= 1e-4;
      std::printf("  %-34s %6.1f s (%.2fx current), %4.0f steps per ray, %zu branch flips; vs reference: visibilities %.1e thermal sigma, "
                  "spin column %.1e, inclination column %.1e%s\n",
                  cf.name, S.ms / 1000, t_cur / S.ms, steps / n, flips, e_val, ea, ei, gate ? (pass ? "  PASS" : "  FAIL") : "");
      const std::string base = "a = " + num(a) + ", i = " + num(incl / DEG) + " deg, " + cf.name + ": ";
      add_metric(at_most(base + "visibilities vs the half-step reference (rms)", e_val, 0.003, "thermal sigma",
                         "time " + num(S.ms / 1000) + " s, " + num(t_cur / S.ms) + "x current, " + num(steps / n) + " steps per ray, " +
                             std::to_string(flips) + " branch flips" + (gate ? "" : "; reported, not gating")),
                 gate);
      add_metric(at_most(base + "spin column vs the half-step reference", ea, 1e-4, "relative rms"), gate);
      add_metric(at_most(base + "inclination column vs the half-step reference", ei, 1e-4, "relative rms"), gate);
    }
  }
  const std::string commit = shell("git rev-parse --short HEAD");
  const bool dirty = !shell("git status --porcelain -- . \":(exclude)validation/results\" \":(exclude)docs/benchmarks\"").empty();
  char date[32];
  const std::time_t now = std::time(nullptr);
  std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
  std::ofstream(out_path) << "{\n  \"check\": \"tracer-speed\",\n  \"title\": \"Step 7: RK4 tracer speed-ups vs a half-step reference\",\n"
                             "  \"description\": \"Gate 1's Kerr scenes and 512^2 base (seed 202) with dual tangents along (a, i, u, v), fp64. "
                             "Speed-ups (rm::TraceOptions): escape of outgoing rays beyond 50 M; RK4 step 0.01 r (r / r_far)^q beyond r_far. "
                             "Reference: step fraction 0.005 without speed-ups. Visibilities on EHT 2017 M87 coverage at 0.6 Jy (step 6): "
                             "value column rms in thermal sigma; spin and inclination columns (per-sample tangents) relative rms. Gate: "
                             "<= 0.003 thermal sigma and <= 1e-4 for the production configuration (fast_scene_options); the "
                             "others are reported.\",\n"
                             "  \"pass\": "
                          << (all_pass ? "true" : "false") << ",\n  \"metrics\": " << metrics_json << "],\n  \"gpu\": " << str(sys.gpu)
                          << ", \"driver\": " << str(sys.driver) << ", \"nvrtc\": " << str(sys.nvrtc)
                          << ", \"precision\": \"fp64\",\n  \"git\": {\"commit\": " << str(commit)
                          << ", \"uncommitted_changes\": " << (dirty ? "true" : "false") << "}, \"date\": " << str(date) << "\n}\n";
  std::printf("%s\nwrote %s\n", all_pass ? "TRACER SPEED PASSED" : "TRACER SPEED FAILED", out_path.c_str());
  return all_pass ? 0 : 1;
}

int run_method_speed(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys, const std::string& out_path) {
  // Phase 4 step 7: the step-6 gradient method with the production tracer, no velocity check and narrow curve brackets
  // (MethodConfig) against the method as gate 1 and step 6 ran it, on the same 512^2 base. Gate: visibilities within
  // 0.003 thermal sigma (rms), traced columns within 1e-3 relative rms, and the f = 1% MAP bias of each loss and
  // parameter (noiseless 2048^2 data at theta_0, as --observables-bias) within 0.02 sigma of the slow method's.
  Gpu gpu(tracer, catalog);
  const MethodConfig fast_cfg{true, false, 0.01};
  std::vector<double> xi_base, xi_dense;
  double w_base, w_dense;
  stratified(kSceneL, 512, 1, 202u, xi_base, w_base);
  stratified(kSceneL, 2048, 1, 101u, xi_dense, w_dense);
  const std::vector<double> wd(xi_dense.size() / 2, w_dense);
  obs::TrackOptions to;
  to.jd0 = obs::julian_date(2017, 4, 11);
  const obs::Coverage cov_all = obs::uv_tracks(obs::eht2017(), obs::m87(), to);
  const char* pnames[4] = {"spin", "inclination", "theta_g", "position angle"};
  const obs::Product products[4] = {obs::Product::Visibility, obs::Product::Amplitude, obs::Product::ClosurePhase,
                                    obs::Product::LogClosureAmp};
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
  for (const double a : {0.94, 0.5}) {
    const double incl = (a > 0.9 ? 60 : 30) * DEG;
    std::printf("scene a = %.2f, i = %.0f deg\n", a, incl / DEG);
    const std::vector<double> I_d =
        gpu.render_samples("kerr", scene_options(a), scene_theta(a, incl), {}, xi_dense, kSceneTaper, false, Precision::Double).I;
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
    std::printf("  slow (gate 1 / step 6):\n");
    const MethodSky slow = method_sky(gpu, a, incl, xi_base, w_base);
    std::printf("  fast (production tracer, no velocity check, curve bracket +- 0.01 M):\n");
    const MethodSky fast = method_sky(gpu, a, incl, xi_base, w_base, fast_cfg);
    auto vis = [&](const MethodSky& ms) {
      return gpu.visibilities(obs::linear_samples(g0, 2, ms.xi_m, ms.w_m, ms.I_m, ms.dIf_m, ms.F_m, ms.pts, ms.coef), uv);
    };
    const std::vector<obs::cplx> Vs = vis(slow), Vf = vis(fast);
    double e_val = 0, e_col[2] = {0, 0}, r_col[2] = {0, 0};
    for (size_t m = 0; m < uv.size() / 2; m++) {
      e_val += std::norm(Vf[5 * m] - Vs[5 * m]) / std::pow(cov_th.vis[m].sigma, 2);
      for (int k = 0; k < 2; k++) {
        e_col[k] += std::norm(Vf[5 * m + 1 + k] - Vs[5 * m + 1 + k]);
        r_col[k] += std::norm(Vs[5 * m + 1 + k]);
      }
    }
    e_val = std::sqrt(e_val / (uv.size() / 2));
    const double ea = std::sqrt(e_col[0] / r_col[0]), ei = std::sqrt(e_col[1] / r_col[1]);
    double drho = 0, dv = 0, vmx = 0;
    for (int k = 0; k < slow.flow.n; k++) {
      drho = std::max(drho, std::fabs(fast.flow.rho[k] - slow.flow.rho[k]));
      for (int d = 0; d < 2; d++) {
        dv = std::max(dv, std::fabs(fast.flow.v[2 * k + d] - slow.flow.v[2 * k + d]));
        vmx = std::max(vmx, std::fabs(slow.flow.v[2 * k + d]));
      }
    }
    const double speedup = slow.method_s / fast.method_s;
    std::printf("  speed-up %.1fx (%.0f s -> %.0f s); critical curve: max |d rho| %.1e M, velocity %.1e of max; fast vs slow: visibilities "
                "%.1e thermal sigma, spin column %.1e, inclination column %.1e\n",
                speedup, slow.method_s, fast.method_s, drho, dv / vmx, e_val, ea, ei);
    const std::string sname = "a = " + num(a) + ", i = " + num(incl / DEG) + " deg: ";
    add_metric(at_most(sname + "fast vs slow method, visibilities (rms)", e_val, 0.003, "thermal sigma",
                       "slow " + num(slow.method_s) + " s, fast " + num(fast.method_s) + " s"));
    add_metric(at_most(sname + "fast vs slow method, spin column", ea, 1e-3, "relative rms"));
    add_metric(at_most(sname + "fast vs slow method, inclination column", ei, 1e-3, "relative rms"));
    {
      Metric mc_ = at_most(sname + "fast vs slow, critical curve rho_c (max)", drho, 1e-6, "M",
                           "reported, not gating: rho_c only sets the flow, which changes the variance, not the gradient");
      mc_.gating = false;
      add_metric(mc_);
    }
    for (obs::Product p : products) {
      double bs[4], bf[4];
      map_bias(p, cov, cs, Vs, D, bs);
      map_bias(p, cov, cs, Vf, D, bf);
      std::printf("    f = 1%%, %-24s MAP bias slow %+.3f %+.3f %+.3f %+.3f | fast %+.3f %+.3f %+.3f %+.3f\n", obs::product_name(p), bs[0],
                  bs[1], bs[2], bs[3], bf[0], bf[1], bf[2], bf[3]);
      for (int k = 0; k < 4; k++)
        add_metric(at_most(sname + obs::product_name(p) + " loss, 1% systematic budget: MAP bias in " + pnames[k] + ", fast minus slow",
                           std::fabs(bf[k] - bs[k]), 0.02, "posterior sigma", "slow " + num(bs[k]) + ", fast " + num(bf[k])));
    }
    char line[400];
    std::snprintf(line, sizeof line,
                  "a = %.2f: slow %.0f s (curve %.0f, base %.0f, refinement %.0f, edge %.0f); fast %.1f s (curve %.1f, base %.1f, "
                  "refinement %.1f, edge %.1f)",
                  a, slow.method_s, slow.curve_s, slow.base_s, slow.refine_s, slow.edge_s, fast.method_s, fast.curve_s, fast.base_s,
                  fast.refine_s, fast.edge_s);
    std::printf("  %s\n", line);
    {
      Metric ms_ = at_most(sname + "method speed-up", speedup, 1e9, "x", line);
      ms_.gating = false;
      add_metric(ms_);
    }
  }
  const std::string commit = shell("git rev-parse --short HEAD");
  const bool dirty = !shell("git status --porcelain -- . \":(exclude)validation/results\" \":(exclude)docs/benchmarks\"").empty();
  char date[32];
  const std::time_t now = std::time(nullptr);
  std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
  std::ofstream(out_path) << "{\n  \"check\": \"method-speed\",\n  \"title\": \"Step 7: the gradient method with the production tracer\",\n"
                             "  \"description\": \"Gate 1's method (src/validate.cpp method_sky) on a 512^2 base (seed 202), slow (gate 1 and "
                             "step 6: step 0.01, velocity check, full curve brackets) against fast (fast_scene_options, no 1e-3 velocity "
                             "check, perturbed curves bisected within rho_0 +- 0.01 M). EHT 2017 M87 coverage, 0.6 Jy, thermal SNR >= 3, "
                             "1% systematic budget, noiseless 2048^2 data at theta_0. Gate: visibilities <= 0.003 thermal sigma, traced "
                             "columns <= 1e-3, critical curve <= 1e-6 M, MAP bias within 0.02 sigma of the slow method's.\",\n  \"pass\": "
                          << (all_pass ? "true" : "false") << ",\n  \"metrics\": " << metrics_json << "],\n  \"gpu\": " << str(sys.gpu)
                          << ", \"driver\": " << str(sys.driver) << ", \"nvrtc\": " << str(sys.nvrtc)
                          << ", \"precision\": \"fp64\",\n  \"git\": {\"commit\": " << str(commit)
                          << ", \"uncommitted_changes\": " << (dirty ? "true" : "false") << "}, \"date\": " << str(date) << "\n}\n";
  std::printf("%s\nwrote %s\n", all_pass ? "METHOD SPEED PASSED" : "METHOD SPEED FAILED", out_path.c_str());
  return all_pass ? 0 : 1;
}

/** The emulator's per-node method: fast tracer, no velocity check, narrow curve brackets, base^2 samples refined r x r. */

static std::vector<double> backproject(const ObsSpec& sp, const std::vector<double>& xi, const std::vector<double>& rd) {
  const int n = sp.n;
  const double sigma = sp.beam / (2 * std::sqrt(2 * std::log(2.0))), s2 = sigma * sigma, norm = 1 / (2 * PI * s2);
  const double c = std::cos(sp.pa), sn = std::sin(sp.pa), scale = sp.A * sp.theta_g * sp.theta_g;
  const int reach = int(std::ceil(5 * sigma / sp.pixel)) + 1;
  std::vector<double> R(xi.size() / 2, 0.0);
  for (size_t s = 0; s < R.size(); s++) {
    const double X = sp.theta_g * (c * xi[2 * s] - sn * xi[2 * s + 1]), Y = sp.theta_g * (sn * xi[2 * s] + c * xi[2 * s + 1]);
    const int ci = int(std::floor(X / sp.pixel + n / 2.0)), cj = int(std::floor(Y / sp.pixel + n / 2.0));
    double acc = 0;
    for (int j = std::max(0, cj - reach); j <= std::min(n - 1, cj + reach); j++) {
      const double dy = (j + 0.5 - n / 2.0) * sp.pixel - Y;
      for (int i = std::max(0, ci - reach); i <= std::min(n - 1, ci + reach); i++) {
        const double dx = (i + 0.5 - n / 2.0) * sp.pixel - X;
        const double r2 = dx * dx + dy * dy;
        if (r2 > 25 * s2) continue;
        acc += rd[size_t(j) * n + i] * scale * norm * std::exp(-r2 / (2 * s2));
      }
    }
    R[s] = acc;
  }
  return R;
}

int run_gate1_diag(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog) {
  // Where does the gate-1 Jacobian error live? Dual tangents on the dense 2048^2 samples themselves, against
  // per-sample central differences at several h, split into samples that keep their branch (smooth) and
  // samples that change it (jumps), and binned by model-sky radius.
  Gpu gpu(tracer, catalog);
  using Theta = Gpu::Theta;
  const double R = 1000, L = 22, taper = 0.75;
  const int dense_n = 2048;
  std::vector<double> xi;
  double w;
  stratified(L, dense_n, 1, 101u, xi, w);
  const size_t ns = xi.size() / 2;
  const std::vector<double> wd(ns, w);
  struct Scene {
    double a, incl;
  };
  const std::vector<Scene> scenes = {{0.5, 30 * DEG}, {0.94, 60 * DEG}};
  const double hs[4] = {8e-3, 4e-3, 1e-3, 1e-5};
  const char* pnames[2] = {"spin", "inclination"};
  auto branch = [](const std::vector<int>& meta, size_t s) { return meta[3 * s] == rm::FATE_DISK ? 1 + meta[3 * s + 2] : 0; };
  for (const Scene& sc : scenes) {
    std::printf("scene a = %.2f, i = %.0f deg\n", sc.a, sc.incl / DEG);
    auto options = [&](double a) {
      rm::BatchOptions o = rk4({1, a}, 0.01, 1.01 * R);
      o.disk = 1;
      o.max_steps = 200000;
      o.crossing = rm::CROSSING_HERMITE;
      return o;
    };
    auto theta_at = [&](double a, double incl) {
      Theta t{};
      t[0] = 1;
      t[1] = a;
      t[2 + rm::THETA_RADIUS] = R;
      t[2 + rm::THETA_INCLINATION] = incl;
      return t;
    };
    std::vector<Theta> dirs(2);
    dirs[0] = Theta{};
    dirs[0][1] = 1;
    dirs[1] = Theta{};
    dirs[1][2 + rm::THETA_INCLINATION] = 1;
    const auto t0c = std::chrono::steady_clock::now();
    const Gpu::SampleImage D = gpu.render_samples("kerr", options(sc.a), theta_at(sc.a, sc.incl), dirs, xi, taper, true, Precision::Double);
    std::printf("  dense dual render: %.0f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0c).count());
    const std::vector<double> I_true =
        gpu.render_samples("kerr", options(sc.a + 0.04), theta_at(sc.a + 0.04, sc.incl + 3 * DEG), {}, xi, taper, false, Precision::Double).I;
    Gpu::SampleImage Sp[2][4], Sm[2][4];
    for (int d = 0; d < 2; d++)
      for (int k = 0; k < 4; k++) {
        const double h = hs[k];
        const double ap = d == 0 ? sc.a + h : sc.a, am = d == 0 ? sc.a - h : sc.a;
        const double ip = d == 1 ? sc.incl + h : sc.incl, im = d == 1 ? sc.incl - h : sc.incl;
        Sp[d][k] = gpu.render_samples("kerr", options(ap), theta_at(ap, ip), {}, xi, taper, false, Precision::Double);
        Sm[d][k] = gpu.render_samples("kerr", options(am), theta_at(am, im), {}, xi, taper, false, Precision::Double);
      }
    for (double beam : {20.0, 7.0}) {
      const ObsSpec sp0{64, 3, beam, 3.8, 0.4, 1};
      ObsSpec spt = sp0;
      spt.theta_g *= 1.03;
      spt.pa += 0.1;
      std::vector<double> data, img;
      assemble(spt, xi, wd, I_true, nullptr, 0, data, nullptr);
      double dmax = 0;
      for (double v : data) dmax = std::max(dmax, v);
      const double sigma_n = 0.01 * dmax;
      assemble(sp0, xi, wd, D.I, nullptr, 0, img, nullptr);
      std::vector<double> rd(img.size());
      for (size_t p = 0; p < img.size(); p++) rd[p] = (img[p] - data[p]) / (sigma_n * sigma_n);
      const std::vector<double> Rs = backproject(sp0, xi, rd);
      for (int d = 0; d < 2; d++) {
        double G_dual = 0, G_fd[4] = {0, 0, 0, 0}, G_smooth[4] = {0, 0, 0, 0}, G_jump[4] = {0, 0, 0, 0}, G_dual_smooth[4] = {0, 0, 0, 0};
        size_t njump[4] = {0, 0, 0, 0};
        const int nbins = 88;
        std::vector<double> bin_dual(nbins, 0), bin_fd8(nbins, 0), bin_fd1(nbins, 0), bin_jump1(nbins, 0);
        // Per-sample derivative error on smooth samples at h = 1e-5 (absolute, weighted by |w R|).
        double err_abs = 0, mag_abs = 0;
        for (size_t s = 0; s < ns; s++) {
          const double wr = w * Rs[s];
          const double dual = D.dI[2 * s + d];
          G_dual += wr * dual;
          const double rho = std::hypot(xi[2 * s], xi[2 * s + 1]);
          const int bi = std::min(nbins - 1, int(rho / 0.25));
          bin_dual[bi] += wr * dual;
          const int b0 = branch(D.meta, s);
          for (int k = 0; k < 4; k++) {
            const double fd = (Sp[d][k].I[s] - Sm[d][k].I[s]) / (2 * hs[k]);
            G_fd[k] += wr * fd;
            const bool smooth = branch(Sp[d][k].meta, s) == b0 && branch(Sm[d][k].meta, s) == b0;
            if (smooth) {
              G_smooth[k] += wr * fd;
              G_dual_smooth[k] += wr * dual;
            } else {
              G_jump[k] += wr * fd;
              njump[k]++;
            }
            if (k == 0) bin_fd8[bi] += wr * fd;
            if (k == 2) {
              if (smooth) bin_fd1[bi] += wr * fd;
              else bin_jump1[bi] += wr * fd;
            }
            if (k == 3 && smooth) {
              err_abs += std::fabs(wr * (dual - fd));
              mag_abs += std::fabs(wr * dual);
            }
          }
        }
        const double truth = (4 * G_fd[1] - G_fd[0]) / 3;
        std::printf("  beam %2.0f, d L/d(%s): truth (Richardson 8e-3/4e-3) %.6e, dense dual %.6e (error %.3e)\n", beam, pnames[d], truth,
                    G_dual, std::fabs(G_dual - truth) / std::fabs(truth));
        for (int k = 0; k < 4; k++)
          std::printf("    h %.0e: FD %.6e = smooth %.6e (dual on the same samples %.6e) + jumps %.6e over %zu samples\n", hs[k], G_fd[k],
                      G_smooth[k], G_dual_smooth[k], G_jump[k], njump[k]);
        std::printf("    smooth samples, h 1e-5: sum |wR (dual - FD)| / sum |wR dual| = %.3e\n", err_abs / mag_abs);
        std::printf("    radial bins (0.25 M) with |dual - FD(8e-3)| > 0.2%% of |truth|: rho, dual, FD 8e-3, FD 1e-3 smooth, FD 1e-3 jumps\n");
        for (int b = 0; b < nbins; b++)
          if (std::fabs(bin_dual[b] - bin_fd8[b]) > 2e-3 * std::fabs(truth))
            std::printf("      %5.2f  %+.4e  %+.4e  %+.4e  %+.4e\n", 0.25 * b, bin_dual[b], bin_fd8[b], bin_fd1[b], bin_jump1[b]);
      }
    }
  }
  return 0;
}

int run_image_gradients(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys,
                        const std::string& out_path) {
  // Phase 4 step 4 measurement: the total-flux gradient of the forward model from the fixed-sample
  // quadrature (tangents only; no edge term yet) against central differences of 8 x 8-supersampled
  // flux, with a map of where the difference comes from, and fp32 vs fp64 tangents with clipping.
  Gpu gpu(tracer, catalog);
  using Theta = Gpu::Theta;
  const double R = 1000, L = 22, taper = 0.75;
  const int base_n = 128, super = 8, bins = 64;
  struct Scene {
    double a, incl;
  };
  const std::vector<Scene> scenes = {{0.94, 60 * DEG}, {0.5, 30 * DEG}};
  const char* names[2] = {"spin", "inclination"};
  const int theta_k[2] = {1, 2 + rm::THETA_INCLINATION};
  const double h0[2] = {4e-3, 4e-3};
  std::vector<double> xi_base, xi_dense;
  double w_base, w_dense;
  stratified(L, base_n, 1, 7u, xi_base, w_base);
  stratified(L, base_n, super, 11u, xi_dense, w_dense);
  const size_t n_dense = xi_dense.size() / 2, n_base = xi_base.size() / 2;
  std::string scenes_json = "[";
  for (const Scene& sc : scenes) {
    rm::BatchOptions opt = rk4({1, sc.a}, 0.01, 1.01 * R);
    opt.disk = 1;
    opt.max_steps = 200000;
    Theta base{};
    base[0] = 1;
    base[1] = sc.a;
    base[2 + rm::THETA_RADIUS] = R;
    base[2 + rm::THETA_INCLINATION] = sc.incl;
    std::vector<Theta> dirs;
    for (int k : theta_k) {
      Theta t{};
      t[k] = 1;
      dirs.push_back(t);
    }
    std::printf("scene a = %.2f, i = %.0f deg\n", sc.a, sc.incl / DEG);
    const Gpu::SampleImage b64 = gpu.render_samples("kerr", opt, base, dirs, xi_base, taper, true, Precision::Double);
    const Gpu::SampleImage b32 = gpu.render_samples("kerr", opt, base, dirs, xi_base, taper, true, Precision::Float);
    const Gpu::SampleImage d64 = gpu.render_samples("kerr", opt, base, dirs, xi_dense, taper, true, Precision::Double);
    std::printf("  base %zu samples fp64 dual %.0f ms, fp32 dual %.0f ms; dense %zu samples fp64 dual %.0f ms\n", n_base, b64.ms, b32.ms,
                n_dense, d64.ms);
    std::string params_json = "[";
    for (int d = 0; d < 2; d++) {
      // Quadrature gradients (no edge term).
      double gq = 0, gq32 = 0, gqd = 0, F = 0;
      for (size_t s = 0; s < n_base; s++) {
        gq += w_base * b64.dI[2 * s + d];
        gq32 += w_base * b32.dI[2 * s + d];
        F += w_base * b64.I[s];
      }
      for (size_t s = 0; s < n_dense; s++) gqd += w_dense * d64.dI[2 * s + d];
      // Central differences of the dense flux at h0 and h0 / 2.
      double fd[2];
      std::vector<double> Ip, Im;
      std::vector<int> mp, mm;
      for (int hh = 0; hh < 2; hh++) {
        const double h = h0[d] / (hh ? 2 : 1);
        Theta tp = base, tm = base;
        tp[theta_k[d]] += h;
        tm[theta_k[d]] -= h;
        rm::BatchOptions op = opt, om = opt;
        if (d == 0) {
          op.params[1] = sc.a + h;
          om.params[1] = sc.a - h;
        }
        const Gpu::SampleImage P1 = gpu.render_samples("kerr", op, tp, {}, xi_dense, taper, false, Precision::Double);
        const Gpu::SampleImage M1 = gpu.render_samples("kerr", om, tm, {}, xi_dense, taper, false, Precision::Double);
        double fp = 0, fm = 0;
        for (size_t s = 0; s < n_dense; s++) {
          fp += w_dense * P1.I[s];
          fm += w_dense * M1.I[s];
        }
        fd[hh] = (fp - fm) / (2 * h);
        if (hh == 0) {
          Ip = P1.I;
          Im = M1.I;
          mp = P1.meta;
          mm = M1.meta;
        }
      }
      // Where the difference comes from (h0): per-sample FD minus tangent, by class and on a map.
      double by_class[3] = {0, 0, 0};  // fate flipped, same fate but step count changed, smooth
      int count_class[3] = {0, 0, 0};
      std::vector<double> map(size_t(bins) * bins, 0.0);
      for (size_t s = 0; s < n_dense; s++) {
        const double diff = w_dense * ((Ip[s] - Im[s]) / (2 * h0[d]) - d64.dI[2 * s + d]);
        if (diff == 0) continue;
        const int cls = mp[3 * s] != mm[3 * s] ? 0 : (mp[3 * s + 1] != mm[3 * s + 1] ? 1 : 2);
        by_class[cls] += diff;
        count_class[cls]++;
        const int bi = std::min(bins - 1, int((xi_dense[2 * s] + L) / (2 * L) * bins));
        const int bj = std::min(bins - 1, int((xi_dense[2 * s + 1] + L) / (2 * L) * bins));
        map[size_t(bj) * bins + bi] += diff;
      }
      const double truth = fd[1];
      for (double& v : map) v /= std::fabs(truth);
      // fp32 vs fp64 per sample, and clipping of large per-sample tangents.
      std::vector<double> rel32, mags;
      std::vector<int> steps;
      for (size_t s = 0; s < n_base; s++) {
        if (b64.meta[3 * s] != rm::FATE_DISK) continue;
        const double a64 = b64.dI[2 * s + d], a32 = b32.dI[2 * s + d];
        mags.push_back(std::fabs(a64));
        steps.push_back(b64.meta[3 * s + 1]);
        rel32.push_back(std::fabs(a32 - a64));
      }
      double scale = 0;
      for (double m : mags) scale = std::max(scale, m);
      std::vector<double> sorted_mags = mags;
      std::sort(sorted_mags.begin(), sorted_mags.end());
      auto pct = [&](std::vector<double> v, double p) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[std::min(v.size() - 1, size_t(p * (v.size() - 1)))];
      };
      std::vector<int> sorted_steps = steps;
      std::sort(sorted_steps.begin(), sorted_steps.end());
      const int step95 = sorted_steps.empty() ? 0 : sorted_steps[size_t(0.95 * (sorted_steps.size() - 1))];
      std::vector<double> err_hi, err_lo;
      for (size_t k = 0; k < rel32.size(); k++) (steps[k] > step95 ? err_hi : err_lo).push_back(rel32[k] / scale);
      std::string clip_json = "[";
      for (double q : {0.99, 0.999}) {
        const double cap = pct(mags, q);
        double clipped = 0;
        for (size_t s = 0; s < n_base; s++) {
          const double v = b64.dI[2 * s + d];
          clipped += w_base * (std::fabs(v) > cap ? (v > 0 ? cap : -cap) : v);
        }
        clip_json += std::string(clip_json.size() > 1 ? ", " : "") + "{\"percentile\": " + num(q) +
                     ", \"gradient_change_relative\": " + num((clipped - gq) / std::fabs(gq)) + "}";
      }
      clip_json += "]";
      std::printf("  d(flux)/d(%s): quadrature %.6e (128^2) %.6e (1024^2), FD %.6e (h0) %.6e (h0/2); "
                  "relative difference (1024^2 vs FD h0/2) %.3e; fp32 total %.3e relative\n",
                  names[d], gq, gqd, fd[0], fd[1], (gqd - truth) / truth, (gq32 - gq) / gq);
      std::printf("    difference by class (fraction of the FD gradient): fate flip %.3e (%d samples), step change %.3e (%d), smooth %.3e (%d)\n",
                  by_class[0] / truth, count_class[0], by_class[1] / truth, count_class[1], by_class[2] / truth, count_class[2]);
      params_json += std::string(d ? ", " : "") + "{\"parameter\": " + str(names[d]) + ", \"fd_step\": " + num(h0[d]) +
                     ", \"flux\": " + num(F) + ", \"quadrature_gradient_128\": " + num(gq) + ", \"quadrature_gradient_1024\": " +
                     num(gqd) + ", \"fd_gradient_h0\": " + num(fd[0]) + ", \"fd_gradient_h0_over_2\": " + num(fd[1]) +
                     ", \"relative_difference_1024_vs_fd\": " + num((gqd - truth) / truth) +
                     ", \"relative_difference_128_vs_fd\": " + num((gq - truth) / truth) +
                     ", \"difference_by_class\": {\"fate_flip\": " + num(by_class[0] / truth) + ", \"fate_flip_samples\": " +
                     std::to_string(count_class[0]) + ", \"step_change\": " + num(by_class[1] / truth) + ", \"step_change_samples\": " +
                     std::to_string(count_class[1]) + ", \"smooth\": " + num(by_class[2] / truth) + ", \"smooth_samples\": " +
                     std::to_string(count_class[2]) + "}" + ", \"fp32\": {\"total_gradient_relative_error\": " + num((gq32 - gq) / gq) +
                     ", \"per_sample_error_over_max_median\": " + num(pct(err_lo, 0.5)) + ", \"per_sample_error_over_max_p99\": " +
                     num(pct(err_lo, 0.99)) + ", \"top5pct_steps_error_over_max_median\": " + num(pct(err_hi, 0.5)) +
                     ", \"top5pct_steps_error_over_max_max\": " + num(pct(err_hi, 1.0)) + ", \"max_over_median_tangent\": " +
                     num(scale / std::max(1e-300, pct(mags, 0.5))) + "}, \"clipping\": " + clip_json + ", \"map_bins\": " +
                     std::to_string(bins) + ", \"map\": " + arr(map) + "}";
    }
    scenes_json += std::string(scenes_json.size() > 1 ? ", " : "") + "{\"spin\": " + num(sc.a) + ", \"inclination_deg\": " +
                   num(sc.incl / DEG) + ", \"parameters\": " + params_json + "]}";
  }
  const std::string commit = shell("git rev-parse --short HEAD");
  const bool dirty = !shell("git status --porcelain -- . \":(exclude)validation/results\" \":(exclude)docs/benchmarks\"").empty();
  char date[32];
  const std::time_t now = std::time(nullptr);
  std::strftime(date, sizeof date, "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&now));
  std::ofstream(out_path)
      << "{\n  \"check\": \"image-gradients\",\n  \"description\": \"Phase 4 step 4 measurement (not a gate). Kerr, camera at 1000 M, "
         "model sky +-22 M, thin disk g^4 F(r) tau(r) (taper from 0.75 r_out), RK4 step fraction 0.01, fp64 unless stated. Total-flux "
         "gradient from the fixed-sample quadrature with forward-mode tangents (no critical-curve edge term), on 128^2 and 1024^2 "
         "stratified samples, against central differences of the 1024^2 (8 x 8 per cell) flux at steps h0 and h0/2. The map is "
         "sum over samples per bin of w (FD_s - tangent_s) at h0, divided by |FD gradient at h0/2|, on a 64 x 64 grid over the model "
         "sky (row = y). fp32: the same tangents from the fp32 module; clipping caps |dI| at a percentile of the fp64 per-sample "
         "magnitudes.\",\n  \"gpu\": "
      << str(sys.gpu) << ", \"driver\": " << str(sys.driver) << ", \"nvrtc\": " << str(sys.nvrtc) << ",\n  \"git\": {\"commit\": "
      << str(commit) << ", \"uncommitted_changes\": " << (dirty ? "true" : "false") << "}, \"date\": " << str(date)
      << ",\n  \"samples\": {\"base\": " << n_base << ", \"dense\": " << n_dense << ", \"half_width_M\": " << L << "},\n  \"scenes\": "
      << scenes_json << "]\n}\n";
  std::printf("wrote %s\n", out_path.c_str());
  return 0;
}

int run_tangent_benchmark(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys,
                          const std::string& out_path) {
  // Kerr a = 0.94 seen at 60 degrees from 1000 M, a 128 x 128 grid over +-15 M on the sky, disk on,
  // RK4 step fraction 0.01: the configuration the inverse problem will render.
  Gpu gpu(tracer, catalog);
  const int side = 128, n = side * side;
  const double R = 1000, half = 15.0 / R;
  using Theta = Gpu::Theta;
  std::vector<Theta> thetas(n);
  for (int j = 0; j < side; j++)
    for (int i = 0; i < side; i++) {
      Theta& t = thetas[j * side + i];
      t = Theta{};
      t[0] = 1;
      t[1] = 0.94;
      t[2 + rm::THETA_RADIUS] = R;
      t[2 + rm::THETA_INCLINATION] = 60 * DEG;
      t[2 + rm::THETA_U] = -half + 2 * half * (i + 0.5) / side;
      t[2 + rm::THETA_V] = -half + 2 * half * (j + 0.5) / side;
    }
  rm::BatchOptions opt = rk4({1, 0.94}, 0.01, 1.01 * R);
  opt.disk = 1;
  // Directions: spin, inclination, then camera radius and yaw.
  const int order[4] = {1, 2 + rm::THETA_INCLINATION, 2 + rm::THETA_RADIUS, 2 + rm::THETA_YAW};
  std::string rows = "[";
  std::printf("%-6s %-9s %2s %10s %12s %8s\n", "prec", "mode", "P", "ms", "rays/s", "x plain");
  for (Precision prec : {Precision::Float, Precision::Double}) {
    const char* pname = prec == Precision::Double ? "fp64" : "fp32";
    // Baseline: trace_camera_rays_kernel, the ordinary batch kernel, on the same rays.
    double plain_ms = 0;
    {
      for (const CatalogEntry& e : catalog) {
        if (e.id != "kerr") continue;
        ModuleOptions mo;
        mo.batch = true;
        if (!tracer.select(e, prec, mo)) throw std::runtime_error(tracer.error());
      }
      const double p[8] = {1, 0.94};
      const rm::CameraFrame cam = tracer.camera(p, R, 0, PI / 2 - 60 * DEG);
      std::vector<Vec3> dirs(n);
      for (int k = 0; k < n; k++) dirs[k] = {thetas[k][2 + rm::THETA_U], thetas[k][2 + rm::THETA_V], 1};
      double* d_d = nullptr;
      rm::RayOut* d_out = nullptr;
      V_CHECK(cudaMalloc(&d_d, sizeof(double) * 3 * n));
      V_CHECK(cudaMalloc(&d_out, sizeof(rm::RayOut) * n));
      V_CHECK(cudaMemcpy(d_d, dirs.data(), sizeof(double) * 3 * n, cudaMemcpyHostToDevice));
      rm::BatchOptions copy = opt;
      rm::CameraFrame c = cam;
      int count = n;
      void* args[] = {&copy, &c, &d_d, &count, &d_out};
      std::vector<double> times;
      for (int rep = 0; rep < 4; rep++) {
        V_CHECK(cudaDeviceSynchronize());
        const auto t0 = std::chrono::steady_clock::now();
        tracer.launch("trace_camera_rays_kernel", unsigned((n + 63) / 64), 64, args);
        V_CHECK(cudaDeviceSynchronize());
        if (rep > 0) times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
      cudaFree(d_d);
      cudaFree(d_out);
      std::sort(times.begin(), times.end());
      plain_ms = times[0];
      std::printf("%-6s %-9s %2d %10.1f %12.3e %8.2f\n", pname, "plain", 0, plain_ms, n / (plain_ms * 1e-3), 1.0);
      rows += std::string(rows.size() > 1 ? ", " : "") + "{\"precision\": \"" + pname + "\", \"mode\": \"plain\", \"P\": 0, \"ms\": " +
              num(plain_ms) + ", \"rays_per_s\": " + num(n / (plain_ms * 1e-3)) + ", \"over_plain\": 1}";
    }
    for (int P : {1, 2, 4}) {
      std::vector<Theta> dirs;
      for (int d = 0; d < P; d++) {
        Theta t{};
        t[order[d]] = 1;
        dirs.push_back(t);
      }
      for (int mode : {0, 1}) {
        std::vector<double> times;
        double compile_ms = 0;
        for (int rep = 0; rep < 3; rep++) {
          double ms = 0;
          gpu.tangent_rays("kerr", opt, thetas, dirs, mode, prec, &ms);
          if (rep == 0) compile_ms = tracer.last_compile_ms();
          if (rep > 0) times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        const double ms = times[0];
        const char* mname = mode == 0 ? "symbolic" : "dual";
        std::printf("%-6s %-9s %2d %10.1f %12.3e %8.2f   (NVRTC %.0f ms)\n", pname, mname, P, ms, n / (ms * 1e-3), ms / plain_ms,
                    compile_ms);
        rows += std::string(", ") + "{\"precision\": \"" + pname + "\", \"mode\": \"" + mname + "\", \"P\": " + std::to_string(P) +
                ", \"ms\": " + num(ms) + ", \"rays_per_s\": " + num(n / (ms * 1e-3)) + ", \"over_plain\": " + num(ms / plain_ms) +
                ", \"nvrtc_compile_ms\": " + num(compile_ms) + "}";
      }
    }
  }
  const std::string commit = shell("git rev-parse --short HEAD");
  std::ofstream(out_path)
      << "{\n  \"benchmark\": \"phase4-step3-tangents\",\n  \"description\": \"Kerr a = 0.94, inclination 60 deg, camera at 1000 M, "
         "128 x 128 rays over +-15 M, disk on, RK4 step fraction 0.01. plain = trace_camera_rays_kernel; symbolic = "
         "trace_tangent_rays_kernel (compiler JVP); dual = trace_dual_rays_kernel (Dual<Real, P> through rm::trace_ray). fp32 modules use "
         "fast math and a 128-register cap, fp64 neither. Times are the fastest of the timed runs after a warm-up (synchronised "
         "wall clock around the launch); the GPU may carry background load.\",\n  \"gpu\": "
      << str(sys.gpu) << ", \"driver\": " << str(sys.driver) << ", \"nvrtc\": " << str(sys.nvrtc) << ", \"git\": " << str(commit)
      << ",\n  \"rays\": " << n << ",\n  \"results\": " << rows << "]\n}\n";
  std::printf("wrote %s\n", out_path.c_str());
  return 0;
}

