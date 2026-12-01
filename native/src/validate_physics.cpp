// fp64 physics and ray-sensitivity validation checks (orbits, deflection, shadows, convergence, sensitivities).

#include "validate_internal.h"

namespace rm_val {

// --- Schwarzschild sweep angle (shared by deflection and convergence) ---------------------

struct SweepRay {
  double b, traced, exact;
  int steps, fate;
};

/**
 * Rays entering at x = start_x with offsets b0 in the equatorial plane, moving
 * in -x; each one's swept angle against the exact orbit integral for its own
 * L/E and its actual start and end radius.
 */
std::vector<SweepRay> schwarzschild_sweeps(Gpu& gpu, const rm::BatchOptions& o, const std::vector<double>& b0, double start_x) {
  std::vector<Vec3> starts, dirs;
  for (double b : b0) {
    starts.push_back({start_x, b, 0});
    dirs.push_back({-1, 0, 0});
  }
  std::vector<SweepRay> out;
  for (const rm::RayOut& r : gpu.coordinate_rays(o, starts, dirs)) {
    const double b = std::fabs(r.y0[1] * r.y0[6] - r.y0[2] * r.y0[5]) / std::fabs(r.y0[4]);
    const double exact = an::schwarzschild_sweep(b, 1, radius(r.y0), radius(r.y));
    const double raw = std::atan2(r.y[2], r.y[1]) - std::atan2(r.y0[2], r.y0[1]);
    double traced = std::fabs(raw);
    for (int k = -4; k <= 4; k++) {  // the final position fixes the angle only modulo 2 pi
      const double c = std::fabs(raw + 2 * PI * k);
      if (std::fabs(c - exact) < std::fabs(traced - exact)) traced = c;
    }
    out.push_back({b, traced, exact, r.steps, r.fate});
  }
  return out;
}

// --- Checks ------------------------------------------------------------------------------

CheckResult check_deflection(Gpu& gpu) {
  gpu.use("schwarzschild");
  const std::vector<double> params = {1};
  const std::vector<double> b0 = {5.21, 5.25, 5.3, 5.5, 6, 7, 8, 10, 15, 20, 30, 50, 100, 300, 1000};
  const double start = 1e5, rtol = 1e-12;
  const auto ref = schwarzschild_sweeps(gpu, rk45(params, rtol, 2 * start), b0, start);
  const auto interactive = schwarzschild_sweeps(gpu, rk4(params, 0.03, 2 * start), b0, start);

  double worst = 0, worst_rk4 = 0;
  bool all_escaped = true;
  std::vector<double> b, err, err_rk4, deflection, series, steps;
  for (size_t i = 0; i < ref.size(); i++) {
    const double e = std::fabs(ref[i].traced - ref[i].exact);
    const double e4 = std::fabs(interactive[i].traced - interactive[i].exact);
    worst = std::max(worst, e);
    worst_rk4 = std::max(worst_rk4, e4);
    all_escaped = all_escaped && ref[i].fate == rm::FATE_ESCAPED;
    b.push_back(ref[i].b);
    err.push_back(e);
    err_rk4.push_back(e4);
    deflection.push_back(an::schwarzschild_deflection(ref[i].b, 1));
    const double bb = ref[i].b;
    series.push_back(4 / bb + 15 * PI / (4 * bb * bb));
    steps.push_back(ref[i].steps);
  }
  CheckResult c;
  c.id = "deflection";
  c.title = "Light deflection vs impact parameter (Schwarzschild)";
  c.description =
      "Rays enter at x = 1e5 M and leave past 2e5 M. The angle each sweeps around the hole is compared with the exact "
      "orbit integral phi = int du / sqrt(1/b^2 - u^2 + 2 M u^3) for its own b = L/E and its actual start and end "
      "radius (adaptive Simpson quadrature). The deflection column is the same integral between infinities minus pi.";
  c.metrics.push_back(at_most("max |swept angle - exact|, RK45 fp64 rtol 1e-12", worst, 1e-9, "rad"));
  c.metrics.push_back({"every reference ray escaped", "", all_escaped ? 1.0 : 0.0, 1, all_escaped, ""});
  c.metrics.push_back({"max |swept angle - exact|, interactive RK4 (step fraction 0.03)", "rad", worst_rk4, NAN, true,
                       "informational: the error of the interactive integrator"});
  c.data = "{\"b_over_M\": " + arr(b) + ", \"exact_deflection_rad\": " + arr(deflection) +
           ", \"weak_field_series_rad\": " + arr(series) + ", \"rk45_abs_error_rad\": " + arr(err) +
           ", \"rk4_interactive_abs_error_rad\": " + arr(err_rk4) + ", \"rk45_steps\": " + arr(steps) + "}";
  return c;
}

CheckResult check_schwarzschild_shadow(Gpu& gpu) {
  gpu.use("schwarzschild");
  const std::vector<double> params = {1};
  double p8[rm::MAX_PARAMS] = {1};
  const std::vector<double> distances = {4, 5, 6, 8, 10, 15, 26, 50, 100, 1000};
  std::vector<double> traced, predicted, err;
  double worst = 0;
  for (double R : distances) {
    const rm::CameraFrame cam = gpu.camera(p8, R, 0, 0);
    const rm::BatchOptions o = rk45(params, 1e-12, std::max(2 * R, 100.0));
    double lo = 0, hi = PI / 2;  // straight at the hole is captured; sideways escapes for R > 3M
    for (int it = 0; it < 60 && hi - lo > 1e-14; it++) {
      const double mid = 0.5 * (lo + hi);
      const int fate = gpu.camera_rays(o, cam, {Vec3{std::sin(mid), 0, std::cos(mid)}})[0].fate;
      if (fate == rm::FATE_CAPTURED) lo = mid;
      else if (fate == rm::FATE_ESCAPED) hi = mid;
      else throw std::runtime_error("shadow bisection: unfinished ray");
    }
    const double a = 0.5 * (lo + hi), p = an::schwarzschild_shadow_angle(R, 1);
    traced.push_back(a);
    predicted.push_back(p);
    err.push_back(std::fabs(a - p));
    worst = std::max(worst, std::fabs(a - p));
  }
  CheckResult c;
  c.id = "shadow-schwarzschild";
  c.title = "Schwarzschild shadow radius vs camera distance";
  c.description =
      "For a static observer at r, the angle between the direction to the hole and the shadow edge is found by "
      "bisection on ray fate (captured / escaped) and compared with sin(alpha) = sqrt(27) M sqrt(1 - 2M/r) / r.";
  c.metrics.push_back(at_most("max |traced - predicted| shadow angle, RK45 fp64 rtol 1e-12", worst, 1e-9, "rad"));
  c.data = "{\"camera_r_over_M\": " + arr(distances) + ", \"traced_rad\": " + arr(traced) + ", \"predicted_rad\": " +
           arr(predicted) + ", \"abs_error_rad\": " + arr(err) + "}";
  return c;
}

CheckResult check_kerr_shadow(Gpu& gpu) {
  gpu.use("kerr");
  const double D = 1e6;
  const std::vector<double> spins = {0.3, 0.6, 0.9, 0.99};
  const std::vector<double> inclinations = {17, 45, 90};
  double worst = 0;
  std::string configs = "[";
  int config_count = 0;
  for (double a : spins) {
    const std::vector<double> params = {1, a};
    const rm::BatchOptions o = rk45(params, 1e-12, 2 * D);
    const double r_pro = an::kerr_photon_orbit_prograde(a, 1), r_retro = an::kerr_photon_orbit_retrograde(a, 1);
    for (double inc : inclinations) {
      const double th = inc * DEG;
      const Vec3 n = {std::sin(th), 0, std::cos(th)}, ea = {0, 1, 0}, eb = {-std::cos(th), 0, std::sin(th)};
      // Bardeen's outline, sampled at spherical photon orbit radii.
      std::vector<std::array<double, 2>> pts;
      const int samples = 40;
      for (int i = 0; i < samples; i++) {
        const double r = r_pro + (r_retro - r_pro) * (i + 0.5) / samples;
        double alpha, beta2;
        an::kerr_shadow_point(r, a, 1, th, alpha, beta2);
        if (beta2 <= 0) continue;
        pts.push_back({alpha, std::sqrt(beta2)});
        pts.push_back({alpha, -std::sqrt(beta2)});
      }
      double amin = 1e300, amax = -1e300;
      for (auto& p : pts) {
        amin = std::min(amin, p[0]);
        amax = std::max(amax, p[0]);
      }
      const double ca = 0.5 * (amin + amax);
      auto ray_start = [&](double al, double be) {
        return Vec3{D * n[0] + al * ea[0] + be * eb[0], D * n[1] + al * ea[1] + be * eb[1], D * n[2] + al * ea[2] + be * eb[2]};
      };
      const Vec3 dir = {-n[0], -n[1], -n[2]};
      if (gpu.coordinate_rays(o, {ray_start(ca, 0)}, {dir})[0].fate != rm::FATE_CAPTURED)
        throw std::runtime_error("Kerr shadow: the outline centre is not inside the shadow");
      // Bisection along the line from the centre through each outline point: s = 1 is Bardeen's edge.
      std::vector<double> lo(pts.size(), 0.5), hi(pts.size(), 1.5);
      for (int it = 0; it < 48; it++) {
        std::vector<Vec3> starts, dirs;
        for (size_t k = 0; k < pts.size(); k++) {
          const double s = 0.5 * (lo[k] + hi[k]);
          starts.push_back(ray_start(ca + s * (pts[k][0] - ca), s * pts[k][1]));
          dirs.push_back(dir);
        }
        const auto res = gpu.coordinate_rays(o, starts, dirs);
        for (size_t k = 0; k < pts.size(); k++) {
          const double s = 0.5 * (lo[k] + hi[k]);
          if (res[k].fate == rm::FATE_CAPTURED) lo[k] = s;
          else hi[k] = s;
        }
      }
      double cfg_worst = 0, cfg_signed_mean = 0;
      std::vector<double> dev;
      for (size_t k = 0; k < pts.size(); k++) {
        const double s = 0.5 * (lo[k] + hi[k]);
        const double len = std::hypot(pts[k][0] - ca, pts[k][1]);
        dev.push_back((s - 1) * len);
        cfg_worst = std::max(cfg_worst, std::fabs((s - 1) * len));
        cfg_signed_mean += (s - 1) * len / pts.size();
      }
      worst = std::max(worst, cfg_worst);
      configs += std::string(config_count++ ? ", " : "") + "{\"a\": " + num(a) + ", \"inclination_deg\": " + num(inc) +
                 ", \"outline_points\": " + std::to_string(pts.size()) + ", \"max_abs_deviation_M\": " + num(cfg_worst) +
                 ", \"mean_signed_deviation_M\": " + num(cfg_signed_mean) + ", \"deviation_M\": " + arr(dev) + "}";
      std::printf("    Kerr shadow a = %.2f, i = %2.0f deg: %zu points, max deviation %.2e M\n", a, inc, pts.size(), cfg_worst);
    }
  }
  CheckResult c;
  c.id = "shadow-kerr";
  c.title = "Kerr shadow outline vs Bardeen (1973)";
  c.description =
      "Parallel rays from a plane 1e6 M away, at inclination i from the spin axis. Along the line from the outline's "
      "centre through each point (alpha, beta) of Bardeen's analytic edge, the capture boundary is found by bisection "
      "on ray fate; the deviation is its distance from Bardeen's point, in M (positive = traced edge outside). Starting "
      "at finite distance costs little here: light reaching a distant observer travels along the outgoing principal "
      "null direction l of the Kerr-Schild form g = eta + f l l, so the f l l correction to the initial momentum is "
      "of order (b / D)^2 ~ 1e-11.";
  c.metrics.push_back(at_most("max |traced - Bardeen| edge distance over a = 0.3, 0.6, 0.9, 0.99 and i = 17, 45, 90 deg", worst, 1e-4, "M"));
  c.data = "{\"observer_distance_M\": " + num(D) + ", \"configurations\": " + configs + "]}";
  return c;
}

/**
 * Circular equatorial geodesics at points (x, 0, 0) from g and its derivatives
 * evaluated on the GPU: Omega solves d_r g_tt + 2 Omega d_r g_tphi + Omega^2 d_r g_phiphi = 0
 * (prograde = larger root), and E = -(g_tt + Omega g_tphi) u^t. At (x, 0, 0), d_phi = x d_y.
 */
void circular_orbits(Gpu& gpu, const double* p8, const std::vector<double>& xs, bool pro, std::vector<double>& energy,
                     std::vector<double>& omega) {
  std::vector<double> pts, g, dg;
  for (double x : xs) pts.insert(pts.end(), {0, x, 0, 0});
  gpu.metric_eval(p8, pts, g, dg);
  energy.clear();
  omega.clear();
  for (size_t i = 0; i < xs.size(); i++) {
    const double x = xs[i];
    const double* G = &g[16 * i];
    const double* D = &dg[64 * i + 16];  // d/dx
    const double gtt = G[0], gtp = x * G[2], gpp = x * x * G[10];
    const double A = D[0], B = G[2] + x * D[2], C = 2 * x * G[10] + x * x * D[10];
    const double disc = std::sqrt(B * B - A * C);
    const double w1 = (-B + disc) / C, w2 = (-B - disc) / C;
    const double w = pro ? std::max(w1, w2) : std::min(w1, w2);
    const double ut = 1 / std::sqrt(-(gtt + 2 * w * gtp + w * w * gpp));
    energy.push_back(-(gtt + w * gtp) * ut);
    omega.push_back(w);
  }
}

/** Minimum of the circular-orbit energy E(x) on [lo, hi] by golden-section search: the ISCO. */
double isco_from_metric(Gpu& gpu, const double* p8, double lo, double hi, bool pro) {
  const double gr = (std::sqrt(5.0) - 1) / 2;
  std::vector<double> e, w;
  for (int it = 0; it < 120 && hi - lo > 1e-13; it++) {
    const double x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo);
    circular_orbits(gpu, p8, {x1, x2}, pro, e, w);
    if (e[0] < e[1]) hi = x2;
    else lo = x1;
  }
  return 0.5 * (lo + hi);
}

/** Launch radius on the x axis that separates tangential rays falling in from escaping: the circular photon orbit. */
double photon_orbit_traced(Gpu& gpu, const std::vector<double>& params, double lo, double hi, bool prograde) {
  const rm::BatchOptions o = rk45(params, 1e-12, 100);
  const Vec3 dir = {0, prograde ? -1.0 : 1.0, 0};  // dir -y at +x follows light moving +y
  for (int it = 0; it < 60 && hi - lo > 1e-14; it++) {
    const double mid = 0.5 * (lo + hi);
    if (gpu.coordinate_rays(o, {Vec3{mid, 0, 0}}, {dir})[0].fate == rm::FATE_CAPTURED) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

/** Shadow edge angle seen by a static camera at distance R (bisection on ray fate). */
double shadow_angle_traced(Gpu& gpu, const std::vector<double>& params, double R) {
  double p8[rm::MAX_PARAMS] = {};
  std::copy(params.begin(), params.end(), p8);
  const rm::CameraFrame cam = gpu.camera(p8, R, 0, 0);
  const rm::BatchOptions o = rk45(params, 1e-12, std::max(2 * R, 100.0));
  double lo = 0, hi = PI / 2;
  for (int it = 0; it < 60 && hi - lo > 1e-14; it++) {
    const double mid = 0.5 * (lo + hi);
    const int fate = gpu.camera_rays(o, cam, {Vec3{std::sin(mid), 0, std::cos(mid)}})[0].fate;
    if (fate == rm::FATE_CAPTURED) lo = mid;
    else if (fate == rm::FATE_ESCAPED) hi = mid;
    else throw std::runtime_error("shadow bisection: unfinished ray");
  }
  return 0.5 * (lo + hi);
}

CheckResult check_reissner_nordstrom(Gpu& gpu) {
  gpu.use("reissner-nordstrom");
  const std::vector<double> charges = {0, 0.3, 0.6, 0.8, 0.95};
  const std::vector<double> distances = {10, 26};
  double worst_photon = 0, worst_isco = 0, worst_omega = 0, worst_shadow = 0;
  std::string rows = "[";
  for (size_t k = 0; k < charges.size(); k++) {
    const double q = charges[k];
    const std::vector<double> params = {1, q};
    double p8[rm::MAX_PARAMS] = {1, q};
    const double r_plus = 1 + std::sqrt(1 - q * q);
    const double ph = photon_orbit_traced(gpu, params, r_plus * 1.02, 5, true);
    const double ph_expect = an::rn_photon_orbit(q, 1);
    const double isco = isco_from_metric(gpu, p8, ph_expect * 1.05, 12, true);
    const double isco_expect = an::rn_isco(q, 1);
    std::vector<double> xs, e, w;
    for (double r = 4; r <= 20; r += 2) xs.push_back(r);
    circular_orbits(gpu, p8, xs, true, e, w);
    for (size_t i = 0; i < xs.size(); i++) {
      const double expect = std::sqrt(xs[i] - q * q) / (xs[i] * xs[i]);  // sqrt(M r - Q^2) / r^2, M = 1
      worst_omega = std::max(worst_omega, std::fabs(w[i] - expect) / expect);
    }
    std::vector<double> shadow, shadow_expect;
    for (double R : distances) {
      shadow.push_back(shadow_angle_traced(gpu, params, R));
      shadow_expect.push_back(an::rn_shadow_angle(R, q, 1));
      worst_shadow = std::max(worst_shadow, std::fabs(shadow.back() - shadow_expect.back()));
    }
    worst_photon = std::max(worst_photon, std::fabs(ph - ph_expect));
    worst_isco = std::max(worst_isco, std::fabs(isco - isco_expect));
    rows += std::string(k ? ", " : "") + "{\"q\": " + num(q) + ", \"photon_orbit\": {\"traced\": " + num(ph) +
            ", \"analytic\": " + num(ph_expect) + "}, \"isco\": {\"from_metric\": " + num(isco) + ", \"cubic_root\": " +
            num(isco_expect) + "}, \"shadow_camera_r_over_M\": " + arr(distances) + ", \"shadow_traced_rad\": " + arr(shadow) +
            ", \"shadow_predicted_rad\": " + arr(shadow_expect) + "}";
    std::printf("    RN q = %.2f: photon %.12f (analytic %.12f), ISCO %.9f (cubic %.9f), shadow at 26 M %.12f (predicted %.12f)\n", q,
                ph, ph_expect, isco, isco_expect, shadow.back(), shadow_expect.back());
  }
  CheckResult c;
  c.id = "reissner-nordstrom";
  c.title = "Reissner–Nordström: photon orbit, ISCO and shadow";
  c.description =
      "Charged black hole, Q = q M with q = 0, 0.3, 0.6, 0.8, 0.95. Photon orbit: bisection on the radius of "
      "tangential rays (falling in vs escaping) against r = (3M + sqrt(9M^2 - 8Q^2)) / 2. ISCO: minimum of the "
      "circular-orbit energy from the metric's derivatives on the GPU, against the root of rho^3 - 6 rho^2 + 9 q^2 rho - "
      "4 q^4 = 0 found numerically (not the metric file's closed form). Omega: against sqrt(M r - Q^2) / r^2, the "
      "disk model's formula. Shadow: static cameras at 10 M and 26 M, against sin(alpha) = b_c sqrt(f(r)) / r with "
      "f = 1 - 2M/r + Q^2/r^2 and b_c = r_ph / sqrt(f(r_ph)).";
  c.metrics.push_back(at_most("max |traced - analytic| photon orbit radius", worst_photon, 1e-8, "M"));
  c.metrics.push_back(at_most("max |metric - cubic root| ISCO radius", worst_isco, 1e-6, "M",
                              "golden-section search on E(r); limited by the flatness of E at its minimum"));
  c.metrics.push_back(at_most("max relative |Omega - sqrt(M r - Q^2)/r^2|, r = 4..20 M", worst_omega, 1e-12, ""));
  c.metrics.push_back(at_most("max |traced - predicted| shadow angle", worst_shadow, 1e-9, "rad"));
  c.data = "{\"rows\": " + rows + "]}";
  return c;
}

CheckResult check_orbits(Gpu& gpu) {
  CheckResult c;
  c.id = "orbits";
  c.title = "Circular photon orbits and the ISCO";
  c.description =
      "Photon orbits: rays launched tangentially in the equatorial plane; bisection on the launch radius between "
      "falling in and escaping gives the circular photon orbit, compared with r = 2M (1 + cos(2/3 acos(-+a))). "
      "ISCO: from g and its derivatives evaluated on the GPU, circular geodesics have angular velocity Omega solving "
      "d_r g_tt + 2 Omega d_r g_tphi + Omega^2 d_r g_phiphi = 0; the ISCO is the minimum of their energy, compared with "
      "Bardeen, Press & Teukolsky (1972). Omega is also compared with the Boyer-Lindquist formula "
      "sqrt(M) / (r^1.5 + a sqrt(M)) that the disk model uses. Radii are Boyer-Lindquist (r^2 = x^2 - a^2 in the plane).";
  double worst_photon = 0, worst_isco = 0, worst_omega = 0;
  std::string rows = "[";
  const std::vector<double> spins = {0, 0.3, 0.6, 0.9, 0.99};
  int row_count = 0;
  for (const std::string id : {std::string("schwarzschild"), std::string("kerr")}) {
    gpu.use(id);
    for (double a : (id == "kerr" ? spins : std::vector<double>{0})) {
      const std::vector<double> params = id == "kerr" ? std::vector<double>{1, a} : std::vector<double>{1};
      double p8[rm::MAX_PARAMS] = {};
      std::copy(params.begin(), params.end(), p8);
      const double r_plus = 1 + std::sqrt(1 - a * a);
      auto x_of_r = [&](double r) { return std::sqrt(r * r + a * a); };
      auto r_of_x = [&](double x) { return std::sqrt(x * x - a * a); };

      // Photon orbits by tracing. dir -y at +x follows light moving +y (prograde).
      double photon[2];
      for (int pro = 0; pro < 2; pro++) {
        const rm::BatchOptions o = rk45(params, 1e-12, 100);
        double lo = x_of_r(r_plus * 1.02), hi = x_of_r(5);
        const Vec3 dir = {0, pro ? -1.0 : 1.0, 0};
        for (int it = 0; it < 60 && hi - lo > 1e-14; it++) {
          const double mid = 0.5 * (lo + hi);
          const int fate = gpu.coordinate_rays(o, {Vec3{mid, 0, 0}}, {dir})[0].fate;
          if (fate == rm::FATE_CAPTURED) lo = mid;
          else hi = mid;
        }
        photon[pro] = r_of_x(0.5 * (lo + hi));
      }
      const double ph_pro = an::kerr_photon_orbit_prograde(a, 1), ph_retro = an::kerr_photon_orbit_retrograde(a, 1);
      worst_photon = std::max({worst_photon, std::fabs(photon[1] - ph_pro), std::fabs(photon[0] - ph_retro)});

      // Circular timelike orbits from the metric.
      auto circular = [&](const std::vector<double>& xs, bool pro, std::vector<double>& energy, std::vector<double>& omega) {
        circular_orbits(gpu, p8, xs, pro, energy, omega);
      };
      double isco[2];
      for (int pro = 0; pro < 2; pro++) {
        // Golden-section search for the minimum of E(x).
        const double phr = pro ? ph_pro : ph_retro;
        double lo = x_of_r(phr * 1.05), hi = x_of_r(12);
        const double gr = (std::sqrt(5.0) - 1) / 2;
        std::vector<double> e, w;
        for (int it = 0; it < 120 && hi - lo > 1e-13; it++) {
          const double x1 = hi - gr * (hi - lo), x2 = lo + gr * (hi - lo);
          circular({x1, x2}, pro, e, w);
          if (e[0] < e[1]) hi = x2;
          else lo = x1;
        }
        isco[pro] = r_of_x(0.5 * (lo + hi));
      }
      const double isco_pro = an::kerr_isco(a, 1, true), isco_retro = an::kerr_isco(a, 1, false);
      worst_isco = std::max({worst_isco, std::fabs(isco[1] - isco_pro), std::fabs(isco[0] - isco_retro)});

      // Prograde Omega against the Boyer-Lindquist formula on 4 M .. 20 M.
      std::vector<double> xs, e, w;
      for (double r = 4; r <= 20; r += 2) xs.push_back(x_of_r(r));
      circular(xs, true, e, w);
      for (size_t i = 0; i < xs.size(); i++) {
        const double r = r_of_x(xs[i]);
        const double expect = 1 / (std::pow(r, 1.5) + a);
        worst_omega = std::max(worst_omega, std::fabs(w[i] - expect) / expect);
      }

      rows += std::string(row_count++ ? ", " : "") + "{\"metric\": " + str(id) + ", \"a\": " + num(a) +
              ", \"photon_prograde\": {\"traced\": " + num(photon[1]) + ", \"analytic\": " + num(ph_pro) + "}" +
              ", \"photon_retrograde\": {\"traced\": " + num(photon[0]) + ", \"analytic\": " + num(ph_retro) + "}" +
              ", \"isco_prograde\": {\"from_metric\": " + num(isco[1]) + ", \"analytic\": " + num(isco_pro) + "}" +
              ", \"isco_retrograde\": {\"from_metric\": " + num(isco[0]) + ", \"analytic\": " + num(isco_retro) + "}}";
      std::printf("    %-13s a = %.2f: photon %.10f / %.10f (analytic %.10f / %.10f), ISCO %.8f / %.8f (analytic %.8f / %.8f)\n",
                  id.c_str(), a, photon[1], photon[0], ph_pro, ph_retro, isco[1], isco[0], isco_pro, isco_retro);
    }
  }
  c.metrics.push_back(at_most("max |traced - analytic| circular photon orbit radius", worst_photon, 1e-8, "M"));
  c.metrics.push_back(at_most("max |metric - analytic| ISCO radius", worst_isco, 1e-6, "M",
                              "golden-section search on E(r); limited by the flatness of E at its minimum"));
  c.metrics.push_back(at_most("max relative |Omega - sqrt(M)/(r^1.5 + a sqrt(M))|, r = 4..20 M", worst_omega, 1e-12, ""));
  c.data = "{\"rows\": " + rows + "]}";
  return c;
}

/** Full-frame constraint drift for one scene with RK4 and RK45 (fp64 frame kernels). */
CheckResult check_constraint_drift(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog) {
  const CatalogEntry* kerr = nullptr;
  for (const CatalogEntry& e : catalog)
    if (e.id == "kerr") kerr = &e;
  // Same view as scenes/kerr-a095-i45-nodisk.json.
  const int w = 960, h = 540;
  const double params[rm::MAX_PARAMS] = {1, 0.95};
  const size_t n = size_t(w) * h;
  float *d_hdr = nullptr, *d_drift = nullptr;
  unsigned* d_steps = nullptr;
  unsigned char* d_fate = nullptr;
  V_CHECK(cudaMalloc(&d_hdr, n * 16));
  V_CHECK(cudaMalloc(&d_drift, n * 4));
  V_CHECK(cudaMalloc(&d_steps, n * 4));
  V_CHECK(cudaMalloc(&d_fate, n));
  struct Run {
    std::string name;
    std::vector<double> histogram;  // counts per decade of max |H| / p_t^2
    double median, p99, max, mean_steps, ms, captured;
  };
  std::vector<Run> runs;
  const int lo_decade = -18, hi_decade = 0;
  for (int rk : {0, 1}) {
    ModuleOptions options;
    options.rk45 = rk == 1;
    if (!tracer.select(*kerr, Precision::Double, options)) throw std::runtime_error(tracer.error());
    rm::FrameUniforms u{};
    u.cam = tracer.camera(params, 26, 0, PI / 4);
    std::copy(params, params + rm::MAX_PARAMS, u.params);
    u.fov_scale = std::tan(45 * PI / 360) / std::min(1.0, double(w) / h);
    u.step_fraction = 0.03;
    u.escape_radius = 60 * u.cam.length_scale;
    u.exposure = 0.55;
    u.disk_temp = 4500;
    u.width = w;
    u.height = h;
    u.max_steps = rk ? 200000 : 300;
    u.flags = rm::FLAG_STARS;
    u.rtol = 1e-10;
    cudaEvent_t a, b;
    V_CHECK(cudaEventCreate(&a));
    V_CHECK(cudaEventCreate(&b));
    V_CHECK(cudaEventRecord(a));
    tracer.trace(u, d_hdr, d_steps, d_fate, d_drift);
    V_CHECK(cudaEventRecord(b));
    V_CHECK(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    std::vector<float> drift(n);
    std::vector<unsigned> steps(n);
    std::vector<unsigned char> fate(n);
    V_CHECK(cudaMemcpy(drift.data(), d_drift, n * 4, cudaMemcpyDeviceToHost));
    V_CHECK(cudaMemcpy(steps.data(), d_steps, n * 4, cudaMemcpyDeviceToHost));
    V_CHECK(cudaMemcpy(fate.data(), d_fate, n, cudaMemcpyDeviceToHost));
    Run r;
    r.name = rk ? "RK45 rtol 1e-10" : "RK4 step fraction 0.03, max 300 steps (interactive settings)";
    r.histogram.assign(hi_decade - lo_decade + 1, 0);
    std::vector<double> v;
    double step_sum = 0;
    size_t captured = 0;
    for (size_t i = 0; i < n; i++) {
      step_sum += steps[i];
      if (fate[i] == rm::FATE_CAPTURED) {
        captured++;
        continue;
      }
      const double d = drift[i];
      v.push_back(d);
      const int dec = d > 0 ? std::clamp(int(std::floor(std::log10(d))), lo_decade, hi_decade) : lo_decade;
      r.histogram[dec - lo_decade] += 1;
    }
    std::sort(v.begin(), v.end());
    r.median = v[v.size() / 2];
    r.p99 = v[size_t(0.99 * (v.size() - 1))];
    r.max = v.back();
    r.mean_steps = step_sum / n;
    r.ms = ms;
    r.captured = double(captured) / n;
    runs.push_back(r);
    std::printf("    drift %-60s median %.2e, p99 %.2e, max %.2e, %.1f steps/ray, %.0f ms\n", r.name.c_str(), r.median, r.p99,
                r.max, r.mean_steps, ms);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }
  cudaFree(d_hdr);
  cudaFree(d_drift);
  cudaFree(d_steps);
  cudaFree(d_fate);

  CheckResult c;
  c.id = "constraint-drift";
  c.title = "Null-constraint drift over a full frame";
  c.description =
      "Kerr a = 0.95, camera at 26 M and 45 degrees inclination (scenes/kerr-a095-i45-nodisk.json), 960x540, fp64. For every "
      "ray that is not captured, the largest |H| / p_t^2 along it (H = 1/2 g^{mu nu} p_mu p_nu is 0 for light). "
      "Histogram by decade from 1e-18 (and below) to 1e0.";
  c.metrics.push_back(at_most("p99 drift, RK45 rtol 1e-10", runs[1].p99, 1e-8, ""));
  c.metrics.push_back({"p99 drift, interactive RK4", "", runs[0].p99, NAN, true, "informational"});
  std::string data = "{\"decades\": [";
  for (int d = lo_decade; d <= hi_decade; d++) data += (d > lo_decade ? ", " : "") + std::to_string(d);
  data += "], \"runs\": [";
  for (size_t i = 0; i < runs.size(); i++) {
    const Run& r = runs[i];
    data += std::string(i ? ", " : "") + "{\"integrator\": " + str(r.name) + ", \"histogram\": " + arr(r.histogram) +
            ", \"median\": " + num(r.median) + ", \"p99\": " + num(r.p99) + ", \"max\": " + num(r.max) +
            ", \"mean_steps\": " + num(r.mean_steps) + ", \"frame_ms\": " + num(r.ms) + ", \"captured_fraction\": " + num(r.captured) + "}";
  }
  c.data = data + "]}";
  return c;
}

/** Least-squares slope of log(err) against log(h). */
double loglog_slope(const std::vector<double>& h, const std::vector<double>& e) {
  double sx = 0, sy = 0, sxx = 0, sxy = 0;
  const double n = double(h.size());
  for (size_t i = 0; i < h.size(); i++) {
    const double x = std::log(h[i]), y = std::log(e[i]);
    sx += x;
    sy += y;
    sxx += x * x;
    sxy += x * y;
  }
  return (n * sxy - sx * sy) / (n * sxx - sx * sx);
}

CheckResult check_convergence(Gpu& gpu) {
  gpu.use("schwarzschild");
  const std::vector<double> params = {1};
  const std::vector<double> b0 = {6, 10, 30};
  const double start = 1000;
  const std::vector<double> fractions = {0.16, 0.08, 0.04, 0.02, 0.01, 0.005, 0.0025};
  std::vector<std::vector<double>> rk4_err(b0.size());
  for (double f : fractions) {
    const auto rays = schwarzschild_sweeps(gpu, rk4(params, f, 2 * start), b0, start);
    for (size_t i = 0; i < rays.size(); i++) rk4_err[i].push_back(std::fabs(rays[i].traced - rays[i].exact) / rays[i].exact);
  }
  const std::vector<double> rtols = {1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13};
  std::vector<std::vector<double>> rk45_err(b0.size()), rk45_steps(b0.size());
  double worst_ratio = 0;
  for (double t : rtols) {
    const auto rays = schwarzschild_sweeps(gpu, rk45(params, t, 2 * start), b0, start);
    for (size_t i = 0; i < rays.size(); i++) {
      const double e = std::fabs(rays[i].traced - rays[i].exact) / rays[i].exact;
      rk45_err[i].push_back(e);
      rk45_steps[i].push_back(rays[i].steps);
      if (t >= 1e-12) worst_ratio = std::max(worst_ratio, e / t);
    }
  }
  // Fit the order where RK4 is in its asymptotic range and above roundoff: the four finest steps.
  double min_order = 1e9, max_order = -1e9;
  std::string rk4_json = "[";
  for (size_t i = 0; i < b0.size(); i++) {
    const std::vector<double> h(fractions.end() - 4, fractions.end()), e(rk4_err[i].end() - 4, rk4_err[i].end());
    const double order = loglog_slope(h, e);
    min_order = std::min(min_order, order);
    max_order = std::max(max_order, order);
    rk4_json += std::string(i ? ", " : "") + "{\"b0_over_M\": " + num(b0[i]) + ", \"relative_error\": " + arr(rk4_err[i]) +
                ", \"fitted_order_finest_4\": " + num(order) + "}";
    std::printf("    RK4 b0 = %4.1f M: fitted order %.3f; relative errors %s\n", b0[i], order, arr(rk4_err[i]).c_str());
  }
  std::string rk45_json = "[";
  for (size_t i = 0; i < b0.size(); i++) {
    rk45_json += std::string(i ? ", " : "") + "{\"b0_over_M\": " + num(b0[i]) + ", \"relative_error\": " + arr(rk45_err[i]) +
                 ", \"accepted_steps\": " + arr(rk45_steps[i]) + "}";
  }
  CheckResult c;
  c.id = "convergence";
  c.title = "Convergence: RK4 order and RK45 tolerance";
  c.description =
      "Schwarzschild rays entering at x = 1000 M with offsets b0 = 6, 10, 30 M. Error = relative error of the swept "
      "angle against the exact orbit integral. RK4: fixed step = fraction * r; the order is the least-squares slope "
      "of log(error) against log(step fraction) over the four finest steps. RK45: error against requested rtol.";
  c.metrics.push_back({"RK4 fitted order (min over b0)", "", min_order, 3.8, min_order >= 3.8 && max_order <= 4.2,
                       "pass if every fitted order is within [3.8, 4.2]; max " + num(max_order)});
  c.metrics.push_back(at_most("max (RK45 relative error / rtol), rtol 1e-4 .. 1e-12", worst_ratio, 10, "",
                              "global error is not strictly bounded by the local tolerance; 10x allowed"));
  c.data = "{\"rk4_step_fractions\": " + arr(fractions) + ", \"rk4\": " + rk4_json + "], \"rk45_rtol\": " + arr(rtols) +
           ", \"rk45\": " + rk45_json + "]}";
  return c;
}

// --- Phase 4: ray sensitivities ------------------------------------------------------------

/** E = -p_t, L = x p_y - y p_x and b = L / E with its tangent along direction d. */
void impact_parameter(const double* y, const double* S, int d, double& b, double& db) {
  const double E = -y[4], L = y[1] * y[6] - y[2] * y[5];
  const double dE = -S[8 * d + 4];
  const double dL = S[8 * d + 1] * y[6] + y[1] * S[8 * d + 6] - S[8 * d + 2] * y[5] - y[2] * S[8 * d + 5];
  b = L / E;
  db = (dL * E - L * dE) / (E * E);
}

/** max over directions of |a - b| / max |b| (per direction). */
double tangent_rel(const double* a, const double* b, int P) {
  double worst = 0;
  for (int d = 0; d < P; d++) {
    double num = 0, den = 1e-300;
    for (int i = 0; i < 8; i++) {
      num = std::max(num, std::fabs(a[8 * d + i] - b[8 * d + i]));
      den = std::max(den, std::fabs(b[8 * d + i]));
    }
    worst = std::max(worst, num / den);
  }
  return worst;
}

CheckResult check_sensitivities(Gpu& gpu, const std::string& generated_dir) {
  CheckResult c;
  c.id = "sensitivities";
  c.title = "Ray sensitivities (forward-mode tangents)";
  c.description =
      "Phase 4 step 3: dy/dtheta of traced rays on the GPU in fp64, from the compiler's symbolic JVP (rm/tangent.h) and from "
      "Dual numbers through the ordinary integrator (rm/dual.h), against the JS reference tracer and against analytic "
      "sensitivities: the Schwarzschild shadow angle against camera radius, the Kerr critical impact parameter against spin, and "
      "the Schwarzschild sweep angle against impact parameter.";
  using Theta = Gpu::Theta;
  auto unit = [](int k) {
    Theta t{};
    t[k] = 1;
    return t;
  };
  std::string data = "{";

  // 1. GPU symbolic and dual tangents against the JS fixture (compiler/src/tangent-geodesic.ts).
  {
    const rm::json::Value fixture = rm::json::parse(read_file_text(generated_dir + "/fixtures/tangent-rays.json"));
    double js = 0, dual = 0;
    int rays = 0, mismatched = 0;
    for (const rm::json::Value& m : fixture["metrics"].a) {
      const int P = int(m["P"].num());
      const rm::json::Value& o = m["options"];
      rm::BatchOptions opt = rk4({}, o["stepFraction"].num(), o["escapeRadius"].num());
      opt.min_step = o["minStep"].num();
      opt.max_steps = int(o["maxSteps"].num());
      opt.disk = o["disk"].b ? 1 : 0;
      std::vector<Theta> thetas, dirs;
      for (int d = 0; d < P; d++) dirs.push_back(unit(d));
      for (const rm::json::Value& r : m["rays"].a) {
        Theta t{};
        const std::vector<double> v = r["theta"].numbers();
        std::copy(v.begin(), v.end(), t.begin());
        thetas.push_back(t);
      }
      const Gpu::Tangents sym = gpu.tangent_rays(m["id"].str(), opt, thetas, dirs, 0);
      const Gpu::Tangents dl = gpu.tangent_rays(m["id"].str(), opt, thetas, dirs, 1);
      for (size_t i = 0; i < thetas.size(); i++) {
        const rm::json::Value& r = m["rays"].a[i];
        const bool same = r["fate"].str() == fate_name(sym.fate(int(i))) && int(r["steps"].num()) == sym.steps(int(i)) &&
                          dl.fate(int(i)) == sym.fate(int(i)) && dl.steps(int(i)) == sym.steps(int(i));
        if (!same) mismatched++;
        if (!same || r["fate"].str() == "captured") continue;
        const std::vector<double> jS = r["S"].numbers();
        js = std::max(js, tangent_rel(sym.S(int(i)), jS.data(), P));
        dual = std::max(dual, tangent_rel(dl.S(int(i)), sym.S(int(i)), P));
        rays++;
      }
    }
    c.metrics.push_back(at_most("GPU symbolic tangents vs JS reference, all inputs, " + std::to_string(rays) + " rays (max relative)", js,
                                1e-9, ""));
    c.metrics.push_back(at_most("GPU Dual tangents vs GPU symbolic tangents (max relative)", dual, 1e-10, ""));
    c.metrics.push_back(at_most("rays whose fate or step count differs between JS, symbolic and dual", mismatched, 0, "rays"));
    data += "\"js_fixture\": {\"rays\": " + std::to_string(rays) + ", \"symbolic_vs_js\": " + num(js) + ", \"dual_vs_symbolic\": " +
            num(dual) + "}";
  }

  // 2. Schwarzschild shadow edge: d alpha / dR against sin(alpha) = sqrt(27) M sqrt(1 - 2M/R) / R.
  {
    const double bc = std::sqrt(27.0);
    std::vector<double> Rs = {4, 10, 50, 1000}, measured, analytic;
    double worst = 0;
    const std::vector<Theta> dirs = {unit(1 + rm::THETA_RADIUS), unit(1 + rm::THETA_U)};
    rm::BatchOptions opt = rk4({1}, 0.01, 1e9);
    opt.max_steps = 1;  // only the initial state and its tangent are needed
    for (double R : Rs) {
      Theta t{};
      t[0] = 1;
      t[1 + rm::THETA_RADIUS] = R;
      t[1 + rm::THETA_INCLINATION] = PI / 2;
      double u = 0.5 * bc / R;
      for (int it = 0; it < 30; it++) {
        t[1 + rm::THETA_U] = u;
        const Gpu::Tangents r = gpu.tangent_rays("schwarzschild", opt, {t}, dirs, 0);
        double b, db;
        impact_parameter(r.y0(0), r.S0(0), 1, b, db);
        const double f = std::fabs(b) - bc;
        u -= f / ((b < 0 ? -1 : 1) * db);
        if (std::fabs(f) < 1e-15) break;
      }
      t[1 + rm::THETA_U] = u;
      const Gpu::Tangents r = gpu.tangent_rays("schwarzschild", opt, {t}, dirs, 0);
      double b, bR, bu;
      impact_parameter(r.y0(0), r.S0(0), 0, b, bR);
      impact_parameter(r.y0(0), r.S0(0), 1, b, bu);
      const double m = -bR / bu / (1 + u * u);
      const double s = std::sqrt(1 - 2 / R), sinA = bc * s / R;
      const double dSin = bc * (-s / (R * R) + 1 / (R * R * R * s));
      const double want = (R >= 3 ? 1 : -1) * dSin / std::sqrt(1 - sinA * sinA);
      measured.push_back(m);
      analytic.push_back(want);
      worst = std::max(worst, std::fabs(m - want) / std::fabs(want));
    }
    c.metrics.push_back(at_most("Schwarzschild d(shadow angle)/dR, R = 4, 10, 50, 1000 M (max relative)", worst, 1e-9, ""));
    data += ", \"shadow_angle_vs_radius\": {\"R\": " + arr(Rs) + ", \"measured\": " + arr(measured) + ", \"analytic\": " +
            arr(analytic) + "}";
  }

  // 3. Kerr critical impact parameter: -(dphi/da|_b) / (dphi/db) from escaping equatorial rays at b = b_crit + delta.
  {
    const double R = 100;
    const std::vector<Theta> dirs = {unit(2 + rm::THETA_U), unit(1)};
    rm::BatchOptions init = rk4({1, 0}, 0.002, 1.01 * R);
    init.max_steps = 1;
    double worst = 0, worst_ratio = 1e300;
    std::string rows = "[";
    for (double a : {0.5, 0.9}) {
      for (bool prograde : {true, false}) {
        const double t = prograde ? std::acos(-a) : std::acos(a);
        const double bc = prograde ? -a + 6 * std::cos(t / 3) : -(a + 6 * std::cos(t / 3));
        const double want = prograde ? -1 - 2 * std::sin(t / 3) / std::sqrt(1 - a * a) : -(1 + 2 * std::sin(t / 3) / std::sqrt(1 - a * a));
        std::vector<double> errs;
        for (double delta : {1e-4, 1e-5}) {
          Theta th{};
          th[0] = 1;
          th[1] = a;
          th[2 + rm::THETA_RADIUS] = R;
          th[2 + rm::THETA_INCLINATION] = PI / 2;
          const double target = bc + (bc > 0 ? delta : -delta);
          double u = target / R;
          init.params[0] = 1;
          init.params[1] = a;
          for (int it = 0; it < 40; it++) {
            th[2 + rm::THETA_U] = u;
            const Gpu::Tangents r = gpu.tangent_rays("kerr", init, {th}, dirs, 0);
            double b, db;
            impact_parameter(r.y0(0), r.S0(0), 0, b, db);
            u -= (b - target) / db;
            if (std::fabs(b - target) < 1e-14 * std::fabs(target)) break;
          }
          th[2 + rm::THETA_U] = u;
          rm::BatchOptions opt = rk4({1, a}, 0.002, 1.01 * R);
          const Gpu::Tangents r = gpu.tangent_rays("kerr", opt, {th}, dirs, 0);
          double b, bu, ba;
          impact_parameter(r.y0(0), r.S0(0), 0, b, bu);
          impact_parameter(r.y0(0), r.S0(0), 1, b, ba);
          const double x = r.y(0)[1], y = r.y(0)[2];
          auto dphi = [&](int d) { return (x * r.S(0)[8 * d + 2] - y * r.S(0)[8 * d + 1]) / (x * x + y * y); };
          const double phiB = dphi(0) / bu, phiA = dphi(1) - phiB * ba;
          errs.push_back(r.fate(0) == rm::FATE_ESCAPED ? std::fabs(-phiA / phiB - want) / std::fabs(want) : 1e300);
        }
        worst = std::max(worst, errs[1]);
        worst_ratio = std::min(worst_ratio, errs[0] / errs[1]);
        rows += std::string(rows.size() > 1 ? ", " : "") + "{\"a\": " + num(a) + ", \"prograde\": " + (prograde ? "true" : "false") +
                ", \"db_crit_da\": " + num(want) + ", \"relative_error_at_delta\": {\"1e-4\": " + num(errs[0]) + ", \"1e-5\": " +
                num(errs[1]) + "}}";
      }
    }
    c.metrics.push_back(at_most("Kerr d b_crit/da, a = 0.5 and 0.9, both sides, at b - b_crit = 1e-5 (max relative)", worst, 1e-3, ""));
    c.metrics.push_back({"Kerr d b_crit/da error ratio between b - b_crit = 1e-4 and 1e-5 (linear convergence gives ~10)", "",
                         worst_ratio, 5, worst_ratio >= 5, "minimum over the four cases; must be at least 5"});
    data += ", \"critical_impact_parameter_vs_spin\": " + rows + "]";
  }

  // 4. Schwarzschild d(sweep)/du against the exact orbit integral at the ray's own start and end radii.
  {
    const double R = 1000;
    const std::vector<Theta> dirs = {unit(1 + rm::THETA_U), unit(1 + rm::THETA_V)};
    rm::BatchOptions init = rk4({1}, 0.002, 1.01 * R);
    init.max_steps = 1;
    std::vector<double> bs = {6, 10, 30, 100}, rel;
    double worst = 0;
    for (double bt : bs) {
      Theta th{};
      th[0] = 1;
      th[1 + rm::THETA_RADIUS] = R;
      th[1 + rm::THETA_INCLINATION] = PI / 2;
      double u = bt / R;
      for (int it = 0; it < 30; it++) {
        th[1 + rm::THETA_U] = u;
        const Gpu::Tangents r = gpu.tangent_rays("schwarzschild", init, {th}, dirs, 0);
        double b, db;
        impact_parameter(r.y0(0), r.S0(0), 0, b, db);
        u -= (std::fabs(b) - bt) / ((b < 0 ? -1 : 1) * db);
      }
      th[1 + rm::THETA_U] = u;
      const Gpu::Tangents r = gpu.tangent_rays("schwarzschild", rk4({1}, 0.002, 1.01 * R), {th}, dirs, 0);
      double b, db;
      impact_parameter(r.y0(0), r.S0(0), 0, b, db);
      const double ab = std::fabs(b), dab = (b < 0 ? -1 : 1) * db;
      const double* y = r.y(0);
      const double* S = r.S(0);
      const double x = y[1], yy = y[2], rOut = radius(y), rIn = radius(r.y0(0));
      // Traced backwards, E = -p_t < 0: the curve turns with sign(L) = -sign(b).
      const double measured = -(b < 0 ? -1 : 1) * (x * S[2] - yy * S[1]) / (x * x + yy * yy);
      const double hb = 1e-6 * ab;
      const double dSdb = (an::schwarzschild_sweep(ab + hb, 1, rIn, rOut) - an::schwarzschild_sweep(ab - hb, 1, rIn, rOut)) / (2 * hb);
      const double uo = 1 / rOut;
      const double dSdr = uo * uo / std::sqrt(1 / (ab * ab) - uo * uo + 2 * uo * uo * uo);
      const double drOut = (x * S[1] + yy * S[2] + y[3] * S[3]) / rOut;
      const double want = dSdb * dab + dSdr * drOut;
      rel.push_back(std::fabs(measured - want) / std::fabs(want));
      worst = std::max(worst, rel.back());
    }
    c.metrics.push_back(at_most("Schwarzschild d(sweep)/du vs exact orbit integral, b = 6, 10, 30, 100 M (max relative)", worst, 1e-6, ""));
    data += ", \"sweep_vs_impact_parameter\": {\"b\": " + arr(bs) + ", \"relative_error\": " + arr(rel) + "}";
  }

  // 5. Disk intensity and d/d(a, i) at model-sky samples: GPU duals (render_samples_dual_kernel) vs the JS image model.
  {
    const rm::json::Value fx = rm::json::parse(read_file_text(generated_dir + "/fixtures/image-samples.json"));
    const rm::json::Value& o = fx["options"];
    double worst_I = 0, worst_dI = 0;
    int disk = 0, mismatched = 0;
    for (const rm::json::Value& cs : fx["cases"].a) {
      const std::vector<double> theta = cs["theta"].numbers(), xi = cs["xi"].numbers(), I = cs["I"].numbers(), dI = cs["dI"].numbers();
      Theta base{};
      std::copy(theta.begin(), theta.end(), base.begin());
      std::vector<Theta> dirs;
      for (const rm::json::Value& row : cs["dirs"].a) {
        Theta t{};
        const std::vector<double> v = row.numbers();
        std::copy(v.begin(), v.end(), t.begin());
        dirs.push_back(t);
      }
      rm::BatchOptions opt = rk4({}, o["stepFraction"].num(), o["escapeRadius"].num());
      opt.min_step = o["minStep"].num();
      opt.max_steps = int(o["maxSteps"].num());
      opt.disk = 1;
      opt.crossing = cs["crossing"].str() == "hermite" ? rm::CROSSING_HERMITE : rm::CROSSING_LINEAR;
      const Gpu::SampleImage g = gpu.render_samples("kerr", opt, base, dirs, xi, fx["taperStart"].num(), true, Precision::Double);
      const int P = int(dirs.size());
      double sI = 0, sdI[8] = {};
      for (size_t s = 0; s < I.size(); s++) {
        sI = std::max(sI, std::fabs(I[s]));
        for (int d = 0; d < P; d++) sdI[d] = std::max(sdI[d], std::fabs(dI[P * s + d]));
      }
      for (size_t s = 0; s < I.size(); s++) {
        if (cs["fate"][s].str() != fate_name(g.meta[3 * s]) || int(cs["steps"][s].num()) != g.meta[3 * s + 1] ||
            int(cs["crossings"][s].num()) != g.meta[3 * s + 2])
          mismatched++;
        if (g.meta[3 * s] != rm::FATE_DISK) continue;
        disk++;
        worst_I = std::max(worst_I, std::fabs(g.I[s] - I[s]) / sI);
        for (int d = 0; d < P; d++) worst_dI = std::max(worst_dI, std::fabs(g.dI[P * s + d] - dI[P * s + d]) / sdI[d]);
      }
    }
    c.metrics.push_back(at_most("GPU disk intensity vs JS image model, " + std::to_string(disk) + " Kerr disk samples (relative to the largest)",
                                worst_I, 1e-10, ""));
    c.metrics.push_back(at_most("GPU dual d(intensity)/d(a, i) vs JS image model (relative to the largest per input)", worst_dI, 1e-10, ""));
    c.metrics.push_back(at_most("image samples whose fate or step count differs from JS", mismatched, 0, "samples"));
    data += ", \"image_samples\": {\"disk_samples\": " + std::to_string(disk) + ", \"intensity\": " + num(worst_I) +
            ", \"intensity_derivative\": " + num(worst_dI) + "}";
  }
  c.data = data + "}";
  return c;
}


}  // namespace rm_val
