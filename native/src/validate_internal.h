// Internal declarations shared across the split validation translation units.
#pragma once

#include "validate.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <stdexcept>

#include "rm/analytic.h"
#include "rm/frame.h"
#include "rm/json.h"
#include "rm/tangent.h"
#include "obs.h"


namespace rm_val {

namespace an = rm::analytic;
using Vec3 = std::array<double, 3>;
constexpr double PI = an::PI;
constexpr double DEG = PI / 180;

#define V_CHECK(call)                                                                                      \
  do {                                                                                                     \
    cudaError_t e_ = (call);                                                                               \
    if (e_ != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e_));      \
  } while (0)


inline std::string read_file_text(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// --- Small JSON writer -------------------------------------------------------------------

inline std::string num(double v) {
  if (!std::isfinite(v)) return "null";
  char buf[40];
  std::snprintf(buf, sizeof buf, "%.17g", v);
  return buf;
}

inline std::string str(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    if (c == '\n') {
      out += "\\n";
      continue;
    }
    out += c;
  }
  return out + "\"";
}

inline std::string arr(const std::vector<double>& v) {
  std::string out = "[";
  for (size_t i = 0; i < v.size(); i++) out += (i ? ", " : "") + num(v[i]);
  return out + "]";
}

struct Metric {
  std::string name, unit;
  double value, tolerance;
  bool pass;
  std::string note;
  bool gating = true;  // false: reported with its tolerance and pass/fail, but not part of the check's verdict
};

inline std::string metric_json(const Metric& m) {
  return "{\"name\": " + str(m.name) + ", \"value\": " + num(m.value) + ", \"tolerance\": " + num(m.tolerance) +
         ", \"unit\": " + str(m.unit) + ", \"pass\": " + (m.pass ? "true" : "false") +
         (m.note.empty() ? "" : ", \"note\": " + str(m.note)) + (m.gating ? "" : ", \"gating\": false") + "}";
}

/** "value <= tolerance" metric. */
inline Metric at_most(const std::string& name, double value, double tolerance, const std::string& unit, const std::string& note = "") {
  return {name, unit, value, tolerance, std::isfinite(value) && value <= tolerance, note};
}

struct CheckResult {
  std::string id, title, description;
  std::vector<Metric> metrics;
  std::string data;  // JSON object
  bool pass() const {
    return std::all_of(metrics.begin(), metrics.end(), [](const Metric& m) { return m.pass; });
  }
};

inline std::string shell(const char* cmd) {
#ifdef _WIN32
  FILE* p = _popen(cmd, "r");
#else
  FILE* p = popen(cmd, "r");
#endif
  if (!p) return "";
  std::string out;
  char buf[256];
  while (std::fgets(buf, sizeof buf, p)) out += buf;
#ifdef _WIN32
  _pclose(p);
#else
  pclose(p);
#endif
  while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
  return out;
}

// --- GPU batches -------------------------------------------------------------------------

class Gpu {
 public:
  Gpu(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog) : tracer_(tracer), catalog_(catalog) {}

  const CatalogEntry& use(const std::string& id) {
    for (const CatalogEntry& e : catalog_) {
      if (e.id != id) continue;
      ModuleOptions options;
      options.batch = true;
      if (!tracer_.select(e, Precision::Double, options)) throw std::runtime_error(tracer_.error());
      return e;
    }
    throw std::runtime_error("metric " + id + " is not in the catalog");
  }

  std::vector<rm::RayOut> coordinate_rays(const rm::BatchOptions& o, const std::vector<Vec3>& starts, const std::vector<Vec3>& dirs) {
    const int n = int(starts.size());
    double *d_s = upload(starts), *d_d = upload(dirs);
    rm::RayOut* d_out = nullptr;
    V_CHECK(cudaMalloc(&d_out, sizeof(rm::RayOut) * n));
    rm::BatchOptions copy = o;
    int count = n;
    void* args[] = {&copy, &d_s, &d_d, &count, &d_out};
    tracer_.launch("trace_coordinate_rays_kernel", unsigned((n + 63) / 64), 64, args);
    return download(d_out, n, {d_s, d_d});
  }

  std::vector<rm::RayOut> camera_rays(const rm::BatchOptions& o, const rm::CameraFrame& cam, const std::vector<Vec3>& dirs) {
    const int n = int(dirs.size());
    double* d_d = upload(dirs);
    rm::RayOut* d_out = nullptr;
    V_CHECK(cudaMalloc(&d_out, sizeof(rm::RayOut) * n));
    rm::BatchOptions copy = o;
    rm::CameraFrame c = cam;
    int count = n;
    void* args[] = {&copy, &c, &d_d, &count, &d_out};
    tracer_.launch("trace_camera_rays_kernel", unsigned((n + 63) / 64), 64, args);
    return download(d_out, n, {d_d});
  }

  /** g and dg at 4-points x (x.size() = 4 n). */
  void metric_eval(const double* params, const std::vector<double>& x, std::vector<double>& g, std::vector<double>& dg) {
    const int n = int(x.size() / 4);
    double *d_p = nullptr, *d_x = nullptr, *d_g = nullptr, *d_dg = nullptr;
    V_CHECK(cudaMalloc(&d_p, sizeof(double) * rm::MAX_PARAMS));
    V_CHECK(cudaMalloc(&d_x, sizeof(double) * x.size()));
    V_CHECK(cudaMalloc(&d_g, sizeof(double) * 16 * n));
    V_CHECK(cudaMalloc(&d_dg, sizeof(double) * 64 * n));
    V_CHECK(cudaMemcpy(d_p, params, sizeof(double) * rm::MAX_PARAMS, cudaMemcpyHostToDevice));
    V_CHECK(cudaMemcpy(d_x, x.data(), sizeof(double) * x.size(), cudaMemcpyHostToDevice));
    int count = n;
    void* args[] = {&d_p, &d_x, &count, &d_g, &d_dg};
    tracer_.launch("metric_eval_kernel", unsigned((n + 63) / 64), 64, args);
    g.resize(16 * n);
    dg.resize(64 * n);
    V_CHECK(cudaMemcpy(g.data(), d_g, sizeof(double) * g.size(), cudaMemcpyDeviceToHost));
    V_CHECK(cudaMemcpy(dg.data(), d_dg, sizeof(double) * dg.size(), cudaMemcpyDeviceToHost));
    for (double* p : {d_p, d_x, d_g, d_dg}) cudaFree(p);
  }

  rm::CameraFrame camera(const double* params, double radius, double yaw, double pitch) {
    return tracer_.camera(params, radius, yaw, pitch);
  }

  NvrtcTracer& tracer() { return tracer_; }

  /** Rays from theta vectors with tangents along dirs (P of them); mode 0 symbolic, 1 duals (trace_tangent_rays_kernel). */
  struct Tangents {
    int P = 0;
    std::vector<double> rec;
    std::vector<int> meta;
    const double* y0(int i) const { return rec.data() + size_t(16 + 16 * P) * i; }
    const double* S0(int i) const { return y0(i) + 8; }
    const double* y(int i) const { return y0(i) + 8 + 8 * P; }
    const double* S(int i) const { return y0(i) + 16 + 8 * P; }
    int fate(int i) const { return meta[2 * i]; }
    int steps(int i) const { return meta[2 * i + 1]; }
  };
  using Theta = std::array<double, rm::MAX_THETA>;
  /** kernel_ms, when given, receives the kernel time (synchronised wall clock around the launch). */
  Tangents tangent_rays(const std::string& id, const rm::BatchOptions& o, const std::vector<Theta>& thetas,
                        const std::vector<Theta>& dirs, int mode, Precision precision = Precision::Double,
                        double* kernel_ms = nullptr) {
    for (const CatalogEntry& e : catalog_) {
      if (e.id != id) continue;
      ModuleOptions options;
      options.batch = true;
      options.tangents = int(dirs.size());
      if (!tracer_.select(e, precision, options)) throw std::runtime_error(tracer_.error());
      Tangents t;
      t.P = int(dirs.size());
      const int n = int(thetas.size());
      double *d_theta = nullptr, *d_dirs = nullptr, *d_out = nullptr;
      int* d_meta = nullptr;
      V_CHECK(cudaMalloc(&d_theta, sizeof(Theta) * n));
      V_CHECK(cudaMalloc(&d_dirs, sizeof(Theta) * dirs.size()));
      V_CHECK(cudaMalloc(&d_out, sizeof(double) * (16 + 16 * t.P) * n));
      V_CHECK(cudaMalloc(&d_meta, sizeof(int) * 2 * n));
      V_CHECK(cudaMemcpy(d_theta, thetas.data(), sizeof(Theta) * n, cudaMemcpyHostToDevice));
      V_CHECK(cudaMemcpy(d_dirs, dirs.data(), sizeof(Theta) * dirs.size(), cudaMemcpyHostToDevice));
      rm::BatchOptions copy = o;
      int count = n;
      void* args[] = {&copy, &d_theta, &d_dirs, &count, &d_out, &d_meta};
      V_CHECK(cudaDeviceSynchronize());
      const auto t0 = std::chrono::steady_clock::now();
      tracer_.launch(mode == 0 ? "trace_tangent_rays_kernel" : "trace_dual_rays_kernel", unsigned((n + 63) / 64), 64, args);
      V_CHECK(cudaDeviceSynchronize());
      if (kernel_ms) *kernel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      t.rec.resize(size_t(16 + 16 * t.P) * n);
      t.meta.resize(2 * n);
      V_CHECK(cudaMemcpy(t.rec.data(), d_out, sizeof(double) * t.rec.size(), cudaMemcpyDeviceToHost));
      V_CHECK(cudaMemcpy(t.meta.data(), d_meta, sizeof(int) * t.meta.size(), cudaMemcpyDeviceToHost));
      for (void* p : {(void*)d_theta, (void*)d_dirs, (void*)d_out, (void*)d_meta}) cudaFree(p);
      return t;
    }
    throw std::runtime_error("metric " + id + " is not in the catalog");
  }

  /** Model-sky samples (render_samples_*_kernel): I, dI[P s + d] (dual only), meta[3 s ..] = (fate, steps, crossings). */
  struct SampleImage {
    int P = 0;
    std::vector<double> I, dI;
    std::vector<int> meta;
    double ms = 0;
  };
  SampleImage render_samples(const std::string& id, const rm::BatchOptions& o, const Theta& base, const std::vector<Theta>& dirs,
                             const std::vector<double>& xi, double taper, bool dual, Precision precision) {
    for (const CatalogEntry& e : catalog_) {
      if (e.id != id) continue;
      ModuleOptions options;
      options.batch = true;
      options.tangents = std::max(1, int(dirs.size()));
      if (!tracer_.select(e, precision, options)) throw std::runtime_error(tracer_.error());
      SampleImage out;
      out.P = dual ? int(dirs.size()) : 0;
      const int n = int(xi.size() / 2);
      double *d_base = nullptr, *d_dirs = nullptr, *d_xi = nullptr, *d_I = nullptr, *d_dI = nullptr;
      int* d_meta = nullptr;
      V_CHECK(cudaMalloc(&d_base, sizeof(Theta)));
      V_CHECK(cudaMalloc(&d_dirs, sizeof(Theta) * std::max<size_t>(1, dirs.size())));
      V_CHECK(cudaMalloc(&d_xi, sizeof(double) * xi.size()));
      V_CHECK(cudaMalloc(&d_I, sizeof(double) * n));
      V_CHECK(cudaMalloc(&d_dI, sizeof(double) * std::max(1, out.P) * n));
      V_CHECK(cudaMalloc(&d_meta, sizeof(int) * 3 * n));
      V_CHECK(cudaMemcpy(d_base, base.data(), sizeof(Theta), cudaMemcpyHostToDevice));
      if (!dirs.empty()) V_CHECK(cudaMemcpy(d_dirs, dirs.data(), sizeof(Theta) * dirs.size(), cudaMemcpyHostToDevice));
      V_CHECK(cudaMemcpy(d_xi, xi.data(), sizeof(double) * xi.size(), cudaMemcpyHostToDevice));
      rm::BatchOptions copy = o;
      int count = n;
      double tp = taper;
      V_CHECK(cudaDeviceSynchronize());
      const auto t0 = std::chrono::steady_clock::now();
      if (dual) {
        void* args[] = {&copy, &d_base, &d_dirs, &d_xi, &count, &tp, &d_I, &d_dI, &d_meta};
        tracer_.launch("render_samples_dual_kernel", unsigned((n + 63) / 64), 64, args);
      } else {
        void* args[] = {&copy, &d_base, &d_xi, &count, &tp, &d_I, &d_meta};
        tracer_.launch("render_samples_plain_kernel", unsigned((n + 63) / 64), 64, args);
      }
      V_CHECK(cudaDeviceSynchronize());
      out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      out.I.resize(n);
      out.meta.resize(3 * n);
      V_CHECK(cudaMemcpy(out.I.data(), d_I, sizeof(double) * n, cudaMemcpyDeviceToHost));
      V_CHECK(cudaMemcpy(out.meta.data(), d_meta, sizeof(int) * 3 * n, cudaMemcpyDeviceToHost));
      if (dual) {
        out.dI.resize(size_t(out.P) * n);
        V_CHECK(cudaMemcpy(out.dI.data(), d_dI, sizeof(double) * out.dI.size(), cudaMemcpyDeviceToHost));
      }
      for (void* p : {(void*)d_base, (void*)d_dirs, (void*)d_xi, (void*)d_I, (void*)d_dI, (void*)d_meta}) cudaFree(p);
      return out;
    }
    throw std::runtime_error("metric " + id + " is not in the catalog");
  }

  /** edge_bisect_kernel: segs[4 i ..] = (x start, x end, y, expected start branch); returns out[4 i ..] = (x*, I start side, I end side, flag). */
  std::vector<double> edge_bisect(const std::string& id, const rm::BatchOptions& o, const Theta& base, const std::vector<double>& segs,
                                  int iters, double taper) {
    for (const CatalogEntry& e : catalog_) {
      if (e.id != id) continue;
      ModuleOptions options;
      options.batch = true;
      options.tangents = 2;
      if (!tracer_.select(e, Precision::Double, options)) throw std::runtime_error(tracer_.error());
      const int n = int(segs.size() / 4);
      std::vector<double> out(segs.size());
      if (n == 0) return out;
      double *d_base = nullptr, *d_seg = nullptr, *d_out = nullptr;
      V_CHECK(cudaMalloc(&d_base, sizeof(Theta)));
      V_CHECK(cudaMalloc(&d_seg, sizeof(double) * segs.size()));
      V_CHECK(cudaMalloc(&d_out, sizeof(double) * segs.size()));
      V_CHECK(cudaMemcpy(d_base, base.data(), sizeof(Theta), cudaMemcpyHostToDevice));
      V_CHECK(cudaMemcpy(d_seg, segs.data(), sizeof(double) * segs.size(), cudaMemcpyHostToDevice));
      rm::BatchOptions copy = o;
      int count = n, it = iters;
      double tp = taper;
      void* args[] = {&copy, &d_base, &d_seg, &count, &it, &tp, &d_out};
      tracer_.launch("edge_bisect_kernel", unsigned((n + 31) / 32), 32, args);
      V_CHECK(cudaDeviceSynchronize());
      V_CHECK(cudaMemcpy(out.data(), d_out, sizeof(double) * out.size(), cudaMemcpyDeviceToHost));
      for (void* p : {(void*)d_base, (void*)d_seg, (void*)d_out}) cudaFree(p);
      return out;
    }
    throw std::runtime_error("metric " + id + " is not in the catalog");
  }

  /** Visibilities of linear samples at uv (wavelengths): out[j C + k], as obs::visibilities_cpu (visibility_kernel). */
  std::vector<obs::cplx> visibilities(const obs::LinearSamples& ls, const std::vector<double>& uv, double* ms = nullptr) {
    const CatalogEntry& e = catalog_.front();
    ModuleOptions options;
    options.batch = true;
    options.tangents = 1;
    if (!tracer_.select(e, Precision::Double, options)) throw std::runtime_error(tracer_.error());
    const int n = int(ls.size()), C = ls.cols(), J = int(uv.size() / 2);
    std::vector<double> raw(2 * size_t(J) * C, 0.0);
    std::vector<obs::cplx> out(size_t(J) * C);
    if (J == 0) return out;
    double *d_X = nullptr, *d_cb = nullptr, *d_uv = nullptr, *d_out = nullptr;
    V_CHECK(cudaMalloc(&d_X, sizeof(double) * std::max<size_t>(1, ls.X.size())));
    V_CHECK(cudaMalloc(&d_cb, sizeof(double) * std::max<size_t>(1, ls.cb.size())));
    V_CHECK(cudaMalloc(&d_uv, sizeof(double) * uv.size()));
    V_CHECK(cudaMalloc(&d_out, sizeof(double) * raw.size()));
    if (n) {
      V_CHECK(cudaMemcpy(d_X, ls.X.data(), sizeof(double) * ls.X.size(), cudaMemcpyHostToDevice));
      V_CHECK(cudaMemcpy(d_cb, ls.cb.data(), sizeof(double) * ls.cb.size(), cudaMemcpyHostToDevice));
    }
    V_CHECK(cudaMemcpy(d_uv, uv.data(), sizeof(double) * uv.size(), cudaMemcpyHostToDevice));
    V_CHECK(cudaMemset(d_out, 0, sizeof(double) * raw.size()));
    V_CHECK(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    // Chunks of 65536 samples: each block then loops 256 times, a few ms (see visibility_kernel on the watchdog).
    const int chunk = 65536;
    for (int s0 = 0; s0 < n; s0 += chunk) {
      double* X0 = d_X + 2 * size_t(s0);
      double* cb0 = d_cb + 3 * size_t(C) * s0;
      int nn = std::min(chunk, n - s0), CC = C, JJ = J;
      void* args[] = {&X0, &cb0, &nn, &CC, &d_uv, &JJ, &d_out};
      tracer_.launch("visibility_kernel", unsigned(J), 256, args);
    }
    V_CHECK(cudaDeviceSynchronize());
    if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    V_CHECK(cudaMemcpy(raw.data(), d_out, sizeof(double) * raw.size(), cudaMemcpyDeviceToHost));
    for (void* p : {(void*)d_X, (void*)d_cb, (void*)d_uv, (void*)d_out}) cudaFree(p);
    for (size_t q = 0; q < out.size(); q++) out[q] = obs::cplx(raw[2 * q], raw[2 * q + 1]);
    return out;
  }

  /** Capture boundary along model-sky rays (ox, oy, ex, ey) between distances t0 and t1: out[2 i ..] = (distance, flag). */
  std::vector<double> curve_bisect(const std::string& id, rm::BatchOptions o, const Theta& base, const std::vector<double>& rays,
                                   double t0, double t1, int iters) {
    for (const CatalogEntry& e : catalog_) {
      if (e.id != id) continue;
      ModuleOptions options;
      options.batch = true;
      options.tangents = 2;
      if (!tracer_.select(e, Precision::Double, options)) throw std::runtime_error(tracer_.error());
      const int n = int(rays.size() / 4);
      std::vector<double> out(2 * size_t(n));
      if (n == 0) return out;
      double *d_base = nullptr, *d_ray = nullptr, *d_out = nullptr;
      V_CHECK(cudaMalloc(&d_base, sizeof(Theta)));
      V_CHECK(cudaMalloc(&d_ray, sizeof(double) * rays.size()));
      V_CHECK(cudaMalloc(&d_out, sizeof(double) * out.size()));
      V_CHECK(cudaMemcpy(d_base, base.data(), sizeof(Theta), cudaMemcpyHostToDevice));
      V_CHECK(cudaMemcpy(d_ray, rays.data(), sizeof(double) * rays.size(), cudaMemcpyHostToDevice));
      o.disk = 0;
      int count = n, it = iters;
      void* args[] = {&o, &d_base, &d_ray, &count, &t0, &t1, &it, &d_out};
      tracer_.launch("curve_bisect_kernel", unsigned((n + 31) / 32), 32, args);
      V_CHECK(cudaDeviceSynchronize());
      V_CHECK(cudaMemcpy(out.data(), d_out, sizeof(double) * out.size(), cudaMemcpyDeviceToHost));
      for (void* p : {(void*)d_base, (void*)d_ray, (void*)d_out}) cudaFree(p);
      return out;
    }
    throw std::runtime_error("metric " + id + " is not in the catalog");
  }

 private:
  double* upload(const std::vector<Vec3>& v) {
    double* d = nullptr;
    V_CHECK(cudaMalloc(&d, sizeof(double) * 3 * v.size()));
    V_CHECK(cudaMemcpy(d, v.data(), sizeof(double) * 3 * v.size(), cudaMemcpyHostToDevice));
    return d;
  }
  std::vector<rm::RayOut> download(rm::RayOut* d_out, int n, std::initializer_list<double*> extra) {
    std::vector<rm::RayOut> out(n);
    V_CHECK(cudaMemcpy(out.data(), d_out, sizeof(rm::RayOut) * n, cudaMemcpyDeviceToHost));
    cudaFree(d_out);
    for (double* p : extra) cudaFree(p);
    return out;
  }
  NvrtcTracer& tracer_;
  const std::vector<CatalogEntry>& catalog_;
};

inline rm::BatchOptions rk45(const std::vector<double>& params, double rtol, double escape_radius, double length_scale = 1) {
  rm::BatchOptions o{};
  std::copy(params.begin(), params.end(), o.params);
  o.step_fraction = 0.01;
  o.min_step = 1e-9;
  o.escape_radius = escape_radius;
  o.rtol = rtol;
  o.length_scale = length_scale;
  o.max_steps = 2000000;
  o.integrator = rm::INTEGRATOR_RK45;
  o.disk = 0;
  return o;
}

inline rm::BatchOptions rk4(const std::vector<double>& params, double step_fraction, double escape_radius) {
  rm::BatchOptions o{};
  std::copy(params.begin(), params.end(), o.params);
  o.step_fraction = step_fraction;
  o.min_step = 1e-4;
  o.escape_radius = escape_radius;
  o.max_steps = 20000000;
  o.integrator = rm::INTEGRATOR_RK4;
  return o;
}

inline const char* fate_name(int f) {
  static const char* names[] = {"escaped", "captured", "disk", "unfinished"};
  return names[std::min(std::max(f, 0), 3)];
}

inline double radius(const double* y) { return std::sqrt(y[1] * y[1] + y[2] * y[2] + y[3] * y[3]); }


/** Observed image of n x n pixels (uas), circular Gaussian beam (FWHM, uas), theta_g (uas / M), PA (rad), flux scale A. */
struct ObsSpec {
  int n;
  double pixel, beam, theta_g, pa, A;
};

/**
 * Smooth velocity field V_d(xi) = v_d(phi) g(rho - rho_c(phi)) e_rho about the centre O,
 * rho_c(phi) the capture boundary at theta_0, v_d = d rho_c / d theta_d, g(x) = (1 - (x/W)^2)^2 for |x| < W.
 * Any Lipschitz V gives the same gradient in exact arithmetic; the choice only changes the variance.
 */
struct RingFlow {
  double ox = 0, oy = 0, W = 1.5;
  int n = 0, P = 0;
  std::vector<double> rho, v;  // rho_c at phi_k = -pi + 2 pi k / n; v[P k + d]
  /** V (2 per direction) and div V (1 per direction) at (x, y): out[2 d], out[2 d + 1], out[2 P + d]. */
  void at(double x, double y, double* out) const {
    for (int k = 0; k < 3 * P; k++) out[k] = 0;
    if (n == 0) return;
    const double dx = x - ox, dy = y - oy, r = std::hypot(dx, dy);
    if (r < 1e-9) return;
    const double f = (std::atan2(dy, dx) + PI) / (2 * PI) * n;
    const int k = int(std::floor(f));
    const double t = f - k;
    const int k0 = ((k % n) + n) % n, k1 = (k0 + 1) % n;
    const double xx = r - ((1 - t) * rho[k0] + t * rho[k1]);
    if (std::fabs(xx) >= W) return;
    const double q = 1 - (xx / W) * (xx / W), g = q * q, gp = -4 * xx / (W * W) * q;
    for (int d = 0; d < P; d++) {
      const double vd = (1 - t) * v[P * k0 + d] + t * v[P * k1 + d];
      out[2 * d] = vd * g * dx / r;
      out[2 * d + 1] = vd * g * dy / r;
      out[2 * P + d] = vd * (gp + g / r);
    }
  }
};

constexpr double kSceneR = 1000, kSceneL = 22, kSceneTaper = 0.75;

/** Kerr scene options: RK4 step fraction 0.01, Hermite disk crossing, escape at 1.01 R. */
inline rm::BatchOptions scene_options(double a) {
  rm::BatchOptions o = rk4({1, a}, 0.01, 1.01 * kSceneR);
  o.disk = 1;
  o.max_steps = 200000;
  o.crossing = rm::CROSSING_HERMITE;
  return o;
}

/**
 * Step 7's production tracer for the same scenes (--tracer-speed): RK4 step 0.015 r, grown by r / 10 beyond 10 M, at
 * most r / 2; outgoing rays escaped beyond 50 M. Gate 1 and step 6 keep scene_options so their results reproduce.
 */
inline rm::BatchOptions fast_scene_options(double a) {
  rm::BatchOptions o = scene_options(a);
  o.step_fraction = 0.015;
  o.far_radius = 10;
  o.far_power = 1;
  o.step_cap = 0.5;
  o.escape_outgoing = 50;
  return o;
}

inline Gpu::Theta scene_theta(double a, double incl) {
  Gpu::Theta t{};
  t[0] = 1;
  t[1] = a;
  t[2 + rm::THETA_RADIUS] = kSceneR;
  t[2 + rm::THETA_INCLINATION] = incl;
  return t;
}

/** The method's model sky for one scene: refined samples with tangents along (a, i), the ring flow, and the edge term. */
struct MethodSky {
  std::vector<double> xi_m, w_m, I_m, dI_m, dIf_m, F_m;  // refined samples; plain and flow derivatives (2 each); flow (6)
  Gpu::SampleImage base;                                 // the 512^2 base render (P = 4: a, i, u, v)
  std::vector<double> dIf_b, F_b;                        // base samples' flow derivatives and flow
  std::vector<double> pts, coef, coef_half, coef_plain;  // edge points; coefficients relative to the flow, every other row, plain
  RingFlow flow;
  double rho_min = 0, rho_max = 0, vmax[2] = {0, 0}, flow_check = 0, method_s = 0;
  double curve_s = 0, base_s = 0, refine_s = 0, edge_s = 0;  // wall time of the parts (curve includes its 1e-3 check)
  size_t bad = 0, nb = 0, refined_cells = 0, ne = 0, dropped = 0;
};

/** Step 7 cost options of method_sky; the defaults reproduce gate 1 and step 6. */
struct MethodConfig {
  bool fast_tracer = false;     // fast_scene_options instead of scene_options
  bool velocity_check = true;   // also measure the curve's velocity at h = 1e-3 (a check, not used)
  double curve_bracket = 0;     // > 0: bisect the perturbed curves within rho_0 +- this (M), not over [0.5, 14]
  int refine = 8;               // flagged cells are resampled refine x refine
};


// Shared image-assembly and gradient-method helpers (validate.cpp)
void stratified(double L, int n, int k, unsigned seed, std::vector<double>& xi, double& w);
void assemble(const ObsSpec& sp, const std::vector<double>& xi, const std::vector<double>& w, const std::vector<double>& I,
              const std::vector<double>* dI, int P, std::vector<double>& img, std::vector<double>* jac,
              const std::vector<double>* flow = nullptr);
void add_edge_term(const ObsSpec& sp, const std::vector<double>& pts, const std::vector<double>& coef, int P, std::vector<double>& jac);
double loss(const std::vector<double>& img, const std::vector<double>& data, double sigma_n);
MethodSky method_sky(Gpu& gpu, double a_scene, double incl_scene, const std::vector<double>& xi_base, double w_base,
                     const MethodConfig& mc = {});

// Physics and sensitivity checks (validate_physics.cpp)
CheckResult check_deflection(Gpu& gpu);
CheckResult check_schwarzschild_shadow(Gpu& gpu);
CheckResult check_kerr_shadow(Gpu& gpu);
CheckResult check_reissner_nordstrom(Gpu& gpu);
CheckResult check_orbits(Gpu& gpu);
CheckResult check_constraint_drift(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog);
CheckResult check_convergence(Gpu& gpu);
CheckResult check_sensitivities(Gpu& gpu, const std::string& generated_dir);

}  // namespace rm_val
