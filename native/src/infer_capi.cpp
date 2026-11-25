// Phase 4 step 7: C API of the inference engine (raymarcher_infer shared library), wrapped by inference/raymarcher_infer
// through ctypes. CPU only: it evaluates a saved (a, i) emulator (obs::Emulator, built on the GPU by raymarcher
// --emulator-build) and the data-domain losses of obs.h, so Python needs neither CUDA nor the tracer.
//
// Parameters are theta = (a, i [rad], theta_g [uas per M], PA [rad, the convention of obs.h]); the flux scale A is fixed
// per problem from the total flux at the truth (a labelled choice: total flux known). No exception crosses the C
// boundary: every function reports failure through its return value and an error string.
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "obs.h"

#if defined(_WIN32)
#define RM_API extern "C" __declspec(dllexport)
#else
#define RM_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

thread_local std::string g_error;

int fail(const std::string& msg) {
  g_error = msg;
  return -1;
}

struct Problem {
  std::shared_ptr<const obs::Emulator> em;
  obs::Product product = obs::Product::Visibility;
  obs::Coverage cov;  // thermal SNR cut and systematic budget applied
  obs::ClosureSets cs;
  std::vector<double> uv;
  std::vector<obs::cplx> D;
  double A = 1;
  double truth[4] = {0, 0, 0, 0};
};

struct EmulatorHandle {
  std::shared_ptr<const obs::Emulator> em;
};

/** Emulator VJ (5 columns per visibility) at theta; false outside the node or q grid. */
bool eval(const obs::Emulator& em, const double* th, double A, const std::vector<double>& uv, std::vector<obs::cplx>& VJ) {
  return em.eval(th[0], th[1], obs::Geometry{th[2], th[3], A}, uv, VJ);
}

}  // namespace

/** The last error message on this thread ("" if none). */
RM_API const char* rm_last_error() { return g_error.c_str(); }

/** Version of this API; bump on any signature change. */
RM_API int rm_api_version() { return 1; }

RM_API void* rm_emulator_load(const char* path) {
  try {
    auto h = std::make_unique<EmulatorHandle>();
    h->em = std::make_shared<const obs::Emulator>(obs::load_emulator(path));
    return h.release();
  } catch (const std::exception& e) {
    fail(e.what());
    return nullptr;
  }
}

RM_API void rm_emulator_free(void* h) { delete static_cast<EmulatorHandle*>(h); }

/** bounds = (a_min, a_max, i_min, i_max), i in rad; node counts in counts[2]. */
RM_API int rm_emulator_bounds(void* h, double* bounds, int* counts) {
  if (!h) return fail("null emulator");
  const obs::Emulator& em = *static_cast<EmulatorHandle*>(h)->em;
  bounds[0] = em.a.front();
  bounds[1] = em.a.back();
  bounds[2] = em.inc.front();
  bounds[3] = em.inc.back();
  counts[0] = int(em.a.size());
  counts[1] = int(em.inc.size());
  return 0;
}

/**
 * VJ at theta (4) with flux scale A for n baselines uv (2n, wavelengths): out holds n x 5 complex values as (re, im)
 * pairs, columns value, d/da, d/di, d/dtheta_g, d/dPA. Returns 1 outside the emulator's range, 0 on success.
 */
RM_API int rm_emulator_eval(void* h, const double* theta, double A, const double* uv, int n, double* out) {
  try {
    if (!h) return fail("null emulator");
    const std::vector<double> uvv(uv, uv + 2 * size_t(n));
    std::vector<obs::cplx> VJ;
    if (!eval(*static_cast<EmulatorHandle*>(h)->em, theta, A, uvv, VJ)) return 1;
    std::memcpy(out, VJ.data(), VJ.size() * sizeof(obs::cplx));
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}

/**
 * A synthetic EHT 2017 M87 problem (2017 April 11, 10 min cadence, the TrackOptions defaults) on the emulator: noiseless
 * data from the emulator at truth (4), the flux scale A set so the total flux is flux_jy, baselines kept where the data
 * reach snr_cut thermal sigma, then the fractional systematic budget sys_frac (a modelling choice). product: 0 complex
 * visibilities, 1 amplitudes, 2 closure phases, 3 log closure amplitudes. Null on failure.
 */
RM_API void* rm_problem_create(void* emh, int product, const double* truth, double flux_jy, double sys_frac, double snr_cut) {
  try {
    if (!emh) {
      fail("null emulator");
      return nullptr;
    }
    if (product < 0 || product > 3) {
      fail("product must be 0..3");
      return nullptr;
    }
    auto p = std::make_unique<Problem>();
    p->em = static_cast<EmulatorHandle*>(emh)->em;
    p->product = obs::Product(product);
    std::copy(truth, truth + 4, p->truth);
    obs::TrackOptions to;
    to.jd0 = obs::julian_date(2017, 4, 11);
    const obs::Coverage all = obs::uv_tracks(obs::eht2017(), obs::m87(), to);
    std::vector<obs::cplx> V0;
    if (!eval(*p->em, truth, 1, {0, 0}, V0)) {
      fail("truth outside the emulator's range");
      return nullptr;
    }
    p->A = flux_jy / V0[0].real();
    std::vector<obs::cplx> VJ;
    if (!eval(*p->em, truth, p->A, all.uv(), VJ)) {
      fail("truth outside the emulator's q grid");
      return nullptr;
    }
    obs::Coverage th = all;
    th.vis.clear();
    std::vector<obs::cplx> D;
    for (size_t m = 0; m < all.vis.size(); m++)
      if (std::abs(VJ[5 * m]) >= snr_cut * all.vis[m].sigma) {
        th.vis.push_back(all.vis[m]);
        D.push_back(VJ[5 * m]);
      }
    p->cov = obs::with_systematic(th, D, sys_frac);
    p->cs = obs::closure_sets(th);
    p->uv = p->cov.uv();
    p->D = D;
    return p.release();
  } catch (const std::exception& e) {
    fail(e.what());
    return nullptr;
  }
}

RM_API void rm_problem_free(void* h) { delete static_cast<Problem*>(h); }

/** Sizes: counts = (visibilities, closure phases, log closure amplitudes); A the flux scale. */
RM_API int rm_problem_info(void* h, int* counts, double* A) {
  if (!h) return fail("null problem");
  const Problem& p = *static_cast<Problem*>(h);
  counts[0] = int(p.D.size());
  counts[1] = int(p.cs.phases.size());
  counts[2] = int(p.cs.log_amps.size());
  *A = p.A;
  return 0;
}

/** uv (2n), sigma (n, total per component) and the current data (n complex as re, im pairs); any may be null. */
RM_API int rm_problem_arrays(void* h, double* uv, double* sigma, double* data) {
  if (!h) return fail("null problem");
  const Problem& p = *static_cast<Problem*>(h);
  for (size_t m = 0; m < p.D.size(); m++) {
    if (uv) uv[2 * m] = p.uv[2 * m], uv[2 * m + 1] = p.uv[2 * m + 1];
    if (sigma) sigma[m] = p.cov.vis[m].sigma;
    if (data) data[2 * m] = p.D[m].real(), data[2 * m + 1] = p.D[m].imag();
  }
  return 0;
}

/** Replaces the data (n complex as re, im pairs, n from rm_problem_info); sigma and the closure sets are unchanged. */
RM_API int rm_problem_set_data(void* h, const double* data) {
  if (!h) return fail("null problem");
  Problem& p = *static_cast<Problem*>(h);
  for (size_t m = 0; m < p.D.size(); m++) p.D[m] = obs::cplx(data[2 * m], data[2 * m + 1]);
  return 0;
}

/** Adds Gaussian noise of the total sigma per component to the data (std::mt19937_64 seeded with seed). */
RM_API int rm_problem_add_noise(void* h, unsigned long long seed) {
  if (!h) return fail("null problem");
  Problem& p = *static_cast<Problem*>(h);
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N;
  for (size_t m = 0; m < p.D.size(); m++) {
    const double s = p.cov.vis[m].sigma;
    const double re = N(rng), im = N(rng);
    p.D[m] += obs::cplx(s * re, s * im);
  }
  return 0;
}

/**
 * Negative log likelihood (up to a constant) at theta (4) into *L; its gradient into grad (4) and the Gauss-Newton Fisher
 * into fisher (16, row-major), each if non-null. Returns 1 outside the emulator's range (L = +inf), 0 on success.
 */
RM_API int rm_problem_loss(void* h, const double* theta, double* L, double* grad, double* fisher) {
  try {
    if (!h) return fail("null problem");
    const Problem& p = *static_cast<Problem*>(h);
    std::vector<obs::cplx> VJ;
    if (!eval(*p.em, theta, p.A, p.uv, VJ)) {
      *L = std::numeric_limits<double>::infinity();
      return 1;
    }
    std::vector<double> g, F;
    *L = obs::loss(p.product, p.cov, p.cs, VJ, 5, p.D, grad ? &g : nullptr, fisher ? &F : nullptr);
    if (grad)
      for (int k = 0; k < 4; k++) grad[k] = g[1 + k];
    if (fisher)
      for (int k = 0; k < 4; k++)
        for (int l = 0; l < 4; l++) fisher[4 * k + l] = F[5 * (1 + k) + 1 + l];
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what());
  }
}
