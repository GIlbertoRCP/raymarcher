// Generated from spacetime "Ellis wormhole" (metrics/ellis-wormhole.st) by compiler/src/backend-cuda.ts.
// Do not edit; run `npm run export-cuda` instead.
#pragma once

#ifndef RM_HD
#if defined(__CUDACC__)
#define RM_HD __host__ __device__
#else
#define RM_HD
#endif
#endif

#ifndef RM_UNROLL
#if defined(__CUDACC__)
#define RM_UNROLL _Pragma("unroll")
#else
#define RM_UNROLL
#endif
#endif

#ifndef __CUDACC_RTC__
#include <cmath>
#endif

namespace rm {
namespace ellis_wormhole {

#ifndef __CUDACC_RTC__
using std::cos;
using std::exp;
using std::log;
using std::pow;
using std::sin;
using std::sqrt;
#endif

constexpr const char* NAME = "Ellis wormhole";
constexpr int PARAM_COUNT = 1;
constexpr bool HAS_HORIZON = false;
constexpr bool HAS_DISK = false;
constexpr int EXIT_COUNT = 1;

template <typename Real>
RM_HD inline void metric_eval(const Real x[4], const Real* params, Real g[16], Real dg[64]) {
  (void)x;
  (void)params;
  const Real t13 = params[0] * params[0];
  const Real t8 = x[1] * x[1];
  const Real t9 = x[2] * x[2];
  const Real t11 = x[3] * x[3];
  const Real t12 = t8 + t9 + t11;
  const Real t15 = t12 * Real(4.0);
  const Real t16 = Real(1.0) / (t15);
  const Real t17 = t13 * t16;
  const Real t18 = Real(1.0) + t17;
  const Real t20 = t18 * t18;
  const Real t26 = Real(1.0) / (t15 * t15);
  const Real t34 = x[1] * t13 * t18 * t26 * Real(-16.0);
  const Real t39 = x[2] * t13 * t18 * t26 * Real(-16.0);
  const Real t44 = x[3] * t13 * t18 * t26 * Real(-16.0);
  g[0] = Real(-1.0);
  g[1] = Real(0.0);
  g[2] = Real(0.0);
  g[3] = Real(0.0);
  g[4] = Real(0.0);
  g[5] = t20;
  g[6] = Real(0.0);
  g[7] = Real(0.0);
  g[8] = Real(0.0);
  g[9] = Real(0.0);
  g[10] = t20;
  g[11] = Real(0.0);
  g[12] = Real(0.0);
  g[13] = Real(0.0);
  g[14] = Real(0.0);
  g[15] = t20;
  dg[0] = Real(0.0);
  dg[1] = Real(0.0);
  dg[2] = Real(0.0);
  dg[3] = Real(0.0);
  dg[4] = Real(0.0);
  dg[5] = Real(0.0);
  dg[6] = Real(0.0);
  dg[7] = Real(0.0);
  dg[8] = Real(0.0);
  dg[9] = Real(0.0);
  dg[10] = Real(0.0);
  dg[11] = Real(0.0);
  dg[12] = Real(0.0);
  dg[13] = Real(0.0);
  dg[14] = Real(0.0);
  dg[15] = Real(0.0);
  dg[16] = Real(0.0);
  dg[17] = Real(0.0);
  dg[18] = Real(0.0);
  dg[19] = Real(0.0);
  dg[20] = Real(0.0);
  dg[21] = t34;
  dg[22] = Real(0.0);
  dg[23] = Real(0.0);
  dg[24] = Real(0.0);
  dg[25] = Real(0.0);
  dg[26] = t34;
  dg[27] = Real(0.0);
  dg[28] = Real(0.0);
  dg[29] = Real(0.0);
  dg[30] = Real(0.0);
  dg[31] = t34;
  dg[32] = Real(0.0);
  dg[33] = Real(0.0);
  dg[34] = Real(0.0);
  dg[35] = Real(0.0);
  dg[36] = Real(0.0);
  dg[37] = t39;
  dg[38] = Real(0.0);
  dg[39] = Real(0.0);
  dg[40] = Real(0.0);
  dg[41] = Real(0.0);
  dg[42] = t39;
  dg[43] = Real(0.0);
  dg[44] = Real(0.0);
  dg[45] = Real(0.0);
  dg[46] = Real(0.0);
  dg[47] = t39;
  dg[48] = Real(0.0);
  dg[49] = Real(0.0);
  dg[50] = Real(0.0);
  dg[51] = Real(0.0);
  dg[52] = Real(0.0);
  dg[53] = t44;
  dg[54] = Real(0.0);
  dg[55] = Real(0.0);
  dg[56] = Real(0.0);
  dg[57] = Real(0.0);
  dg[58] = t44;
  dg[59] = Real(0.0);
  dg[60] = Real(0.0);
  dg[61] = Real(0.0);
  dg[62] = Real(0.0);
  dg[63] = t44;
}

template <typename Real>
RM_HD inline Real geodesic_rhs(const Real y[8], const Real* params, Real dy[8]) {
  const Real* x = y;
  (void)x;
  (void)params;
  const Real t13 = params[0] * params[0];
  const Real t8 = x[1] * x[1];
  const Real t9 = x[2] * x[2];
  const Real t11 = x[3] * x[3];
  const Real t12 = t8 + t9 + t11;
  const Real t15 = t12 * Real(4.0);
  const Real t16 = Real(1.0) / (t15);
  const Real t17 = t13 * t16;
  const Real t18 = Real(1.0) + t17;
  const Real t20 = t18 * t18;
  const Real t26 = Real(1.0) / (t15 * t15);
  const Real t34 = x[1] * t13 * t18 * t26 * Real(-16.0);
  const Real t39 = x[2] * t13 * t18 * t26 * Real(-16.0);
  const Real t44 = x[3] * t13 * t18 * t26 * Real(-16.0);
  const Real a00 = Real(-1.0), a01 = Real(0.0), a02 = Real(0.0), a03 = Real(0.0);
  const Real a10 = Real(0.0), a11 = t20, a12 = Real(0.0), a13 = Real(0.0);
  const Real a20 = Real(0.0), a21 = Real(0.0), a22 = t20, a23 = Real(0.0);
  const Real a30 = Real(0.0), a31 = Real(0.0), a32 = Real(0.0), a33 = t20;
  const Real b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  const Real b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const Real b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  const Real b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  const Real s = Real(1) / (b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06);
  const Real i00 = (a11 * b11 - a12 * b10 + a13 * b09) * s;
  const Real i01 = (a02 * b10 - a01 * b11 - a03 * b09) * s;
  const Real i02 = (a31 * b05 - a32 * b04 + a33 * b03) * s;
  const Real i03 = (a22 * b04 - a21 * b05 - a23 * b03) * s;
  const Real i11 = (a00 * b11 - a02 * b08 + a03 * b07) * s;
  const Real i12 = (a32 * b02 - a30 * b05 - a33 * b01) * s;
  const Real i13 = (a20 * b05 - a22 * b02 + a23 * b01) * s;
  const Real i22 = (a30 * b04 - a31 * b02 + a33 * b00) * s;
  const Real i23 = (a21 * b02 - a20 * b04 - a23 * b00) * s;
  const Real i33 = (a20 * b03 - a21 * b01 + a22 * b00) * s;
  const Real k0 = i00 * y[4] + i01 * y[5] + i02 * y[6] + i03 * y[7];
  const Real k1 = i01 * y[4] + i11 * y[5] + i12 * y[6] + i13 * y[7];
  const Real k2 = i02 * y[4] + i12 * y[5] + i22 * y[6] + i23 * y[7];
  const Real k3 = i03 * y[4] + i13 * y[5] + i23 * y[6] + i33 * y[7];
  dy[0] = k0;
  dy[1] = k1;
  dy[2] = k2;
  dy[3] = k3;
  const Real kk11 = k1 * k1;
  const Real kk22 = k2 * k2;
  const Real kk33 = k3 * k3;
  dy[4] = Real(0.0);
  dy[5] = Real(0.5) * t34 * kk11 + Real(0.5) * t34 * kk22 + Real(0.5) * t34 * kk33;
  dy[6] = Real(0.5) * t39 * kk11 + Real(0.5) * t39 * kk22 + Real(0.5) * t39 * kk33;
  dy[7] = Real(0.5) * t44 * kk11 + Real(0.5) * t44 * kk22 + Real(0.5) * t44 * kk33;
  return Real(0.5) * (k0 * y[4] + k1 * y[5] + k2 * y[6] + k3 * y[7]);
}

template <typename Real>
RM_HD inline Real horizon_value(const Real x[4], const Real* params) {
  (void)x;
  (void)params;
  return Real(1.0);
}

template <typename Real>
RM_HD inline Real exit_value_0(const Real x[4], const Real* params) {
  (void)x;
  (void)params;
  const Real t8 = x[1] * x[1];
  const Real t9 = x[2] * x[2];
  const Real t11 = x[3] * x[3];
  const Real t22 = params[0] * Real(0.02);
  const Real t23 = t22 * t22;
  const Real t24 = Real(-1.0) * t23;
  const Real t25 = t8 + t9 + t11 + t24;
  return t25;
}

template <typename Real>
RM_HD inline int exit_index(const Real x[4], const Real* params) {
  (void)x;
  (void)params;
  if (exit_value_0(x, params) < Real(0)) return 0;
  return -1;
}

template <typename Real>
RM_HD inline Real disk_radius(const Real x[4], const Real* params) {
  (void)x;
  (void)params;
  return Real(0.0);
}

template <typename Real>
RM_HD inline Real disk_omega(const Real x[4], const Real* params) {
  (void)x;
  (void)params;
  return Real(0.0);
}

template <typename Real>
RM_HD inline Real disk_inner(const Real x[4], const Real* params) {
  (void)x;
  (void)params;
  return Real(0.0);
}

template <typename Real>
RM_HD inline Real disk_outer(const Real x[4], const Real* params) {
  (void)x;
  (void)params;
  return Real(0.0);
}

template <typename Real>
RM_HD inline Real length_scale(const Real x[4], const Real* params) {
  (void)x;
  (void)params;
  return params[0];
}

// Jacobian-vector product of metric_eval along P directions (compiler/src/tangent.ts):
// dx[4 d + i], dparams[PARAM_COUNT d + k] -> tg[16 d + 4 mu + nu], tdg[64 d + 16 c + 4 mu + nu].
template <typename Real, int P>
RM_HD inline void metric_jvp(const Real x[4], const Real* params, const Real* dx, const Real* dparams,
                             Real g[16], Real dg[64], Real* tg, Real* tdg) {
  (void)x;
  (void)params;
  (void)dx;
  (void)dparams;
  constexpr int NP = 1;
  (void)NP;
  const Real t13 = params[0] * params[0];
  const Real t8 = x[1] * x[1];
  const Real t9 = x[2] * x[2];
  const Real t11 = x[3] * x[3];
  const Real t12 = t8 + t9 + t11;
  const Real t15 = t12 * Real(4.0);
  const Real t16 = Real(1.0) / (t15);
  const Real t17 = t13 * t16;
  const Real t18 = Real(1.0) + t17;
  const Real t20 = t18 * t18;
  const Real t26 = Real(1.0) / (t15 * t15);
  const Real t34 = x[1] * t13 * t18 * t26 * Real(-16.0);
  const Real t39 = x[2] * t13 * t18 * t26 * Real(-16.0);
  const Real t44 = x[3] * t13 * t18 * t26 * Real(-16.0);
  const Real t66 = Real(1.0) / (t15 * t15 * t15);
  g[0] = Real(-1.0);
  g[1] = Real(0.0);
  g[2] = Real(0.0);
  g[3] = Real(0.0);
  g[4] = Real(0.0);
  g[5] = t20;
  g[6] = Real(0.0);
  g[7] = Real(0.0);
  g[8] = Real(0.0);
  g[9] = Real(0.0);
  g[10] = t20;
  g[11] = Real(0.0);
  g[12] = Real(0.0);
  g[13] = Real(0.0);
  g[14] = Real(0.0);
  g[15] = t20;
  dg[0] = Real(0.0);
  dg[1] = Real(0.0);
  dg[2] = Real(0.0);
  dg[3] = Real(0.0);
  dg[4] = Real(0.0);
  dg[5] = Real(0.0);
  dg[6] = Real(0.0);
  dg[7] = Real(0.0);
  dg[8] = Real(0.0);
  dg[9] = Real(0.0);
  dg[10] = Real(0.0);
  dg[11] = Real(0.0);
  dg[12] = Real(0.0);
  dg[13] = Real(0.0);
  dg[14] = Real(0.0);
  dg[15] = Real(0.0);
  dg[16] = Real(0.0);
  dg[17] = Real(0.0);
  dg[18] = Real(0.0);
  dg[19] = Real(0.0);
  dg[20] = Real(0.0);
  dg[21] = t34;
  dg[22] = Real(0.0);
  dg[23] = Real(0.0);
  dg[24] = Real(0.0);
  dg[25] = Real(0.0);
  dg[26] = t34;
  dg[27] = Real(0.0);
  dg[28] = Real(0.0);
  dg[29] = Real(0.0);
  dg[30] = Real(0.0);
  dg[31] = t34;
  dg[32] = Real(0.0);
  dg[33] = Real(0.0);
  dg[34] = Real(0.0);
  dg[35] = Real(0.0);
  dg[36] = Real(0.0);
  dg[37] = t39;
  dg[38] = Real(0.0);
  dg[39] = Real(0.0);
  dg[40] = Real(0.0);
  dg[41] = Real(0.0);
  dg[42] = t39;
  dg[43] = Real(0.0);
  dg[44] = Real(0.0);
  dg[45] = Real(0.0);
  dg[46] = Real(0.0);
  dg[47] = t39;
  dg[48] = Real(0.0);
  dg[49] = Real(0.0);
  dg[50] = Real(0.0);
  dg[51] = Real(0.0);
  dg[52] = Real(0.0);
  dg[53] = t44;
  dg[54] = Real(0.0);
  dg[55] = Real(0.0);
  dg[56] = Real(0.0);
  dg[57] = Real(0.0);
  dg[58] = t44;
  dg[59] = Real(0.0);
  dg[60] = Real(0.0);
  dg[61] = Real(0.0);
  dg[62] = Real(0.0);
  dg[63] = t44;
RM_UNROLL
  for (int d = 0; d < P; ++d) {
    const Real d47 = params[0] * Real(2.0) * t16 * dparams[NP * d + 0];
    const Real d49 = x[1] * Real(2.0) * dx[4 * d + 1];
    const Real d51 = x[2] * Real(2.0) * dx[4 * d + 2];
    const Real d53 = x[3] * Real(2.0) * dx[4 * d + 3];
    const Real d54 = d49 + d51 + d53;
    const Real d58 = t13 * t26 * d54 * Real(-4.0);
    const Real d59 = d47 + d58;
    const Real d60 = Real(2.0) * t18 * d59;
    const Real d61 = t13 * t18 * t26 * Real(-16.0) * dx[4 * d + 1];
    const Real d63 = x[1] * params[0] * t18 * t26 * dparams[NP * d + 0] * Real(-32.0);
    const Real d64 = x[1] * t13 * t26 * Real(-16.0) * d59;
    const Real d69 = x[1] * t13 * t18 * d54 * t66 * Real(128.0);
    const Real d70 = d61 + d63 + d64 + d69;
    const Real d71 = t13 * t18 * t26 * Real(-16.0) * dx[4 * d + 2];
    const Real d72 = x[2] * params[0] * t18 * t26 * dparams[NP * d + 0] * Real(-32.0);
    const Real d73 = x[2] * t13 * t26 * Real(-16.0) * d59;
    const Real d74 = x[2] * t13 * t18 * d54 * t66 * Real(128.0);
    const Real d75 = d71 + d72 + d73 + d74;
    const Real d76 = t13 * t18 * t26 * Real(-16.0) * dx[4 * d + 3];
    const Real d77 = x[3] * params[0] * t18 * t26 * dparams[NP * d + 0] * Real(-32.0);
    const Real d78 = x[3] * t13 * t26 * Real(-16.0) * d59;
    const Real d79 = x[3] * t13 * t18 * d54 * t66 * Real(128.0);
    const Real d80 = d76 + d77 + d78 + d79;
    tg[16 * d + 0] = Real(0.0);
    tg[16 * d + 1] = Real(0.0);
    tg[16 * d + 2] = Real(0.0);
    tg[16 * d + 3] = Real(0.0);
    tg[16 * d + 4] = Real(0.0);
    tg[16 * d + 5] = d60;
    tg[16 * d + 6] = Real(0.0);
    tg[16 * d + 7] = Real(0.0);
    tg[16 * d + 8] = Real(0.0);
    tg[16 * d + 9] = Real(0.0);
    tg[16 * d + 10] = d60;
    tg[16 * d + 11] = Real(0.0);
    tg[16 * d + 12] = Real(0.0);
    tg[16 * d + 13] = Real(0.0);
    tg[16 * d + 14] = Real(0.0);
    tg[16 * d + 15] = d60;
    tdg[64 * d + 0] = Real(0.0);
    tdg[64 * d + 1] = Real(0.0);
    tdg[64 * d + 2] = Real(0.0);
    tdg[64 * d + 3] = Real(0.0);
    tdg[64 * d + 4] = Real(0.0);
    tdg[64 * d + 5] = Real(0.0);
    tdg[64 * d + 6] = Real(0.0);
    tdg[64 * d + 7] = Real(0.0);
    tdg[64 * d + 8] = Real(0.0);
    tdg[64 * d + 9] = Real(0.0);
    tdg[64 * d + 10] = Real(0.0);
    tdg[64 * d + 11] = Real(0.0);
    tdg[64 * d + 12] = Real(0.0);
    tdg[64 * d + 13] = Real(0.0);
    tdg[64 * d + 14] = Real(0.0);
    tdg[64 * d + 15] = Real(0.0);
    tdg[64 * d + 16] = Real(0.0);
    tdg[64 * d + 17] = Real(0.0);
    tdg[64 * d + 18] = Real(0.0);
    tdg[64 * d + 19] = Real(0.0);
    tdg[64 * d + 20] = Real(0.0);
    tdg[64 * d + 21] = d70;
    tdg[64 * d + 22] = Real(0.0);
    tdg[64 * d + 23] = Real(0.0);
    tdg[64 * d + 24] = Real(0.0);
    tdg[64 * d + 25] = Real(0.0);
    tdg[64 * d + 26] = d70;
    tdg[64 * d + 27] = Real(0.0);
    tdg[64 * d + 28] = Real(0.0);
    tdg[64 * d + 29] = Real(0.0);
    tdg[64 * d + 30] = Real(0.0);
    tdg[64 * d + 31] = d70;
    tdg[64 * d + 32] = Real(0.0);
    tdg[64 * d + 33] = Real(0.0);
    tdg[64 * d + 34] = Real(0.0);
    tdg[64 * d + 35] = Real(0.0);
    tdg[64 * d + 36] = Real(0.0);
    tdg[64 * d + 37] = d75;
    tdg[64 * d + 38] = Real(0.0);
    tdg[64 * d + 39] = Real(0.0);
    tdg[64 * d + 40] = Real(0.0);
    tdg[64 * d + 41] = Real(0.0);
    tdg[64 * d + 42] = d75;
    tdg[64 * d + 43] = Real(0.0);
    tdg[64 * d + 44] = Real(0.0);
    tdg[64 * d + 45] = Real(0.0);
    tdg[64 * d + 46] = Real(0.0);
    tdg[64 * d + 47] = d75;
    tdg[64 * d + 48] = Real(0.0);
    tdg[64 * d + 49] = Real(0.0);
    tdg[64 * d + 50] = Real(0.0);
    tdg[64 * d + 51] = Real(0.0);
    tdg[64 * d + 52] = Real(0.0);
    tdg[64 * d + 53] = d80;
    tdg[64 * d + 54] = Real(0.0);
    tdg[64 * d + 55] = Real(0.0);
    tdg[64 * d + 56] = Real(0.0);
    tdg[64 * d + 57] = Real(0.0);
    tdg[64 * d + 58] = d80;
    tdg[64 * d + 59] = Real(0.0);
    tdg[64 * d + 60] = Real(0.0);
    tdg[64 * d + 61] = Real(0.0);
    tdg[64 * d + 62] = Real(0.0);
    tdg[64 * d + 63] = d80;
  }
}

// The disk functions and their tangents: out = (radius, omega, inner, outer), tout[4 d + j].
template <typename Real, int P>
RM_HD inline void disk_jvp(const Real x[4], const Real* params, const Real* dx, const Real* dparams,
                           Real out[4], Real* tout) {
  (void)x;
  (void)params;
  (void)dx;
  (void)dparams;
  constexpr int NP = 1;
  (void)NP;
  for (int j = 0; j < 4; ++j) out[j] = Real(0.0);
  for (int j = 0; j < 4 * P; ++j) tout[j] = Real(0.0);
}

// The functions above as one type, so generic code can take the metric as a
// template parameter (rm::trace_ray<rm::kerr::Metric>(...)).
struct Metric {
  static constexpr int PARAM_COUNT = 1;
  static constexpr bool HAS_HORIZON = false;
  static constexpr bool HAS_DISK = false;
  static constexpr int EXIT_COUNT = 1;
  template <typename Real>
  RM_HD static void eval(const Real x[4], const Real* p, Real g[16], Real dg[64]) { metric_eval(x, p, g, dg); }
  template <typename Real>
  RM_HD static Real rhs(const Real y[8], const Real* p, Real dy[8]) { return ellis_wormhole::geodesic_rhs(y, p, dy); }
  template <typename Real>
  RM_HD static int exit_index(const Real x[4], const Real* p) { return ellis_wormhole::exit_index(x, p); }
  template <typename Real>
  RM_HD static Real horizon_value(const Real x[4], const Real* p) { return ellis_wormhole::horizon_value(x, p); }
  template <typename Real>
  RM_HD static Real disk_radius(const Real x[4], const Real* p) { return ellis_wormhole::disk_radius(x, p); }
  template <typename Real>
  RM_HD static Real disk_omega(const Real x[4], const Real* p) { return ellis_wormhole::disk_omega(x, p); }
  template <typename Real>
  RM_HD static Real disk_inner(const Real x[4], const Real* p) { return ellis_wormhole::disk_inner(x, p); }
  template <typename Real>
  RM_HD static Real disk_outer(const Real x[4], const Real* p) { return ellis_wormhole::disk_outer(x, p); }
  template <typename Real>
  RM_HD static Real length_scale(const Real x[4], const Real* p) { return ellis_wormhole::length_scale(x, p); }
  template <typename Real, int P>
  RM_HD static void jvp(const Real x[4], const Real* p, const Real* dx, const Real* dp, Real g[16], Real dg[64], Real* tg, Real* tdg) {
    ellis_wormhole::metric_jvp<Real, P>(x, p, dx, dp, g, dg, tg, tdg);
  }
  template <typename Real, int P>
  RM_HD static void disk_jvp(const Real x[4], const Real* p, const Real* dx, const Real* dp, Real out[4], Real* tout) {
    ellis_wormhole::disk_jvp<Real, P>(x, p, dx, dp, out, tout);
  }
};

}  // namespace ellis_wormhole
}  // namespace rm
