// The fp64 validation suite (docs/phase-2-plan.md, steps 3 and 5), run on the
// GPU through the NVRTC batch kernels: raymarcher --validate [--out <dir>].
#pragma once

#include <string>
#include <vector>

#include "nvrtc_tracer.h"

struct SystemStrings {
  std::string gpu, arch, driver, cuda_driver_api, nvrtc;
};

/** Runs every check (generated_dir holds the JS fixtures), writes <out_dir>/<check>.json and <out_dir>/fp64-suite.json; returns 0 when all pass. */
int run_validation(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys,
                   const std::string& out_dir, const std::string& generated_dir);

/** Phase 4 step 4: total-flux gradient of the forward model vs supersampled FD (raymarcher --image-gradients [--out f]). */
int run_image_gradients(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys,
                        const std::string& out_path);

/** Phase 4 step 5, gate 1: image-loss gradient (with the edge term) vs FD of supersampled images (raymarcher --gate1 [--out f]). */
int run_gate1(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys, const std::string& out_path);
/** Gate-1 diagnosis: dense dual Jacobian vs per-sample FD at several h, smooth vs branch-changing samples (raymarcher --gate1-diag). */
int run_gate1_diag(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog);
/** Phase 4 step 6: interferometric observables and data-domain loss gradients (raymarcher --observables [--out f]). */
int run_observables(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys, const std::string& out_path);
/** Phase 4 step 6: forward-model MAP bias with a systematic budget, vs the method's sample count (--observables-bias). */
/** Phase 4 step 7: the (a, i) emulator on a patch vs the direct method (--emulator-check). */
int run_emulator_check(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys, const std::string& out_path);
/** Phase 4 step 7: the method's jitter noise vs base size (--sample-budget). */
int run_sample_budget(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog);
/** Phase 4 step 7: emulator node spacing in each direction (--emulator-spacing [--out dir]). */
int run_emulator_spacing(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const std::string& save_dir);
/** Phase 4 step 7: the saved 2.5 deg emulator at mid-cell test points (--emulator-midcell [--out dir]). */
int run_emulator_midcell(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const std::string& dir, bool axes = false);
/** Phase 4 step 8: the verify patch built with emission model n (RM_EMISSION_MODEL=n --emulator-patch-model n [--out dir]). */
int run_emulator_patch(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const std::string& dir, int emission_model);
/** Phase 4 step 7: the full (a, i) emulator table, resumable (--emulator-build [--out dir]). */
int run_emulator_build(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const std::string& dir);
/** Phase 4 step 7: the patch densified in both directions vs the mean of two direct runs (--emulator-verify [--out dir]). */
int run_emulator_verify(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const std::string& dir, double a0 = 0.94,
                        double i0_deg = 60);
/** Phase 4 step 7: direct runs across one 2.5 deg inclination cell, smoothness and column checks (--emulator-scan). */
int run_emulator_scan(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, bool spin = false, double i_fixed = 0);
/** Phase 4 step 7: Hermite interpolation of the method's visibilities in (a, i) vs direct runs (--emulator-probe). */
int run_emulator_probe(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog);
/** Phase 4 step 7: the gradient method with the production tracer vs gate 1's (--method-speed). */
int run_method_speed(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys, const std::string& out_path);
/** Phase 4 step 7: RK4 tracer speed-ups vs a half-step reference (--tracer-speed). */
int run_tracer_speed(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys, const std::string& out_path);
/** Phase 4 step 7: steps per ray, warp efficiency and render time on gate 1's 512^2 base (--profile-rays). */
int run_profile_rays(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog);
int run_observables_bias(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys,
                         const std::string& out_path);

/** Phase 4: plain vs symbolic-tangent vs dual-number batch kernels on Kerr (raymarcher --bench-tangents [--out f]). */
int run_tangent_benchmark(NvrtcTracer& tracer, const std::vector<CatalogEntry>& catalog, const SystemStrings& sys,
                          const std::string& out_path);
