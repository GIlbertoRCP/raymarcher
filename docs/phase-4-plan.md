# Phase 4: the inverse problem

Given an image of a black hole, infer spin a, inclination i, angular size θ_g = GM/(c²D) and position angle, with honest, calibrated uncertainties. The tracer becomes differentiable, fits are done by gradients, and the posterior is sampled and checked for calibration.

The demo is not "we recover a = 0.94 ± 0.03". It is: recover parameters from synthetic data with known noise, show the full posterior including degeneracies, show how the spin uncertainty shrinks with resolution and signal-to-noise, and say what data like the EHT's can and cannot tell you.

Ground rules are unchanged: the user commits and pushes; every physics or statistics claim has a test with a number, a tolerance and a pass/fail; modelling choices are labelled; benchmarks state hardware, driver, resolution, scene and integrator.

## Where Phase 3 actually stands (checked 2026-11-06)

| Item | State |
| --- | --- |
| RK4 in three backends, RK45 fp64 on CUDA | done |
| `horizon`, `disk` (optically thick), Reissner–Nordström | done, validated |
| Cross-backend gate | 27 scenes, passes |
| Ellis wormhole (`exit`, second sky) | design only (`docs/wormhole-design.md`) |
| Optically thin disk | not found |
| Essay (`web/essay.html`) | not started |

Phase 4 steps 1–8 need none of the missing items. They stay open as Phase 3 work; the step 0 gate is 27 scenes until the wormhole lands.

## Gates

1. **Gradients are right.** Per-ray sensitivities agree with central finite differences in fp64 (relative 10⁻⁶); symbolic tangents agree with an independent dual-number implementation (10⁻¹⁰); the image-loss gradient agrees with finite differences of supersampled images to 1%.
2. **Posteriors are calibrated.** Simulation-based calibration passes for (a, i, θ_g, PA) on synthetic EHT 2017 interferometric data (four products, full emulator table) over at least 200 prior draws; 68% and 95% coverage within the binomial band. (Amended 2026-11-27 from "image-domain data"; see amendment 7.)
3. **Results are published** on the verification page and in an essay chapter, every number read from `validation/results/`.

## Key design decisions

- Only a and i are traced with tangents. θ_g and position angle are image-plane transforms with exact, free derivatives. Rendering in units of M at ≥ 1000 M decouples M.
- Forward mode, not adjoint: P ≈ 2–4 traced parameters, cost ≈ (1 + P)× a render, full per-pixel Jacobian (needed by Gauss–Newton and Laplace).
- Discretise, then differentiate: gradients of the integrator's actual output.
- Two independent derivative implementations: compiler-emitted symbolic JVPs (all backends) and `Dual<Real, N>` in C++.
- An image continuous in θ: black sky, flux → 0 at r_in, smooth taper at r_out. The remaining discontinuity (critical curve) gets an edge term, measured in step 5.
- Sensitivities grow like e^(γn) near the photon ring; measure clipping vs fp64 on the loss gradient.

## Amendments (from review, 2026-11-06)

1. **Pluggable emission model from step 4.** Define an emission interface (emissivity, its tangents, its parameters) instead of hard-wiring the thin disk. Add a *misspecification test* to step 8: simulate with one emission model, fit with another, report the bias. SBC alone only proves self-consistency.
2. **Render API shaped for a later adjoint.** `render(θ)` takes a batch dimension and offers both J and Jᵀv (Jᵀv from J for now), so a pixelated or neural emission map can use an adjoint without changing the Python side.
3. **fp64 on the 3070 is 1/64 of fp32.** Measure fp64-vs-clipped-fp32 near the ring at the *start* of step 4; it decides the production kernel.
4. **Budget SBC early.** Estimate 200 datasets × NUTS gradient evaluations × render cost at the end of step 3. Pin the Python stack; consider NumPyro or BlackJAX alongside Pyro (the likelihood is an external call either way).
5. **Step 9 made concrete.**
   - CNN embedding → conditional normalising flow (`sbi` or `zuko`); neural ratio estimation as a baseline.
   - Gradient-augmented training (joint score matching, Brehmer et al. "Mining gold"), using the Jacobians the tracer already computes; measure the simulation-count saving.
   - SBC on ≥ 10⁴ datasets (cheap when amortised) plus TARP expected coverage (Lemos et al. 2023).
   - Train on a family of emission models; evaluate on a held-out family; add an OOD score.
   - Datasets versioned by generator git hash and seed.
6. **Later phase:** neural-field emission fitted jointly with spin, via the adjoint.

## Amendments (user decisions, 2026-11-27)

7. **Gate 2 is on interferometric data.** It reads: SBC passes for (a, i, θ_g, PA) on synthetic EHT 2017 data (complex visibilities, visibility amplitudes, closure phases and log closure amplitudes) from the full emulator table, over at least 200 prior draws per product, with 68% and 95% coverage within the binomial band. Interferometric data are what the EHT measures. The image-domain SBC in the original wording is dropped, and the image-domain χ² of step 6 stays as a forward-model check.
8. **Step 10 (real EHT data) is deferred to future work.** It needs an optically thin emission model, which Phase 3 did not build, and the public EHT 2017 data. Phase 4 is finished with steps 8, 9, 11 and 12.
9. **Plotting and flows:** matplotlib and zuko added to `inference/requirements.txt` (pinned).

## Steps

0. Phase 3 landed and validated on the GPU (see table above).
1. **Compiler tangents.** `compiler/src/tangent.ts`: JVP of `metric_eval` (g, ∂g, δg, δ∂g) and of `disk_radius/omega/inner/outer`, for JS and CUDA first, WGSL after step 3. Tests against finite differences for every catalog metric; generated C++ JVP checked against JS to 10⁻¹². Measure code size, NVRTC compile time and registers for Kerr.
2. **Tangent integrator in JS (fp64).** Exact tangent of each RK4 stage, of the disk-crossing interpolation and of the camera frame. Per-ray FD checks; analytic sensitivities (shadow angle vs R, ∂b_crit/∂a, dr_ISCO/da, Schwarzschild d(deflection)/db).
3. **CUDA tangents + dual check.** `native/src/rm/tangent.h`, `native/src/rm/dual.h`; image kernel with P tangent channels; WGSL tangent path; fp64 GPU "sensitivities" check.
4. **Differentiable image formation.** I = g⁴ F(r) τ(r); image-plane scale/rotation; Gaussian beam; fixed stratified supersampling.
5. **Critical-curve edge term**, analytic (Bardeen outline) and generic (bisection + implicit function theorem). Gate 1.
6. **Observation model.** Image domain first (χ²); then visibilities, closure phases, log closure amplitudes, station gains; EHT 2017 (u, v) tracks.
7. **Inference engine** (`inference/`, Python): C API + ctypes, PyTorch autograd.Function, multi-start L-BFGS, Laplace (Gauss–Newton Fisher), NUTS, emcee cross-check.
8. **Calibration and information curves.** SBC ≥ 200 datasets; posterior width vs beam, SNR, inclination; misspecification test. Gate 2.
9. **Amortised inference** (see amendment 5).
10. **Real data (stretch; deferred to future work 2026-11-27, amendment 8):** EHT 2017 M87* with a declared optically thin emission model; compare θ_g with EHT Paper VI (3.8 ± 0.4 µas).
11. **Publish:** verification-page sections, essay chapter 7 with an in-browser fit, README section.
12. **Benchmarks:** gradient cost vs plain render (symbolic vs dual, fp32 vs fp64), registers/occupancy, rays/s, NUTS samples/min.

Stop and report at each checkpoint (after steps 0, 2, 3, 5, 8, 12) with numbers and plots.

## Step 1 results (2026-11-06)

Code: `compiler/src/tangent.ts` (JVP graph + JS and C++ emitters), `diff.ts` (`derive`, `differentiateParam`, `directional`), `emit.ts` (`emitSplit`), tests in `compiler/test/tangent.test.ts`, native check `generated_jvp_matches_js_backend`, measurement tool `native/tools/jvp_cost.cpp`.

| Check | Measured | Tolerance | Result |
| --- | --- | --- | --- |
| JS JVP vs central FD (g, ∂g), worst over 4 metrics × 3 param sets × 12 points × 3 directions | 6.4e-9 (RN), 5.4e-9 (Kerr) | 1e-6 | pass |
| JS JVP vs explicit symbolic second/parameter derivatives | 4.9e-15 (Kerr) | 1e-12 | pass |
| Disk JVP vs central FD (h = 1e-5) | FD error falls as h² (4.6e-7 → 4.6e-9 → 4.6e-11 for h = 1e-4 → 1e-6, Kerr ISCO at a = 0.95) | 1e-6 | pass |
| dr_ISCO/da at a = 1e-4 vs −4√(2/3) − (7/9)a | < 1e-4 | 1e-4 | pass |
| dr_ISCO/da at a = 0.98 vs FD of an independent BPT implementation | < 1e-6 | 1e-6 | pass |
| Generated C++ JVP vs JS (P = 2, 16 points per metric) | 0 (bit-identical) | 1e-12 | pass |
| Mutation test (direction offset of dθ broken) | 10 of 19 tests fail | — | tests are not vacuous |

**Finding: dr_ISCO/da is not finite at exactly a = 0.** The BPT formula has a |a| kink there (3 − Z₁ = O(a²) under a square root). Priors must exclude a = 0 or the disk inner edge must be reparametrised before step 8.

**GPU cost** (RTX 3070, driver 617.42, NVRTC 13.3, 2²⁰ points, no fast math, no register cap; `docs/benchmarks/phase4-step1-jvp-3070.json`):

| Metric | Precision | eval | JVP P = 1 | JVP P = 2 | JVP P = 2 spill (stack) |
| --- | --- | --- | --- | --- | --- |
| Schwarzschild | fp64 | 1.97 ns, 70 regs | 8.1 ns | 11.6 ns | 1,024 B |
| Kerr | fp32 | 0.079 ns, 93 regs | 3.39 ns | 12.4 ns | 2,632 B |
| Kerr | fp64 | 3.55 ns, 168 regs | 27.3 ns | 44.5 ns | 7,432 B |

NVRTC compile time for Kerr: 0.65 s (P = 1) to 1.7 s (P = 4). Emitted Kerr code: 241 statements for eval, 245 shared + 986 per direction for the JVP. The fp32 eval kernel is memory-bound, so fp32 ratios overstate the arithmetic cost.

The spills come from liveness, not size. Emitting the directions interleaved (unrolled, dependency-ordered, no loop) instead of hoisting all direction-independent temporaries cuts Kerr's stack frame from 2,632 to 768 B (fp32, P = 2) and from 7,432 to 3,984 B (fp64), measured with `nvcc --resource-usage`. The rest is the 80(1 + P) outputs the metric-level interface must hold. **Decision for step 3:** the production CUDA kernel should use a fused tangent right-hand side (8(1 + P) outputs, contracting δg and δ∂g with k inside the generated code, like `geodesic_rhs`), compared against `Dual<Real, N>`. `metric_jvp` stays as the reference and the building block for the JS integrator.

## Step 2 results (2026-11-06)

Code: `compiler/src/tangent-geodesic.ts` (`TangentSpacetime`: camera in dual numbers mirroring `static_camera`, tangent RHS, tangent RK4 mirroring `trace_ray_rk4` including dh/dθ of the state-dependent step and the disk-crossing interpolation), a length-scale JVP in `tangent.ts`, tests in `compiler/test/tangent-geodesic.test.ts`. θ = (metric params, camRadius, inclination, yaw, u, v), all traced at once.

| Check | Measured | Tolerance | Result |
| --- | --- | --- | --- |
| Per-ray dy_final/dθ vs 4-point central FD, Schwarzschild; Kerr a = 0.3 and 0.94; RN q = 0.6 (R = 50 M, i = 60°, 16 rays each, escaped and disk) | 3.4e-11, 4.3e-9, 1.1e-8, 6.9e-8 over 95–109 (ray, input) pairs; 1–6 pairs skipped where the FD step changed the step count | 1e-6 | pass |
| d(shadow angle)/dR, Schwarzschild static observer, R = 4, 10, 50, 1000 M | ≤ 1.2e-15 | 1e-9 | pass |
| ∂b_crit/∂a, equatorial Kerr, a = 0.5 and 0.9, both sides, implicit-function estimate at b − b_crit = 1e-3, 1e-4, 1e-5 | converges linearly; 1.5e-5 to 1.1e-4 at 1e-5 | 1e-3 and decreasing | pass |
| d(sweep)/du vs the exact Schwarzschild orbit integral (finite radii), b = 6, 10, 30, 100 M | 9e-11 to 7.5e-9 | 1e-6 | pass |
| Mutations: drop dh/dθ; drop the disk-interpolation df/dθ | FD error 1.1–1.3 on every case | — | tests catch both |

dr_ISCO/da is checked at the function level (step 1). Sign convention worth remembering: rays are traced backwards, so p_t > 0 and E = −p_t < 0; b = L/E is the physical impact parameter, and the traced curve turns with sign(L) = −sign(b).

The ∂b_crit/∂a check is the first use of the implicit function theorem on fate boundaries (step 5's generic edge velocity): −(∂φ/∂a)/(∂φ/∂b) from escaping rays near the critical curve converges to the boundary velocity with error ∝ (b − b_crit).

## Step 3 results (2026-11-06)

Code: `native/src/rm/dual.h` (`Dual<T, N>`), `native/src/rm/tangent.h` (symbolic tangent RK4 from `M::jvp`; dual camera rays; helpers), `static_camera_t` / `camera_ray_t` templated on Real in `geodesic.h` (the double `static_camera` now calls them), tangent batch kernels `trace_tangent_rays_kernel` / `trace_dual_rays_kernel` in `kernels/tracer.cu` (`ModuleOptions.tangents` → `-DRM_TANGENT_P`), fp64 check `sensitivities` in `validate.cpp`, `raymarcher --bench-tangents`. JS fixture `native/generated/fixtures/tangent-rays.json` (from `export-cuda`).

**Fix found by the dual check:** RK45 located the disk crossing by bisection, which on duals gives the crossing parameter zero derivative (duals vs FD: 0.92 relative). One Newton step after the bisection carries dθ = −δz/z′ (implicit function theorem); in double it only polishes the root. After the fix: 1.2e-8.

| Check | Measured | Tolerance | Result |
| --- | --- | --- | --- |
| CPU: C++ symbolic tangents vs JS reference, all inputs, 4 metrics × 5–6 rays | ≤ 2.3e-14 | 1e-9 | pass |
| CPU: duals vs symbolic tangents (RK4) | ≤ 5.5e-15 | 1e-10 | pass |
| CPU: duals through RK45 (rtol 1e-9, Kerr a = 0.9, disk hit, 13 rejected steps) vs 4-point FD | 1.2e-8 | 1e-6 | pass |
| GPU fp64: symbolic vs JS, 21 rays | 4.7e-14 | 1e-9 | pass |
| GPU fp64: duals vs symbolic | 2.6e-14 | 1e-10 | pass |
| GPU fp64: d(shadow angle)/dR, R = 4–1000 M | 2.1e-15 | 1e-9 | pass |
| GPU fp64: ∂b_crit/∂a at b − b_crit = 1e-5 (four cases) | 1.06e-4; error ratio 1e-4 → 1e-5 ≥ 7.9 | 1e-3; ≥ 5 | pass |
| GPU fp64: d(sweep)/du vs exact integral, b = 6–100 M | 7.5e-9 | 1e-6 | pass |

**Speed** (RTX 3070, driver 617.42, NVRTC 13.3; Kerr a = 0.94, i = 60°, camera at 1000 M, 128 × 128 rays over ±15 M, disk on, RK4 step fraction 0.01; GPU at 16–30% background load; `docs/benchmarks/phase4-step3-tangents-3070.json`):

| | plain | dual P = 1 | dual P = 2 | dual P = 4 | symbolic P = 2 |
| --- | --- | --- | --- | --- | --- |
| fp32 | 4.3 ms (3.8 M rays/s) | 19 ms (4.4×) | 192 ms (44×) | 323 ms (75×) | 639 ms (148×) |
| fp64 | 324 ms (51 k rays/s) | 855 ms (2.6×) | 1,622 ms (5.0×) | 2,891 ms (8.9×) | 2,897 ms (9.0×) |

- **Decision (open question 2): duals are the production path**, 1.8–12× faster than the symbolic JVP. The symbolic tangents stay as the independent check, and are what the WGSL path needs.
- fp64 cost is close to the (1 + P)× expectation (5.0× at P = 2). fp32 is far from it: at P ≥ 2 the dual arrays live in local memory (stack 960 B at P = 1, 3,424 B at P = 2; 0 spills), and the plain fp32 kernel is unusually cheap. Lifting the fp32 128-register cap for tangent modules made them 2–4× faster (measured; now the default for those modules).
- NVRTC compile of a tangent module (both kernels): 9–49 s for Kerr.

**SBC budget estimate (amendment 4).** Assumptions, not measurements: 64 × 64 pixels × 4 stratified samples = 16,384 rays per gradient, P = 2 traced (a, i); NUTS with 500 warm-up + 500 draws at ~16 gradient evaluations per draw ≈ 16,000 gradients per dataset. From the measured dual P = 2 throughput: fp32 ≈ 0.19 s per gradient, ≈ 51 min per dataset, **≈ 7 days for 200 datasets** (fp64: ≈ 60 days). Too slow as it stands. Levers, to measure in steps 4–8: fewer steps per ray (most of the ~1,000 steps are spent between 1000 M and 50 M, where a larger step fraction may be accurate enough); fewer rays (supersample only near the ring); a fused tangent right-hand side for fp32; SBC on the Laplace approximation for the full 200 and NUTS on a subset; and amortised NPE (step 9), whose SBC is cheap.

**Full fp64 suite re-run** (2026-11-06, `raymarcher --validate`, uncommitted tree on 931c44e): all 8 checks pass, including the new `sensitivities`; every metric value of the seven existing checks is identical to the committed results, so the RK45 Newton step changed no reported number.

**Not done in step 3:** the WGSL tangent path (needed only for the in-browser fit, step 11) and the image kernel with tangent channels (it needs the intensity model, so it moves to step 4).

## Step 4 results (2026-11-06)

Code: `compiler/src/image-model.ts` (EmissionModel interface + `thinDisk`, `ImageModel` per-sample intensity with tangents, `stratifiedSamples`, `observe`), `compiler/src/dual.ts` (shared JS duals), `native/src/rm/emission.h` (`thin_disk_intensity`, templated), `render_samples_dual_kernel` / `render_samples_plain_kernel`, `raymarcher --image-gradients`, fixture `native/generated/fixtures/image-samples.json`.

**Forward model.** Model sky ξ in units of M at the camera's tangent plane (R = 1000 M; O(M/R) ≈ 0.1–0.2% from asymptotic impact parameters, a labelled choice). Observed image I_obs(X) = A θ_g² Σ_s w_s B(X − θ_g Rot(PA) ξ_s) I_M(ξ_s) over fixed stratified samples, B a unit Gaussian beam. θ_g, PA and A enter only through B, so their derivatives are exact and need no spatial derivatives of I_M; spin and inclination enter through I_M and its tangents. Emission (labelled choice): thin disk I = g⁴ F(r) τ(r), F = (1 − √(r_in/r))(r_in/r)³ (zero at r_in), C¹ taper τ = (1 − s²)² from 0.75 r_out to r_out; black sky.

| Check | Measured | Tolerance | Result |
| --- | --- | --- | --- |
| JS per-sample dI/d(a, i, u, v) vs 4-point FD, Kerr a = 0.3 / 0.94, R = 200 M | 9.3e-10 / 2.1e-10 (relative to the largest per input; 2 of 154 pairs skipped for a step-count change) | 1e-6 | pass |
| Observed image: ∂/∂θ_g, ∂/∂PA, ∂/∂A vs FD | 8.0e-11 | 1e-8 | pass |
| Flux bookkeeping Σ image = A θ_g² Σ w I_M | < 1e-6 | 1e-6 | pass |
| Intensity zero at r_in and r_out; taper C¹ | yes | — | pass |
| CPU: C++ duals vs JS image model (40 Kerr disk samples) | I 2.6e-15, dI 1.1e-14 | 1e-10 | pass |
| GPU fp64: duals vs JS image model | I 2.4e-15, dI 2.0e-14 | 1e-10 | pass (in `sensitivities`) |

**Measurement: total-flux gradient vs supersampled FD** (`validation/results/image-gradients.json`; Kerr, R = 1000 M, ±22 M, RK4 0.01, fp64; quadrature on 128² and 1024² samples, FD of the 1024² flux at h = 4e-3 and 2e-3):

| Scene | Parameter | Quadrature 1024² vs FD | from fate flips (edge) | from crossing-step changes | Quadrature 128² vs 1024² |
| --- | --- | --- | --- | --- | --- |
| a = 0.94, i = 60° | spin | +0.5% | −0.43% | +0.07% | 4% |
| a = 0.94, i = 60° | inclination | +64% | −68% | +4.2% | 2.8× |
| a = 0.5, i = 30° | spin | −1.0% | −1.0% | +1.5% | 10% |
| a = 0.5, i = 30° | inclination | −17% | +17% | +2.6% | 3.7× |

What this says:
1. **The edge term is not negligible.** For spin it is ~0.4–1% of the flux gradient; for inclination it dominates (17–68%), because the flux depends weakly on inclination while the n ≥ 1 images move across the critical curve. Step 5 is required, not optional.
2. **Crossing-step changes are a second discontinuity.** The disk crossing is located by linear interpolation inside an RK4 step, so the image jumps by O(h²) when the crossing moves to another step; FD sees this (0.07–4.2%), tangents do not. Fix in step 5: cubic Hermite crossing (uses k at both ends, O(h⁴) jumps), measured the same way.
3. **The quadrature is noisy near the ring.** Per-sample tangents there are 700–1,600× the median (the e^{γn} growth), so 128² samples misestimate the inclination gradient by 3–4× and the spin gradient by 4–10%. Step 5 needs a near-ring treatment (more samples near the critical curve, or the analytic ring handled separately), measured against sample count.

**Open question 1 answered (measured):** fp32 tangents are not good enough near the ring, and clipping is worse. fp32 total-gradient error: 4e-5 and 1.4e-3 (a = 0.94) but 8% and 140% (a = 0.5, i = 30°), all from the top 5% of samples by step count (per-sample error up to 3× the largest tangent; the median sample is fine at 2–4e-8). Clipping |dI| at the 99th / 99.9th percentile changes the gradient by 3–160%. So near-ring samples need fp64 (or a different treatment); fp32 is fine for the bulk.

## Step 5 results (2026-11-06): gate 1 passed

Code (all in `native/`):
- `RingFlow`, `assemble(..., flow)`, `add_edge_term`, `run_gate1` and `run_gate1_diag` in `src/validate.cpp`;
- `edge_bisect_kernel` and `curve_bisect_kernel` in `kernels/tracer.cu`;
- the cubic Hermite disk crossing (`CROSSING_HERMITE`) in `src/rm/geodesic.h`;
- the CLI flags `raymarcher --gate1` and `--gate1-diag`.

Result: `validation/results/image-gradient-gate.json`.

**Setup.**
- **Scene:** Kerr, camera at 1000 M, model sky ±22 M, thin disk g⁴Fτ, RK4 with step fraction 0.01 and the Hermite crossing, fp64. RTX 3070, driver 617.42, NVRTC 13.3.
- **Observation:** 64 × 64 pixels of 3 µas, θ_g = 3.8 µas/M, PA = 0.4, Gaussian beam of 20 and 7 µas FWHM.
- **Data:** the 2048²-sample image at (a + 0.04, i + 3°, 1.03 θ_g, PA + 0.1).
- **Loss:** ½ Σ (I − D)²/σ² with σ = 1% of the data peak (a test choice).
- **Scenes:** (a, i) = (0.94, 60°) and (0.5, 30°).

**The method.**
- **Samples:** 512² stratified samples with dual tangents along (a, i, u, v). Cells near a branch change, or in the top 3% of |dI|, are refined 8 × 8, giving 1.2–1.34 M samples.
- **Ring flow:** samples move with the critical curve (below).
- **Edge term:** a sum over row crossings of Δy (I_L − I_R) times the crossing's velocity relative to the moving samples, dx*/dθ + (dx*/dy) V_y − V_x. Crossings are found on a 2048 × 1024 grid by 48 bisections; dx*/dθ and dx*/dy come from bisection at ±1e-5.
- **Cost:** 288 s and 342 s per scene on the 3070, all fp64.

**The truth.**
- **Finite differences:** central differences of the loss of 2048²-sample images, on two independent jitter sets.
- **Spin and inclination:** Richardson extrapolation of h = 3.2e-2 and 1.6e-2, checked against the 1.6e-2 and 8e-3 pair.
- **θ_g and PA:** 5e-5 relative.
- **Standard error:** |t₁ − t₂|/2. The gate also requires it to be at most 0.3%.

| Scene | Parameter | Error, 20 µas | Error, 7 µas | Truth s.e. (20 / 7) | Plain estimator (no flow), 20 / 7 |
| --- | --- | --- | --- | --- | --- |
| a = 0.94, i = 60° | spin | 0.092% | 0.18% | 0.0007% / 0.006% | 1,950% / 141% |
| a = 0.94, i = 60° | inclination | 0.12% | 0.009% | 0.18% / 0.04% | 4,220% / 248% |
| a = 0.94, i = 60° | θ_g | 0.012% | 0.006% | ≤ 0.01% | same (exact) |
| a = 0.94, i = 60° | PA | 0.011% | 0.041% | ≤ 0.003% | same (exact) |
| a = 0.5, i = 30° | spin | 0.075% | 0.15% | 0.07% / 0.07% | 12.8% / 8.7% |
| a = 0.5, i = 30° | inclination | 0.23% | 0.23% | 0.13% / 0.09% | 3.4% / 1.9% |
| a = 0.5, i = 30° | θ_g | 0.031% | 0.089% | ≤ 0.008% | same (exact) |
| a = 0.5, i = 30° | PA | 0.048% | 0.082% | ≤ 0.004% | same (exact) |

All 16 are within the 1% tolerance, so **gate 1 passes**. The largest error is 0.23%, and the largest truth standard error is 0.18%. The truth's Richardson check moves it by at most 0.55%. Other numbers from the same run:
- **The unrefined 512² base with the flow** is within 0.43% everywhere, so the refinement is now a margin, not a necessity.
- **The edge term** is up to 2.5% of the gradient (spin, a = 0.5, 20 µas). Halving the edge rows changes the result by ≤ 0.2%.
- **The critical-curve velocity** at h = 1e-4 vs 1e-3 agrees to 3e-5 of its maximum, with 0 failed bisections out of 10 × 1440 per scene.

**How we got here (four runs and a diagnostic; logs are in the session scratchpad, numbers here).**
1. **Run 1** (256² base, fixed-sample quadrature plus the edge term): spin and inclination off by 0.9–5.7%; θ_g and PA fine.
2. **Run 2** (512² base) added diagnostics:
   - The error was in the Jacobian itself: "Jacobian with dense residuals" was about equal to the total error.
   - It was not in the edge resolution or the residuals.
   - Scene 2's inclination got *worse* with more samples: 3.7% at 256², 11.9% at 512².
3. **Diagnostic** (`--gate1-diag`): dual tangents on all 4.2 M dense samples, with per-sample FD at four step sizes.
   - **Per-sample derivatives are right:** 8e-7 to 2.4e-3 weighted disagreement with FD at h = 1e-5.
   - **Their sum is still 28% off** for spin and 6% for inclination at (0.5, 30°).
   - **All of the disagreement sits on the critical curve:** in radial bins at 4.5–5.0 M for (0.5, 30°), and at 3.0 M on the prograde side for (0.94, 60°).
   - **Cause:** near the curve the n-th subring has width ~e^(−γn), so dI/dθ at a fixed sky point grows like 1/(distance to the curve). Its integral converges but its square does not, so the sample sum has unbounded variance. More samples don't help, and can make it worse.
4. **Fix: the ring flow,** a change of variables of the image integral, the reparameterisation trick from differentiable rendering.
   - **Definition:** V_d(ξ) = (∂ρ_c/∂θ_d)(φ) · g(ρ − ρ_c(φ)) · e_ρ, about the curve's centroid, with g(x) = (1 − (x/1.5 M)²)².
   - **Measuring the curve:** ρ_c(φ) comes from bisection on capture along 1440 directions, on the tracer itself; ∂ρ_c/∂θ from central differences at 1e-4.
   - **Per-sample terms:** each sample contributes dI/dθ + V·∇I (from the u, v tangents), plus I ∇B·V and B I ∇·V.
   - **Why it works:** in moving coordinates the 1/distance growth becomes log(distance), whose square is integrable.
   - **Exactness:** any Lipschitz V gives the same gradient in exact arithmetic, so V changes only the variance.
   - **Run 3:** 15 of 16 passed. The one failure (spin at (0.5, 30°), 20 µas, 1.34%) had a truth whose FD spread was 0.9%.
5. **Run 4:** a stronger truth (larger h, two jitter sets, standard error required to be ≤ 0.3%) passes all 16.

**Labelled choices.**
- **Estimator choices** (they change only the variance): flow width W = 1.5 M, centre at the curve's centroid, 1440 directions with linear interpolation in φ, refinement rule.
- **Test choices:** σ = 1% of peak, data offsets, beam sizes and pixel grid.

**What this means for later steps.**
- **The plain fixed-sample gradient is unusable near the ring,** at any sample count we can afford. Every gradient-based step (6: MAP, 7: Laplace / NUTS, 8: SBC) must use the flow estimator.
- **The flow needs the critical curve and its velocity per θ:** 10 × 1440 bisections of 52 steps each. Their time is inside the 288–342 s per scene but was not measured on its own; time it in step 6 before deciding how often to recompute it. Options for step 7: reuse the curve across nearby θ (V only needs to be close, not exact), or use the analytic Kerr critical curve (Bardeen), whose O(M/R) mismatch only costs variance.
- **The SBC budget** in step 3 assumed 16,384 rays per gradient. The flow's base-only error (≤ 0.43% at 262,144 samples) is the number to re-measure at lower sample counts in step 6.

**Not done in step 5.**
- **Gate 1 is not in the `--validate` suite;** a full run takes ~80 min. A cheaper version for the suite, with one scene, one beam and a 1024² truth, is left for later.
- **No `--image-gradients` re-run** to show the Hermite crossing removed the crossing-step term. Gate 1 uses Hermite and passes, but the step-4 table still shows the linear crossing.
- **No WGSL path** (step 11).

## Step 6 results (2026-11-10): observation model; the Jacobian passes, the forward-model bias does not at thermal-only SNR

Code (all in `native/`):
- `src/obs.h` (header-only, CPU): linear observables, beam image, visibilities, EHT 2017 stations, Earth-rotation (u, v) tracks, thermal noise, station gains, minimal closure sets and their covariance, and the four losses with gradients and the Gauss–Newton matrix;
- `visibility_kernel` in `kernels/tracer.cu` (fp64, chunked launches);
- `method_sky` (gate 1's method, now shared) and `run_observables` in `src/validate.cpp`;
- unit tests in `tests/test_obs.h`;
- the CLI flag `raymarcher --observables`.

Result: `validation/results/observables.json`.

**The forward model is linear in the sky.** Every observable is y_k = Σ_s [c_sk K(X_s) + b_sk · ∇K(X_s)] over the method's samples, where X_s is the sample's sky position in µas and K the kernel. K is a Gaussian beam for images and exp(−2πi(uX + vY)) for visibilities. The columns are the value, the traced parameters (spin, inclination, with the ring flow's I ∇·V and the edge term) and the geometric ones (θ_g, PA, exact). So one pass gives the values and all four derivatives.

**Unit tests** (`raymarcher_tests`, 22,238 checks, 0 failed):

| Test | Result | Tolerance |
| --- | --- | --- |
| Julian date and GMST vs the Meeus examples | JD exact, GMST < 1 ms | JD 1e-9 d, GMST 1 ms |
| EHT 2017 station positions (ehtim array file) vs published site latitude, longitude, height | 0.0005°, 26 m | 0.05°, 200 m |
| (u, v, w) is a rotation of the baseline | < 1e-12 | 1e-12 |
| Transit elevation vs 90° − \|φ − δ\| | < 1e-10 | 1e-10 |
| Gaussian sky: visibilities vs the analytic transform | 4.2e-12 | 1e-6 |
| Traced column vs analytic (with and without a test flow) | 1.4e-11 | 1e-6 |
| θ_g and PA columns vs analytic | 6.1e-11, 2.2e-10 | 1e-6 |
| Beam image: traced column, flow vs fixed samples; θ_g and PA vs FD (9σ cut) | 6.3e-15; 3.1e-9, 6.7e-9 | 1e-8; 1e-6 |
| Edge term on a uniform disk vs the analytic 2πr J₀ term | 1.2e-15 | 1e-6 |
| Closure phases and log closure amplitudes invariant under random station gains | 1.2e-15 | 1e-10 |
| χ² of two different minimal closure sets | equal (250.904695, 213.210062) | 1e-8 relative |
| Closure counts vs the loop-space dimension, including incomplete scans | 341 ≤ 344, 275 = 275 | exact bound |
| Closure covariance vs Monte Carlo (SNR 100, 20,000 draws) | 2.0%, 2.5% | 4% |
| Loss gradients (all four products) along θ_g and PA vs FD | ≤ 2e-8 | 1e-5 |
| Gauss–Newton matrix vs the Hessian at zero residual (all four products) | ≤ 5.7e-10 | 1e-5 |

**Coverage** (all labelled modelling choices):
- **Stations:** EHT 2017 (ALMA, APEX, JCMT, LMT, PV, SMA, SMT, SPT), positions from the ehtim array file. SEFDs are illustrative (90–6000 Jy), not the 2017 values.
- **Source:** M87 at J2000, no precession or nutation.
- **Track:** an idealised 24 h on 2017 Apr 11, 10 min cadence, 300 s scans, elevation ≥ 10°, 228.1 GHz, 2 GHz bandwidth, η_Q = 0.88. The real 2017 schedule had gaps and fewer scans.
- **Result:** 837 visibilities in 98 scans, longest projected baseline 8.30 Gλ. SPT never sees M87 above 10°.
- **Closures:** minimal independent sets, chosen greedily by a rank test: 508 closure phases and 427 log closure amplitudes. Covariance: full, linearised at the data.
- **Test data:** 0.6 Jy total flux, PA convention east of north, visibilities with SNR < 3 dropped, no noise added.

**Engineering findings.**
- **Windows GPU watchdog:** the first visibility kernel ran one block per visibility over 836k samples. Each block looped for seconds, and Windows reset the GPU (process exit 4, nvlddmkm event 153). The kernel now accumulates over 65,536-sample chunks, one launch each. The TDR setting itself is unchanged.
- **Beam truncation:** a Gaussian beam cut at 5σ has a θ_g derivative term of 2e-4 relative from the moving cut. The tests use 9σ. Gate 1's 5σ cut is well below its 1% tolerance.
- **The SNR cut can remove baselines inside a scan,** so a 4-cycle can lose its first pairing. Closure sets now try all three pairings of each quadrangle.

**Data-domain gradients on the GPU.** Same scenes, method and truth as gate 1, with the visibility losses in place of the image loss. Run 2 checked every loss gradient against the 1% tolerance and failed 6 of 32 (log in the session scratchpad):

| Scene | Total error vs 2048² truth, worst over parameters | Failures |
| --- | --- | --- |
| a = 0.94, i = 60° | ≤ 0.34% for visibilities, amplitudes, log closure amplitudes; 1.2% for closure phases | closure phases d/dθ_g (1.2%) |
| a = 0.5, i = 30° | 0.4–6.3% | closure phases d/di (95%, truth −55 against loss gradients of 10³), d/dθ_g (6.3%); log closure amplitudes d/da (4.2%), d/di (2.5%), d/dθ_g (2.4%) |

**Why run 2 failed: forward-model error, not the gradient.**
- **θ_g and PA isolate it.** Their columns are exact, and on the 2048² samples they match FD to ≤ 5e-7. Yet the method's θ_g gradient is off by up to 6.3%, the same with or without the flow. So that error is the difference between two quadratures of the forward model: the method's 512² samples (plus refinement) vs 2048².
- **That difference is small in σ.** The method's visibilities are 0.03σ rms from the 2048² ones.
- **It shows up as a large relative error** when the residuals are near noise level or the derivative nearly cancels. Scene 2's losses are 250× smaller than scene 1's, with closure-phase residuals of 0.86σ rms. A 0.03σ model error is a few % of that.
- **The same separation was used in gate 1's run 2** ("Jacobian with dense residuals").

**Run 3 gates the two errors separately** (the total error is still reported, marked non-gating):
1. **Jacobian:** the method's derivative columns, with each 2048² jitter set's own values in the value column, against that set's FD truth. Normalised by the Cauchy–Schwarz bound √(2 L F_kk) on |∂L/∂θ_k|, so that a nearly cancelling derivative does not divide by ~0. Tolerance 1%; standard error over the two sets ≤ 0.3%.
2. **Forward model, as a posterior bias:** noiseless data equal to the 2048² sky at θ₀. The maximum of the method's loss is θ₀ − F⁻¹g, with F the full Gauss–Newton matrix; reported per parameter in posterior σ, √(F⁻¹)_kk. Tolerance 0.1σ: half the mean bias that gate 2's SBC with 200 datasets resolves at 3σ (3/√200 ≈ 0.21σ). The 2048² floor is reported alongside (set 2's values as the model against set 1's data).
These criteria were set after run 2 failed. Run 2's numbers stay in the JSON and above.

**Run 3** (2026-11-10): 116 gating metrics, 10 failed, all of them MAP-bias metrics. The non-gating total errors reproduce run 2.

**1. Jacobian: all 32 pass.**
- **Error:** worst 0.24% of √(2 L F_kk), for closure phases d/di at a = 0.94. Everything else is ≤ 0.21%.
- **Standard error:** ≤ 0.10%.
- **Relative to the truth:** ≤ 1.06%, except closure phases d/di at a = 0.5 (4.7%), where the truth is −55 against loss gradients of 10³.
- **Conclusion:** the gradient method (ring flow, edge term, linear observables, closure gradients) is right in the data domain.

**2. Forward-model MAP bias: 22 of 32 within 0.1σ, 10 not.**

| Scene | Loss | Parameter | Bias (σ) | 2048² floor (σ) |
| --- | --- | --- | --- | --- |
| a = 0.94, i = 60° | complex visibilities | spin | +0.30 | +0.40 |
| a = 0.94, i = 60° | complex visibilities | θ_g | +0.27 | +0.35 |
| a = 0.94, i = 60° | closure phases | inclination | −0.11 | −0.06 |
| a = 0.94, i = 60° | closure phases | PA | +0.12 | +0.04 |
| a = 0.5, i = 30° | complex visibilities | PA | +0.16 | +0.07 |
| a = 0.5, i = 30° | amplitudes | inclination | −0.14 | −0.05 |
| a = 0.5, i = 30° | closure phases | spin | +0.17 | +0.02 |
| a = 0.5, i = 30° | closure phases | inclination | −0.11 | −0.00 |
| a = 0.5, i = 30° | log closure amplitudes | spin | −0.21 | −0.04 |
| a = 0.5, i = 30° | log closure amplitudes | inclination | +0.11 | +0.03 |

The other 22 are within ±0.10σ; log closure amplitudes at a = 0.94 are within ±0.04σ.

**What this means.**
- **The test data are thermal-noise only,** with no systematic error budget, so the posteriors are far narrower than in EHT analyses. The bias in σ is F⁻¹Jᵀ Σ⁻¹ δV / σ_post, and σ_post ∝ σ_thermal, so it scales linearly with SNR when *every* σ is scaled. (A fractional budget f|D| does not scale every σ: see the bias sweep below, which shows this prediction was wrong for that noise model.)
- **For complex visibilities at a = 0.94 the test cannot resolve 0.1σ.** The 2048² reference against a second 2048² jitter set is itself 0.35–0.40σ apart. So the 4.2 M-sample quadrature is not accurate enough for that loss at this SNR either. Those two rows are inconclusive rather than failed.
- **Where the floor is small** (closures at a = 0.5: floor ≤ 0.04σ), the method's own bias of 0.11–0.21σ is real. It comes from the 512² + refinement quadrature, 0.03σ rms in the visibilities.
- **Step 7 wants far fewer samples per gradient,** which makes this worse. Jittered quadrature error falls like N^(−1/2) at best.
- **So the sample budget has to be set together with the noise model,** not from the gradient error alone.

**Timing** (RTX 3070, driver 617.42, NVRTC 13.3, fp64). The method sky takes 276–277 s per scene in run 2 and 327 s in run 3. The visibility kernel takes 305–330 ms (run 2) and 404–405 ms (run 3) for 0.84–0.95 M samples × 824–837 visibilities × 5 columns. Run 3 shared the GPU with background load, which wasn't measured. GPU vs CPU visibilities: ≤ 1.5e-14; obs.h beam image vs gate 1's assemble: ≤ 7.3e-14.

**Bias sweep with a systematic budget** (`raymarcher --observables-bias`, `validation/results/observables-bias.json`, 2026-11-10). Its gate fails.

*Setup:*
- **Noise:** σ² = σ_th² + (f|D|)², evaluated at the data, with f = 0, 1% and 2% (a modelling choice; f = 1% gates).
- **Methods:** base 128², 256² and 512² with refinement, two base jitter sets each.
- **Data and bias:** as run 3 (noiseless 2048² data at θ₀, full Gauss–Newton matrix).
- **Gate, fixed before the run:** at f = 1%, the 512² method on both jitter sets within 0.1σ, and the 2048² floor within 0.1σ.

*Result: 96 gating metrics, 21 failed, worst 0.36σ.* Worst |bias| over the four parameters, in posterior σ:

| Scene | Loss | 128² (sets 1 / 2) | 256² | 512² | 512², f = 1% | 2048² floor, f = 1% |
| --- | --- | --- | --- | --- | --- | --- |
| a = 0.94 | complex visibilities | 7.2 / 2.1 | 1.7 / 2.5 | 0.30 / 1.20 | 0.11 / 0.36 | 0.14 |
| a = 0.94 | amplitudes | 4.9 / 2.6 | 1.1 / 0.30 | 0.10 / 0.37 | 0.04 / 0.19 | 0.09 |
| a = 0.94 | closure phases | 0.66 / 1.7 | 0.67 / 1.15 | 0.12 / 0.09 | 0.07 / 0.06 | 0.03 |
| a = 0.94 | log closure amplitudes | 1.06 / 0.64 | 0.64 / 0.18 | 0.04 / 0.08 | 0.02 / 0.04 | 0.02 |
| a = 0.5 | complex visibilities | 5.8 / 2.1 | 0.98 / 0.79 | 0.16 / 0.39 | 0.05 / 0.29 | 0.05 |
| a = 0.5 | amplitudes | 3.4 / 1.8 | 1.07 / 0.68 | 0.14 / 0.17 | 0.13 / 0.15 | 0.06 |
| a = 0.5 | closure phases | 1.4 / 1.5 | 0.56 / 0.16 | 0.17 / 0.13 | 0.17 / 0.13 | 0.02 |
| a = 0.5 | log closure amplitudes | 1.07 / 1.09 | 0.46 / 0.53 | 0.21 / 0.15 | 0.21 / 0.14 | 0.04 |

Each pair is base jitter sets 1 / 2. The 128², 256² and 512² columns use f = 0.

*What it shows:*
- **The systematic budget helps where |D| is large and barely at all for closures.** Closures are carried by long baselines, where |D| is small and f|D| ≪ σ_th. At a = 0.5 the closure-phase posterior widths change by only 4–7% at f = 1%, and the closure biases stay at 0.13–0.21σ. My earlier prediction (a 3× wider noise model fixes every row) assumed every σ scales and was wrong for this noise model.
- **The bias is a random variable of the sample layout,** with a spread as large as its size. At 512², the two jitter sets give 0.30σ and 1.20σ (a = 0.94, complex visibilities, f = 0). One realisation per test cannot certify it.
- **It is coherent:**
  - rms per visibility is 0.025–0.08 thermal σ at 512², yet the parameter bias reaches 0.3–1.2σ, about 10× what an incoherent error of that size would give.
  - The quadrature error looks like a change of the ring's size, flux or position, which is what the parameters measure.
- **It falls roughly as N^(−0.65):** rms vs 2048² is 0.24–0.46σ at 128², 0.09–0.14σ at 256², and 0.025–0.08σ at 512².
- **The reference is not good enough either:** the 2048² floor exceeds 0.1σ for complex visibilities at a = 0.94 even at f = 1%.

**Cost per gradient** (RTX 3070, fp64; parts of the method; per scene, 2026-11-10; background GPU load not measured):

| Base | Samples | Total | Critical curve | Base render | Refinement | Edge term | Visibility kernel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128² | 0.16–0.18 M | 116–122 s | 38–44 s | 4 s | 23–25 s | 49–50 s | 36–39 ms |
| 256² | 0.41–0.47 M | 150–156 s | 38–44 s | 10–11 s | 50–59 s | 47–50 s | 99–109 ms |
| 512² | 1.20–1.34 M | 264–280 s | 38–42 s | 37–43 s | 132–156 s | 47–50 s | 310–335 ms |

- **Rays with 4 tangents run at about 6–7 thousand per second** (262,144 in 37–43 s; 0.95–1.10 M refined samples in 132–156 s). The camera is at 1000 M, the RK4 step fraction is 0.01 and everything is fp64.
- **The critical curve (10 × 1440 bisections of 52 traces) and the edge term (a 2048 × 1024 grid plus 5 bisection sets) cost about 90 s whatever the base.** About 20 s of the curve is the 1e-3 velocity check, which a production path can drop.
- **At 4.5 min per gradient,** NUTS with thousands of gradients per chain is not feasible. Making the forward model both much cheaper and much more accurate is the precondition for step 7.

**Labelled choices** (beyond the coverage above):
- **Test choices:** the 0.1σ bias tolerance, the 1% Jacobian tolerance on the Cauchy–Schwarz scale, the data offsets, SNR cut 3.
- **Modelling choice:** thermal noise only.

**Not done in step 6.**
- **The critical curve's cost** was not timed on its own. Moved to step 7, which needs a per-gradient cost breakdown anyway.
- **No sample-count sweep** of the bias. Step 7 needs it once the noise model is chosen.
- **No image-domain χ² on the GPU** beyond gate 1's. The obs.h beam image matches gate 1's assemble to 7.3e-14, so gate 1 stands for it.

## Step 7 progress (2026-11-10): tracer speed-ups, 5× per gradient

Step 7 needs gradients far cheaper than step 6's 4.5 min, so it starts with the tracer.

Code:
- `rm::TraceOptions` gains `far_radius`, `far_power`, `step_cap`, `escape_outgoing` (all off by default) and `rm::rk4_step` (with dh/dr for the symbolic tangents), in `src/rm/geodesic.h`, `src/rm/tangent.h` and `src/rm/frame.h`;
- `fast_scene_options` and `MethodConfig` (production tracer, no 1e-3 velocity check, narrow curve brackets) in `src/validate.cpp`;
- the CLI flags `--profile-rays`, `--tracer-speed` and `--method-speed`.

Results: `validation/results/tracer-speed.json`, `validation/results/method-speed.json`. Gate 1 and step 6 still use `scene_options`, so their results reproduce.

**Profile** (`--profile-rays`, 512² base, a = 0.94 / 0.5):
- **Steps:** 768 / 658 per ray on average. About 300 are spent between 1000 M and 50 M inbound, and escaped rays (58% / 37%) spend about 300 more outbound. Warp efficiency is 0.97 / 0.94.
- **Time:** plain fp64 4.2 / 3.7 s, plain fp32 0.21 / 0.06 s, fp64 with 4 tangents 54 / 44 s.

**Speed-ups:**
- **Early escape:** a ray moving outwards beyond 50 M is escaped. This is exact: the disk ends at 20 M, and escaped rays carry no light.
- **Step law:** the RK4 step is 0.015 r inside 10 M, then 0.015 r (r/10), capped at r/2.
- **Unit test:** duals vs the symbolic integrator with all of them active (Kerr fixture rays): 1.7e-14 (tolerance 1e-10).

**Tracer accuracy** (`--tracer-speed`, 512² base with tangents, fp64). The reference is step 0.005 without speed-ups (RK4 error ∝ h⁴). Gate, production setting only: visibilities ≤ 0.003 thermal σ (a tenth of the 512² method's quadrature error), spin and inclination columns ≤ 1e-4 relative rms.

| Setting | Time a = 0.94 / 0.5 | Steps per ray | Branch flips | Visibilities (thermal σ) | Worst column |
| --- | --- | --- | --- | --- | --- |
| current: 0.01 | 51.8 / 45.0 s | 768 / 658 | — | 1.5e-6 / 1.6e-7 | 5.7e-6 |
| 0.01, early escape | 41.3 / 34.8 s | 589 / 545 | 0 | unchanged | unchanged |
| 0.01, (r/20)¹, escape | 17.9 / 15.5 s | 260 / 224 | 0 | 1.5e-6 / 3.0e-7 | 5.7e-6 |
| **production: 0.015, (r/10)¹, cap r/2, escape** | **6.9 / 6.1 s (7.5×)** | **99 / 86** | **0** | **8.2e-6 / 2.0e-5** | **3.1e-5 (pass)** |
| 0.02, (r/10)¹, cap, escape | 5.1 / 4.5 s | 74 / 64 | 0 | 3.3e-5 / 1.1e-4 | 9.9e-5 (no margin) |
| 0.03, (r/10)¹, cap, escape | 3.5 / 3.1 s | 50 / 43 | 0 / 1 | 1.5e-4 / 3.8e-4 | 5.0e-4 (fails) |
| 0.02, (r/10)², cap, escape | 2.9 / 2.5 s | 41 / 35 | 18 / 15 | 1.1e-2 / 3.1e-2 | fails |

- **Where the limit comes from:** the near-hole step. The far-field laws alone leave the error at the current tracer's own level.
- **Settings tried along the way, also at the current tracer's error:** (r/20)^0.5 and (r/50)¹.
- **The step-0.02 sweep was gated on every setting,** so it reported failure for exploratory settings; the check now gates only production.

**The whole gradient** (`--method-speed`): method_sky on the same 512² base, slow (gate 1 / step 6) against fast (production tracer, no 1e-3 velocity check, perturbed curves bisected within ρ₀ ± 0.01 M, 43 halvings). Gate: visibilities ≤ 0.003 thermal σ, traced columns ≤ 1e-3, f = 1% MAP bias within 0.02σ of the slow method's. **Passed.**

| Scene | Slow | Fast | Visibilities | Columns | Largest MAP-bias change |
| --- | --- | --- | --- | --- | --- |
| a = 0.94, i = 60° | 354 s (curve 102, base 50, refinement 151, edge 52) | 64 s (13, 6, 31, 13) | 7.1e-4σ | 9.1e-5 | 0.003σ |
| a = 0.5, i = 30° | 320 s (42, 43, 180, 54) | 66 s (11, 6, 35, 14) | 2.1e-5σ | 1.9e-7 | < 0.001σ |

- **The speed-up is 5×,** about 4.9× after allowing for the background load. The slow scene-1 curve took 102 s, against 42 s in scene 2.
- **The critical curve moves by ≤ 1.2e-6 M** (reported; it only sets the flow, so it changes the variance, not the gradient).

**Where this leaves step 7.**
- **Time per gradient:** about 65 s at 512², of which refinement is 31–35 s (about 1 M samples with tangents at about 44k rays/s), edge 13–14 s, curve 11–13 s and base 6 s.
- **NUTS needs about 10⁴ gradients per posterior,** so about a week per posterior at this cost. Another 100× has to come from structure, not tuning.
- **Spin and inclination are the only traced parameters.** θ_g and PA are exact linear transforms of the samples, applied after the trace.

## Step 7 progress (2026-11-10): the (a, i) emulator, in progress, its gate not yet passed

Decision: tabulate the method in (a, i) and interpolate, with θ_g and PA applied exactly.

**Design** (`src/obs.h`: `KaiserBessel`, `FourierGrid`, `deconvolve`, `table_interp`, `Emulator`, `save_emulator` / `load_emulator`; GPU node builder `build_emulator` in `src/validate.cpp`).
- **Visibilities from a transform:** V = A θ_g² f(q) with q = θ_g UAS R(PA)ᵀu, where f is the sky's transform in M units.
- **The q table:** f is tabulated on a uniform q grid as in a type-2 NUFFT, the transform of the sky divided by ψ, the inverse transform of a Kaiser–Bessel kernel of W = 14 cells, 2× oversampled for the ±22 M sky. Off-grid q is then a 14 × 14 kernel sum. Sample weights transform as c′ = c/ψ − b·∇ψ/ψ², b′ = b/ψ.
- **Interpolation in (a, i):** bicubic Hermite from f, f_a, f_i (the method's ring-flow columns) and f_ai (central differences of the columns).
- **Its gradient is the exact derivative of the emulator,** so NUTS samples the emulator's own posterior consistently.

**Unit tests** (`raymarcher_tests`, 22,260 checks, 0 failed):

| Test | Result | Tolerance |
| --- | --- | --- |
| Table interpolation vs direct sums (random skies, W = 14): f, ∇_q f | 4.7e-14, 1.4e-13 | 1e-11 |
| Same at W = 10 | 2.6e-10, 1.1e-9 | 1e-8 |
| Emulator on an analytic Gaussian family: at a node; gradient vs FD of the emulator | 4.8e-12; 1.7e-9 | 1e-11; 1e-8 |
| Same, between nodes 0.1 apart | 4.7e-5 | 1e-2 (reported) |
| Fractional systematic budget: formula; loss gradients vs FD with f = 2% | exact; ≤ 8.4e-10 | 1e-14; 1e-5 |

**Interpolation probe** (`--emulator-probe`, 512² nodes, 1-D Hermite vs direct runs, f = 1%):
- **Inclination:** at 5°, 0.004–0.017σ, at about the 512² jitter noise (0.022–0.035σ).
- **Spin:**
  - at a = 0.5, spacing 0.08 gives 0.010σ;
  - at a = 0.94, spacing 0.04 gives 0.14σ and 0.08 gives 0.66σ. The ISCO and the critical curve move fast as a → 1.
- **Layout:** spin nodes go uniform in log(1 − a).

**Sample budget per node** (`--sample-budget`, two base jitter sets at the same point):

| Base (refinement) | Time per node | Visibilities, set 1 vs 2 | Worst MAP-bias difference |
| --- | --- | --- | --- |
| 512² (8 × 8) | 59–75 s | 0.019 / 0.033σ | 0.24 / 0.25σ |
| 1024² (4 × 4) | 67–89 s | 0.005 / 0.013σ | 0.08 / 0.19σ |
| 2048² (2 × 2) | 124–158 s | 0.002 / 0.005σ | 0.022 / 0.042σ |

The step-6 biases came from jitter noise: coherent, so a 0.03σ visibility error moves the maximum by 0.25σ. 2048² nodes bring it to about 0.03σ per set.

**Emulator check** (`--emulator-check`, `validation/results/emulator.json`):
- **Setup:** a 4 × 4 patch of nodes around each scene, spin 0.25 apart in log(1 − a), inclination 5°, 2048² refined 2 × 2. The test point is in the central cell.
- **Gate, set before the run:** visibilities ≤ 0.01σ and every MAP bias within 0.05σ of the direct method's.

| Patch | Emulator vs direct | Direct vs direct (jitter sets) | Worst MAP-bias difference | Result |
| --- | --- | --- | --- | --- |
| a = 0.94, i = 60° | 0.013σ | 0.002σ | 0.19σ (θ_g, complex visibilities) | fail |
| a = 0.5, i = 30° | 0.013σ | 0.003σ | 0.067σ | fail |

- **What fails now is the interpolation,** about 5× the jitter noise. The inclination column carries more of it (4.3e-3 / 2.2e-3 relative, against 1.8e-3 / 1.1e-3 for spin).
- **Run 1** (3 × 3 patch at 512², test cell on the patch edge) failed at the 512² jitter noise. Its 0.05σ bar was stricter than the direct method against itself.
- **Evaluation:** 41–49 ms for about 800 visibilities on one CPU thread, against 65 s per direct gradient.

**Node spacing** (`--emulator-spacing`, 2026-11-11): the a = 0.94 patch rebuilt with one direction halved, against the run-2 direct run at a = 0.9369, i = 61°.

| Layout | Emulator vs direct | Worst MAP-bias difference |
| --- | --- | --- |
| 5°, 0.25 (run 2) | 0.013σ | 0.19σ |
| 2.5° in inclination, 0.25 in spin | 0.0035σ | 0.047σ |
| 5°, 0.125 in spin | 0.0074σ | 0.124σ |

- Inclination carries most of the error.
- **Caveat:** in both rebuilt layouts the test point sits a tenth of a cell from a node in the halved direction, so this run does not measure that direction's mid-cell error.

**Mid-cell check** (`--emulator-midcell`, the saved 2.5° emulator, each point with its own noiseless data and direct run):

| Test point (cell fraction in spin, inclination) | Emulator vs direct | Worst MAP-bias difference | Gate |
| --- | --- | --- | --- |
| a = 0.94, i = 60° (0.5, 0.5) | 0.0108σ | 0.130σ | fail |
| a = 0.9369, i = 60° (0.7, 0.5) | 0.0076σ | 0.093σ | fail |
| a = 0.9436, i = 59.375° (0.25, 0.25) | 0.0121σ | 0.145σ | fail |

- **Halving the inclination spacing barely helps mid-cell:** 0.011σ at 2.5° against 0.013σ at 5°. Cubic Hermite error from smooth data would fall about 16×.
- **Hypotheses:**
  - the method is not smooth in i at the 0.01σ level (discrete choices such as refined cells or curve brackets switching as the ring moves);
  - or its inclination column is not the derivative of its values.
  The near-node agreement fits both: there the emulator and the direct run share the node's discretisation.
**Inclination scan** (`--emulator-scan`): 13 direct runs at a = 0.94, i = 58.5°–61.5° in 0.25° steps, with the cell [58.75°, 61.25°]. Both hypotheses are ruled out for inclination:
- **Smoothness:** a quartic least-squares fit leaves 0.0003–0.0032σ per run.
- **The inclination column vs central differences,** weighted h/8 over the cell: 0.0004–0.0035σ.
- **Interpolating from the end nodes, worst point in the cell:**
  - Hermite from the traced columns: 0.0033σ (0.0029σ at the centre);
  - Hermite from central differences: 0.0047σ;
  - linear: 0.057σ.
- **Each direct run vs its own "noiseless" 2048² data:** 0.002–0.010σ, jagged from run to run while the values are smooth to 0.001σ. The jitter is in the reference data (a plain stratified render, unrefined at the critical curve), not in the method.
  - Bias differences (emulator minus direct) with the same data are, to first order, independent of it.
  - The step-6 "MAP bias vs truth" numbers carry this data noise; to be revisited with a refined reference.
- **So the 0.011σ mid-cell floor comes from the spin direction or the cross derivative f_ai.**

**Axes check** (`--emulator-axes`, the saved 2.5° emulator where the cross term has zero weight):

| Point | Interpolated | Emulator vs direct | Worst MAP-bias difference |
| --- | --- | --- | --- |
| a = 0.9471 (spin node), i = 60° | inclination only | 0.0044σ | 0.057σ |
| a = 0.94, i = 58.75° (inclination node) | spin only | 0.0109σ | 0.129σ |
| a = 0.94, i = 61.25° (inclination node) | spin only | 0.0022σ | 0.023σ |

- **Spin interpolation across one spin cell is 5× worse on the 58.75° row than on the 61.25° row.** Every failing point so far lies nearer 58.75°.
- My guess from this (a bad node or spin column on that row) was wrong; see the spin scan.

**Spin scan** (`--emulator-scan-spin`, 2026-11-23): 13 direct runs every 0.025 in log(1 − a) at i = 58.75°, across the saved emulator's spin cell (a = 0.947 to 0.932). The first attempt died with exit code 4 (probably a GPU watchdog reset), and its output went with a temp-folder cleanup; the rerun completed.
- **The columns are right:** the spin column vs central differences, weighted h/8, gives 0.0005–0.0035σ. Hermite from the columns and Hermite from central differences agree at every interior point, within 0.0005σ.
- **The end-node Hermite reproduces the emulator's error:** 0.0095σ at the cell centre, against the emulator's 0.0109σ there. Across the cell: 0.0013, 0.0008, 0.0021, 0.0071, 0.0095, 0.0041, 0.0092, 0.0062, 0.0019σ at t = 0.1 … 0.9.
  - Linear interpolation gives 0.18σ at the centre, against 0.057σ in inclination.
  - Spin is about 3× harder than inclination at these spacings, in both linear and Hermite error.
- **The direct runs carry point-to-point noise of a few thousandths of σ:**
  - The interior errors are jagged (0.0095 at t = 0.5, 0.0041 at 0.6, 0.0092 at 0.7) rather than smooth in t.
  - A quartic fit leaves 0.0002–0.0037σ.
  - With one base jitter set, the ring moves relative to fixed sample positions as spin changes, so the jitter error decorrelates between runs.
  - A single direct run is therefore not a clean reference for a 0.01σ gate.
- **The 61.25° row's 0.0022σ was one point,** with no scan behind it. The difference between the rows is not established.

**What this means.**
- At a = 0.94, spin 0.25 in log(1 − a) leaves about 0.005–0.01σ of smooth interpolation error. Halving it should cut that part about 16×, if the h⁴ scaling holds (to be measured, not assumed).
- The gate's reference has to average out the direct method's noise, for example two or more base jitter sets per test point. Otherwise the gate measures the reference's noise as much as the emulator's error.

**Verification patch** (`--emulator-verify`, 2026-11-24):
- **Setup:**
  - 4 × 4 nodes around a = 0.94, i = 60°: spin 0.125 apart in log(1 − a), inclination 2.5°, 2048² refined 2 × 2, base seed 202. Built in 2260 s (141 s per node); saved to `native/build/diag/emulator-verify-125-25.bin`.
  - Three points in the central cell, each with its own noiseless data.
  - The reference is the mean of two direct runs (base seeds 202 and 505).
  - Gate unchanged: visibilities ≤ 0.01σ, every MAP bias within 0.05σ of the reference's.

| Test point (cell fraction in spin, inclination) | Emulator vs reference | Set 1 vs set 2 | Worst MAP-bias difference | Set 1 vs set 2, bias | Gate |
| --- | --- | --- | --- | --- | --- |
| a = 0.94, i = 60° (0.5, 0.5) | 0.0019σ | 0.0015σ | 0.024σ | 0.018σ | pass |
| a = 0.9381, i = 59.375° (0.75, 0.25) | 0.0011σ | 0.0023σ | 0.014σ | 0.031σ | pass |
| a = 0.9419, i = 60.625° (0.25, 0.75) | 0.0006σ | 0.0016σ | 0.005σ | 0.016σ | pass |

- **The emulator's error is now at or below the direct method's own jitter spread.** At the cell centre it fell from 0.0108σ (spin 0.25) to 0.0019σ. That is 5.7× or more, but the noise floor stops it from being measured further, so the h⁴ scaling is neither confirmed nor refuted.
- **Not yet shown:**
  - other patches, in particular a = 0.5, i = 30°, which failed run 2 at 0.013σ (and spins nearer 1, which are harder);
  - the full `--emulator-check` at this spacing.

**Second verification patch** (`--emulator-verify-low`, a = 0.5, i = 30°, same spacing and gate; 2363 s, 148 s per node):

| Test point | Emulator vs reference | Set 1 vs set 2 | Worst MAP-bias difference | Set 1 vs set 2, bias | Gate |
| --- | --- | --- | --- | --- | --- |
| a = 0.5, i = 30° (0.5, 0.5) | 0.0016σ | 0.0035σ | 0.012σ | 0.030σ | pass |
| a = 0.4841, i = 29.375° (0.75, 0.25) | 0.0030σ | 0.0056σ | 0.016σ | 0.035σ | pass |
| a = 0.5154, i = 30.625° (0.25, 0.75) | 0.0014σ | 0.0017σ | 0.021σ | 0.021σ | pass |

- Both patches that failed run 2 now pass. The emulator is within the direct method's own jitter spread.
- **Untested:** spins nearer 1 (a > 0.95), where the critical curve and the ISCO move fastest; low inclinations; patch edges.

**Full table cost** at 141–148 s per node:
- Spin runs from a = 0.01 to 0.99 at 0.125 in log(1 − a): 38 nodes, plus one padding node at each end for central cross derivatives, so 40.
- The range is a modelling choice not yet fixed in this plan. a = 0 is excluded because of the ISCO kink.

| Inclination range (2.5°) | Nodes | GPU time |
| --- | --- | --- |
| 10–60° (21 + 2 padding) | 920 | about 37 h |
| 0–90° (37 + 2 padding) | 1560 | about 63 h |

The earlier 39 h / 14 h estimates assumed a smaller node count and are superseded.

**Resumable builds** (`obs::save_emulator_node` / `load_emulator_node`; `build_emulator(..., cache_dir)`):
- **How it works:** each node's F, FA and FI tables are written to their own file as soon as they are computed. On a restart, a node is read back only if its header matches exactly (grid, node coordinates, base samples, refinement, seed). Writes go to `.tmp` and are then renamed.
- **Unit test** `obs_emulator_node_cache`:
  - files round-trip bit for bit;
  - a file is refused, with the tables left untouched, when it is missing, truncated, for another node, or built with other parameters;
  - no temporary file is left behind.
- 22,269 checks, 0 failed.

**Third verification patch** (`--emulator-verify-high`, a = 0.98, i = 20°, same spacing and gate; 2154 s, 135 s per node, all 16 nodes written to the cache):

| Test point | Emulator vs reference | Set 1 vs set 2 | Worst MAP-bias difference | Set 1 vs set 2, bias | Gate |
| --- | --- | --- | --- | --- | --- |
| a = 0.98, i = 20° (0.5, 0.5) | 0.0008σ | 0.0016σ | 0.010σ | 0.022σ | pass |
| a = 0.9794, i = 19.375° (0.75, 0.25) | 0.0006σ | 0.0013σ | 0.007σ | 0.017σ | pass |
| a = 0.9806, i = 20.625° (0.25, 0.75) | 0.0009σ | 0.0015σ | 0.014σ | 0.018σ | pass |

- **The emulator agrees with set 1 to 0.0001–0.0004σ,** much closer than set 1 to set 2. Its nodes use the same base jitter set (seed 202), so near this patch their jitter errors are correlated with set 1's. The comparison with the mean of the two sets is the fair one.
- **Spacing 0.125 in log(1 − a) by 2.5° now passes at a = 0.5, 0.94 and 0.98,** at moderate to high inclination (30°, 60°, 20°).
- **Still untested:**
  - a > 0.98;
  - inclinations below 20° or above 60°;
  - cells at the table's edges, where f_ai is one-sided.
**Full table** (`--emulator-build`, started 2026-11-24, range chosen by the user):
- **Inclination:** 10–60° at 2.5°, plus padding nodes at 7.5° and 62.5° (23 nodes).
- **Spin:** a = 0.01 to 0.9924, uniform at 0.125 in log(1 − a) (40 nodes; a = 0.9915 and 0.9924 are past 0.99, the last for padding). There is no padding below a = 0.01, because it would cross a = 0, where dr_ISCO/da is not finite. So the lowest spin cell (a = 0.01–0.13) has one-sided cross derivatives at its lower edge.
- **Size:** 920 nodes at 2048² refined 2 × 2, base seed 202. About 37 GPU-hours at 135–148 s per node; about 280 MB of tables.
- **Modelling choice, labelled:** the inclination range truncates the isotropic prior to 10–60°. This is stated wherever posteriors are shown.
- **Untested at this spacing:**
  - low spin, where 0.125 in log(1 − a) is Δa ≈ 0.12 near a = 0, against Δa ≈ 0.06 at the verified a = 0.5;
  - a > 0.98;
  - i < 20° or > 60°;
  - the table's edge cells.

  These are checked on the finished table with direct runs at random points.
- **Running:**
  - `native/build/diag/run-table-build.ps1` restarts the build after a crash (up to 30 attempts), and each node is cached as it finishes.
  - It runs a private copy of the executable, so the project can be rebuilt meanwhile.
  - Log: `native/build/diag/table-build.log`. Output: `native/build/diag/emulator-table-125-25.bin`.
  - The first start (15:35) listed the spin nodes in decreasing order, which `Emulator` does not allow. I stopped it after one node; the build now checks the order. Restarted at 15:38.
  - The first node took 155 s. 12 nodes were done by 16:10, at 153–165 s each. 920 nodes take about 41 h: done around 2026-11-26 08:30 if the GPU is otherwise idle.
  - **Interrupted at 19:18 after 79 nodes** (134–325 s each, 167 s on average). The Windows System log shows, at 19:18:17–22:
    - a user logoff;
    - a user-mode process calling SetSuspendState;
    - a sleep and resume;
    - an nvlddmkm event 153 (GPU reset).
    A logoff ends every process in the session, so the launcher died with the build; it can survive a crash but not a logoff. Found at 22:27 and restarted from the cache (79 nodes).
  - The remaining 841 nodes take about 39 h: done around 2026-11-26 14:00 if not interrupted.
  - **Interrupted again at 2026-11-25 02:59 after 186 nodes**, with the same sequence: an nvlddmkm 153 at 02:59:44, then a logoff and SetSuspendState at 02:59:51, then sleep. The PC woke at 17:30. Found at 20:51 and restarted from the cache, so the build lost about 18 h.
    - Event 187 names winlogon.exe as the caller each time, and the same logoff-plus-sleep happened at 2026-11-24 02:05 as well, before the build started.
    - The GPU reset came 3–7 s before the last two, but not before the first (and the reset at 2026-11-24 15:37 had no logoff after it), so the reset is not shown to be the cause.
    - **Cause:** the user signed out and put the PC to sleep (confirmed 2026-11-25). No fault in the build or the system. Long runs need the PC left on and signed in.
    - 734 nodes remain at about 160 s each: about 33 h, done around 2026-11-27 05:30 if not interrupted.
  - **Surviving a logoff** would need the build to run outside the user session, for example as a scheduled task. That is a system setting, so it is the user's call.

## Step 7 progress (2026-11-24): the Python side, in progress

Written while the table builds. Everything is tested on the a = 0.94, i = 60° verification patch, so nothing waits on the full table.

**C API** (`native/src/infer_capi.cpp` → `raymarcher_infer.dll`, CMake target `raymarcher_infer`):
- **What it does:** CPU only, no CUDA. It loads a saved emulator, evaluates visibilities with their 4 Jacobian columns, builds a synthetic EHT 2017 M87 problem, and returns the loss, gradient and Gauss–Newton Fisher for any of the four data products.
- **Errors:** no exception crosses the C boundary. Errors come back as a status plus `rm_last_error`, and the API is versioned (`rm_api_version`).
- **Build:** /W4, no warnings.

**Python package** (`inference/raymarcher_infer`):
- `_lib.py`: ctypes binding, checking the API version.
- `core.py`: `Emulator` and `Problem` (numpy views; noise, data replacement, loss).
- `torch_bridge.py`: `nll(theta, problem)` as a `torch.autograd.Function`.
- `fit.py`: the prior, multi-start L-BFGS-B MAP fits and the Laplace approximation.

**Modelling choices, labelled:**
- **Prior:**
  - a uniform over the table's range;
  - i isotropic (∝ sin i), truncated to the table's range;
  - θ_g uniform on 1.5–6 µas/M, the q grid covering ≤ 6;
  - PA uniform on the circle.
- **The total flux is known** (0.6 Jy). Until 2026-11-27 (C API version 1) the code fixed the flux scale A at its value at the truth instead, which leaked the truth's spin into the fit; version 2 holds the total flux fixed at every θ. See "Step 8 progress (2026-11-27)".
- **The synthetic data are the emulator's own output** at the truth: this tests the inference stack, not the forward model.
- **Laplace** uses the Gauss–Newton Fisher plus the prior's Hessian, and ignores the prior's truncation.

**PA degeneracy (found by the tests):**
- Visibility amplitudes and log closure amplitudes are unchanged by a 180° rotation of a real sky (|V(−u)| = |V(u)|). So for them PA and PA + π fit exactly equally, and the posterior has two exact modes.
- Complex visibilities and closure phases identify PA mod 2π.
- `pa_period(product)` gives the identifiable period, and MAP results wrap PA to it. A test checks the degeneracy: the loss is unchanged to 1e-9 relative for amplitude products, and complex visibilities tell the two modes apart.

**pytest** (`inference/tests`, 28 tests in all: 25 fast in 30 s, 3 slow in about 14 min; all pass). `test_infer.py`:

| Check | Result | Tolerance |
| --- | --- | --- |
| Loss and gradient at the truth, noiseless (4 products) | 0, 0 | ≤ 1e-20, ≤ 1e-12 |
| Gradient vs central differences off the truth | 9.6e-11 … 3.9e-8 relative | 1e-5 |
| Gauss–Newton Fisher vs FD Hessian at zero residual (whitened) | 1.4e-10 … 1.9e-10 | 1e-4 |
| Fisher symmetric, positive definite | yes | — |
| torch bridge: value and gradient vs the C API; chain rule | bit-identical; 3 × g | exact; 1e-15 |
| Outside the table | L = +inf, gradient NaN | — |
| Noise: reproducible by seed; standard normal (mean, variance) | yes; within band | 4/√n; χ² 1e-4 band |
| MAP from noiseless data (4 starts from the prior, 4 products) | ≤ 0.0032 posterior sd from the truth | 0.01 |
| Laplace sd vs the scatter of 40 noisy MAP fits (complex visibilities) | mean z −0.009 … 0.17; var z 1.02–1.38 | mean 4/√40 = 0.63; var 0.37–2.07 (χ², 39 dof, 1e-4) |

- **Speed:** one loss and gradient takes 50 ms (complex visibilities) to 100 ms (closures) on one CPU thread. A MAP fit from 4 starts takes 94–149 evaluations.
- **The Laplace coverage band is wide at n = 40.** Variances of 1.37–1.38 for spin and θ_g are inside it, but this is no evidence that the sd is accurate to better than about 40%. SBC (gate 2) is the real test.

**Samplers** (`inference/raymarcher_infer/sample.py`):
- **NUTS:** Pyro, with a full (dense) mass matrix adapted in warm-up.
  - **Coordinates:** unconstrained z, with a, i and θ_g through a scaled logistic map onto their prior intervals (with its log-Jacobian) and PA unchanged. Draws are wrapped to `pa_period`.
  - **Whitening (needed):**
    - The posterior widths differ by orders of magnitude in z: about 0.035 for spin against 0.0025 for θ_g and 0.00025 for PA. NUTS starting from an identity mass matrix ran at up to 256 leapfrog steps per draw: no result after 10 min for 350 iterations.
    - NUTS therefore runs in w with z = z_MAP + L w, where L Lᵀ is the Laplace covariance mapped to z, and the posterior in w is near N(0, I).
    - After this change, 2 × 350 iterations took 174 s at about 6 gradients per iteration.
  - **Chains** run one after another in this process: the C library handles are not shared across processes.
- **emcee:** the affine-invariant ensemble, no gradients, with walkers started from the Laplace Gaussian. Its seed goes through `random_state`, because emcee 3.1.6 takes no `seed` argument.
- **Diagnostics:** split R-hat (BDA3) and ESS (Geyer's initial positive sequence on the chain-averaged autocorrelation).

**Sampler tests** (`inference/tests/test_samplers.py`):

| Check | Result | Tolerance |
| --- | --- | --- |
| Transform round trip; Jacobian and log-Jacobian vs FD | exact; ≤ 1e-8, ≤ 1e-6 | as stated |
| Potential gradient vs central differences | 2.8e-8 per posterior sd | 1e-5 |
| iid normal, 4 × 10,000: R-hat; ESS / draws | 1.000; 0.97–1.00 | 0.01; 15% |
| AR(1), φ = 0.8: ESS | 9,007, against 8,889 expected | 15% |
| Chains offset from each other: R-hat | > 1.5 | > 1.5 |
| NUTS, 2 × (200 warm-up + 400), noisy complex visibilities | 271 s, 6,830 gradients, 0 divergences; R-hat 0.998–1.000; ESS 530–836; mean − MAP ≤ 0.045 sd; sd / Laplace 0.966–0.982 | 0 divergences; R-hat < 1.01; ESS ≥ 300; mean within 0.25 sd; sd within 15% |

- **emcee,** 16 walkers × 700 steps (200 burn-in), same posterior:
  - 445 s, 11,216 evaluations;
  - mean − MAP −0.061 … 0.016 sd, sd / Laplace 0.973–0.999, ESS 231–260;
  - pass (tolerances: mean within 0.3 sd, sd within 20%, ESS ≥ 200).
  - Split R-hat across walkers is 1.06–1.09 and is not gated. Ensemble walkers are not independent chains, and 500 steps are only about 10 autocorrelation times. The cross-check rests on the mean, the sd and the ESS.
- **Iid ESS tolerance:** the first version used 4 × 2,000 draws and failed on one parameter (ESS 0.74 of the draws). Geyer's rule also sums the first run of positive noise autocorrelations, of about 1/√(cn) each. Longer chains keep that inside the tolerance; the estimator is unchanged.
- **At this SNR the posterior is close to Gaussian,** so NUTS and Laplace agree. The samplers' value shows where they do not: low SNR, closure-only data and the PA modes.

**Amplitude products and the cut of the PA circle (2026-11-25):**
- Draws are reported with PA wrapped to its period, (−π/2, π/2] for the amplitude products. A mode near the cut splits across it, which ruins the mean, sd, R-hat and ESS.
  - `Samples` now carries the period. `Samples.centred(pa_ref)` maps PA to pa_ref plus its offset wrapped to the period, so there is no cut inside the posterior. For the amplitude products it also folds the two exact modes PA and PA + π into one. Diagnostics are computed on centred draws, with pa_ref the MAP's PA.
- **The log-Jacobian is now computed stably** (log-sigmoid through `logaddexp`). The amplitude test raised a divide-by-zero warning: a NUTS proposal far out in z rounded the sigmoid to 1. That step was rejected anyway, but the potential is now finite for any z.

| Check | Result | Tolerance |
| --- | --- | --- |
| Synthetic draws on the cut (sd 0.01, period π): sd wrapped / centred | > 1 / 0.0100; R-hat < 1.01 | centred sd within 0.001 |
| Log-Jacobian at z = ±40, 800 | finite, equal to the asymptote | 1e-9 relative |
| NUTS, 2 × (200 + 400), noisy amplitudes, truth PA = π/2 (on the cut) | 400 s, 6,628 gradients, 0 divergences; 23% of wrapped draws on the smaller side of the cut; R-hat 0.998–0.999; ESS 596–828; mean − MAP ≤ 0.031 sd; sd / Laplace 0.949–1.006 | 0 divergences; ≥ 5% on each side (the test exercises the cut); R-hat < 1.01; ESS ≥ 300; mean within 0.25 sd; sd within 15% |

- The complex-visibility NUTS and emcee tests, rerun on centred draws, give the same numbers as before (NUTS 399 s here against 271 s, because two SBC runs shared the CPU).
- pytest: 31 fast tests (51 s, run with RuntimeWarning as an error) and the 3 slow sampler tests (24 min) pass. The fourth slow test, in `test_infer.py`, was not rerun; its code is unchanged.

**Next on the Python side:** the full table instead of the patch.

## Step 8 progress (2026-11-24): SBC machinery and a dry run on the patch

**SBC** (`inference/raymarcher_infer/sbc.py`, Talts et al. 2018): the rank of the truth among L posterior draws, per parameter. PA's rank is taken on its offset from the draws' circular mean, wrapped to `pa_period`.

**Bands, fixed before any run:**
- **Ranks:** χ² of 10 equal bins against uniform. Pass if p ≥ 0.01 / k per parameter.
- **Coverage of the central 68% and 95% intervals:** pass if inside the two-sided binomial band, with tail 0.01 / (2 k m) at each end.
- **Family-wise error:** k = 4 parameters and m = 2 levels, Bonferroni. A calibrated posterior fails the whole report with probability ≤ 2%. Without the correction, 12 tests at 1% each would fail a calibrated posterior about 11% of the time.
- **Coverage is defined on ranks** (`rank_interval`): covered when the rank lies in the central level · (L + 1) of the L + 1 positions, which is exact under calibration. L = 199 gives (32, 167) for 68% and (5, 194) for 95%.
  - The first version read the intervals off the draws by quantile. With L = 99 that covers about 93.5% for a nominal 95%. It failed the calibrated test model at 0.924–0.937.

**Unit tests** (`inference/tests/test_sbc.py`, model with an exact posterior, 1,000 datasets):
- A calibrated posterior passes: rank p 0.10–0.96; coverage 0.674–0.696 (68%) and 0.948–0.955 (95%).
- An sd 0.7× too small fails, with 68% coverage below 0.6.
- A mean shifted by 0.3 fails the rank test.
- The circular offset handles the ±π cut.

**Dry run** (`inference/scripts/sbc_laplace.py`, the a = 0.94, i = 60° patch):
- **Per dataset:**
  1. θ* from the prior over the patch's range;
  2. emulator data at θ* plus noise, with the seed recorded;
  3. multi-start L-BFGS from prior draws, never from θ*;
  4. the Laplace approximation, with 199 draws truncated to the prior;
  5. ranks.
- **Labelled limitations:**
  - the data come from the emulator, so this calibrates the inference, not the forward model;
  - σ and the SNR cut are evaluated at the noiseless data at θ*, so the likelihood omits σ's dependence on θ (second order at a 1% budget);
  - the patch prior is narrow.
- **Run 1, complex visibilities, 4 full starts: fails** (`validation/results/sbc-laplace-patch-visibility-run1.json`, 1,460 s).
  - 95% coverage was 0.875–0.89, against a band of about 0.91–0.98. The rank histograms are U-shaped.
  - **Cause:** in 14 of 200 datasets (7%) every start stuck in a wrong mode. Each stuck fit is 70–160° off in PA, mostly with θ_g 1–2.6 µas/M too small, at large true θ_g (3.5–6).
    - The fit quality, z = (MAP value − (n_data − 4)/2) / √((n_data − 4)/2), is 23,000–67,000 for those fits.
    - Their truths rank at 0 or 199.
  - **Without them** (shown for diagnosis only, not as a pass):
    - 95% coverage is 0.941–0.957 and 68% coverage 0.634–0.688;
    - the good fits' z has mean 0.02 and sd 0.95.

    So the Laplace widths look calibrated, and the failure is the optimiser's.
- **Fix: screened multi-start** (`map_fit`, now the default). 16 starts from the prior each run 15 L-BFGS iterations, and the best 3 run to convergence.
  - On the 14 stuck datasets (`inference/scripts/refit_failed.py`): all reach z between −1.7 and 0.9.
  - Cost: 375–555 evaluations per fit (median 450), against about 200 before.
- **Run 2,** with the screened search: complex visibilities and closure phases, 200 datasets each.
  - **Complex visibilities: PASS** (`validation/results/sbc-laplace-patch-visibility.json`, 4,324 s on one CPU thread, Windows 11; code at 3d64da9 plus the uncommitted screened `map_fit`).

    | parameter | rank χ² p (pass > 0.0025) | 68% coverage (band 0.57–0.785) | 95% coverage (band 0.895–0.99) |
    |---|---|---|---|
    | spin | 0.290 | 0.650 | 0.945 |
    | inclination | 0.534 | 0.690 | 0.960 |
    | θ_g | 0.283 | 0.635 | 0.945 |
    | PA | 0.141 | 0.645 | 0.950 |

    - Fit quality: z from −2.22 to 2.39 (median 0.08), none above 3, so no stuck fits. Evaluations per fit: median 457, max 612.
    - 68% coverage sits a little below 0.68 for three parameters (0.635–0.650), inside the band. Watch for it on the full table, where the prior is wider and the Laplace approximation is tested harder.
  - **Closure phases: PASS** (`validation/results/sbc-laplace-patch-closure-phase.json`, 5,517 s on one CPU thread, Windows 11; same code).

    | parameter | rank χ² p (pass > 0.0025) | 68% coverage (band 0.57–0.785) | 95% coverage (band 0.895–0.99) |
    |---|---|---|---|
    | spin | 0.384 | 0.710 | 0.935 |
    | inclination | 0.946 | 0.695 | 0.945 |
    | θ_g | 0.109 | 0.640 | 0.960 |
    | PA | 0.637 | 0.705 | 0.965 |

    - Fit quality: z from −2.39 to 3.07 (median 0.04). One fit is above 3 and none above 5. Half a χ² is skewed to the right, so one z near 3 in 200 is not a sign of a stuck fit. Evaluations per fit: median 461, max 635.
    - θ_g at 68% is again a little low (0.640, against 0.635 for complex visibilities), inside the band both times. A watch item for the full table, not a failure.
  - **Conclusion of the dry run (complex visibilities and closure phases):** with the screened search, the SBC machinery and the Laplace approximation are calibrated on the a = 0.94 patch for both products.
- **Run 2, amplitude products** (PA identified mod π, ranks on circular offsets with period π; same code and bands):
  - **Log closure amplitudes: PASS** (`sbc-laplace-patch-log-closure-amp.json`, 5,703 s). Rank p 0.094–0.504; 68% coverage 0.625–0.675; 95% coverage 0.925–0.950. Fit z from −2.28 to 3.31, none above 5.
  - **Visibility amplitudes: PASS, near the lower band** (`sbc-laplace-patch-amplitude.json`, 4,847 s).

    | parameter | rank χ² p | 68% coverage | 95% coverage (band 0.895–0.99) |
    |---|---|---|---|
    | spin | 0.141 | 0.605 | 0.905 |
    | inclination | 0.071 | 0.650 | 0.910 |
    | θ_g | 0.163 | 0.610 | 0.900 |
    | PA | 0.658 | 0.640 | 0.935 |

    - Fit z from −2.56 to 2.59, so no stuck fits.
    - **A one-sided excess:** spin, i and θ_g each have 33–34 ranks in the top bin (20 expected), from the same 23 datasets. Their MAP errors in Laplace sd are 0.86–0.99 correlated: one near-degenerate direction. Truths more than 1.96 sd above the MAP against below: spin 15 / 3 (two-sided binomial p 0.008), θ_g 15 / 2 (p 0.002), i 12 / 8. The excess is largest at small θ_g: 7 of 35 datasets with θ_g < 2.5.
  - **Diagnosis so far** (each step tested a hypothesis):
    1. *Laplace misses a skewed posterior?* No, on the dataset checked so far. NUTS on the worst dataset (#149, truth 3.3 sd from the MAP) puts the truth beyond all its draws in a, i and θ_g (quantile 1.000). NUTS's mean is within 0.05 sd of the MAP and its skew is 0.32. The posterior itself excludes the truth. 7 more datasets are running (`inference/scripts/nuts_check.py`, output `nuts-check-patch-amplitude.json`).
    2. *Rician bias* (the data are |V + n|, the loss is Gaussian about |V|)? No (`inference/scripts/rician_bias.py`, `rician-bias-patch.json`). Fitting noiseless data equal to the exact Rice mean moves the MAP by at most 0.09 sd. The bias grows with θ_g, the opposite of the pattern. After the SNR cut every baseline has total SNR ≥ 7.6 (median 49–85, the 1% budget capping it near 100).
    3. *A second mode near the truth that the search misses?* No. On all 23 datasets a fit started at the truth returns to the reported MAP (within 0.000 sd). The −log posterior at the truth is 1.5–7.6 above the MAP, as for a 4-parameter Gaussian.
    4. *A fluctuation?* Possibly. Of the 12 above/below splits (3 parameters × 4 products), others lean too: complex visibilities θ_g 1 / 9 (p 0.021), log closure amplitudes θ_g 5 / 0 (p 0.062). The smallest of 12 p values falls at or below 0.002 with probability about 0.024.
  - **A seed leak, found while checking (fixed):** `map_fit`'s starts used `default_rng(seed)`, the stream that also drew θ*, so the first start had exactly the true spin, in runs 1 and 2 and in `refit_failed.py`. With one mode it cannot change the MAP, but it may have helped the search. The starts now use `SeedSequence([seed, 1])` (`fit_seed` in `sbc_laplace.py`).
  - **Running:**
    - An amplitude replication with new seeds (base 20271124), to tell a fluctuation from an effect. Criterion, set before the run: the effect counts as real if spin or θ_g again has ≥ 12 truths above 1.96 sd and ≤ 5 below.
    - Complex visibilities rerun with independent starts (same truths and noise as run 2), to check that the "no stuck fits" result did not lean on the leak.
  - **Amplitude replication: PASS, and the excess does not replicate** (`sbc-laplace-patch-amplitude-rep.json`, seeds 20271124+, independent starts, 5,101 s).

    | parameter | rank χ² p | 68% coverage | 95% coverage |
    |---|---|---|---|
    | spin | 0.410 | 0.730 | 0.955 |
    | inclination | 0.789 | 0.690 | 0.990 |
    | θ_g | 0.658 | 0.720 | 0.960 |
    | PA | 0.575 | 0.705 | 0.955 |

    - Truths above / below 1.96 sd: spin 4 / 3, i 1 / 2, θ_g 6 / 3, so the pre-set criterion (≥ 12 above and ≤ 5 below) is not met. Fit z −2.65 to 2.33.
    - **Conclusion: the one-sided excess in the first amplitude run was a fluctuation.** Pooled over both runs (400 datasets, same bands recomputed for n = 400): rank p 0.534–0.834; 68% coverage 0.665–0.672 (band 0.602–0.752); 95% coverage 0.930–0.950 (band 0.912–0.980). PASS.
  - **NUTS check on 8 datasets of the first amplitude run** (`nuts-check-patch-amplitude.json`; 6 with all three ranks in the top bin, 2 controls with θ_g < 2.5; 2 chains × (200 + 400)):
    - Away from the prior's spin edges NUTS agrees with Laplace. On #149, #61 and #116 (spin ≥ 6.2 sd from either edge): mean − MAP ≤ 0.05 sd, sd ratio 0.89–1.05, the truth's quantiles within 0.012 of Laplace's, R-hat ≤ 1.014, 0–1 divergences. The posterior itself excludes those truths, consistent with the run's excess being a fluctuation of the data, not an approximation error.
    - **NUTS fails near the spin edge of the patch** (a ∈ [0.9276, 0.9503], about 30 Laplace sd wide):

      | dataset | spin's distance to the nearest edge | divergences | R-hat max | ESS min |
      |---|---|---|---|---|
      | #0 | 1.0 sd | 39 | 1.222 | 52 |
      | #150 | 2.1 sd | 8 | 1.031 | 77 |
      | #95 | 2.4 sd | 64 | 2.207 | 11 |
      | #16 | 3.4 sd | 36 | 1.081 | 48 |
      | #83 | 4.3 sd | 2 | 1.020 | 316 |

      θ_g is ≥ 6.5 sd from its edge on all of them, so the θ_g edge is not the cause. My first reading, which blamed it, was wrong.
    - **Likely cause:** the posterior is a thin ridge (a, i, θ_g errors 0.86–0.99 correlated). Where it meets the hard spin bound, the logistic map bends it in z, and the affine whitening from the Laplace fit at the MAP cannot remove a bend.
    - **Consequence:** the Laplace SBC is unaffected, since its draws are truncated at the bound and the run passes. But NUTS results near a prior edge are not trustworthy as configured. The full table's inclination edges (7.5°, 62.5°) and spin edges are artificial bounds where real posteriors can sit.
    - **Running:** #0 and #95 again with 1,000 warm-up steps, target acceptance 0.95 and tree depth 10 (`nuts-check-patch-amplitude-edge.json`).
  - **Complex visibilities with independent starts: the leak did not matter** (`sbc-laplace-patch-visibility-noleak.json`, 4,950 s). All 200 MAPs equal run 2's: −log posterior within 1.1e-11, parameters within 0.0000 sd. The report is identical: PASS, fit z −2.22 to 2.39.

## Step 8 progress (2026-11-27): the flux-scale correction and information curves on the patch

**A modelling bug, found while writing the step 9 simulator and fixed: C API version 2.**
- The stated model was "total flux known". C API version 1 instead fixed the flux scale A at its value at the truth, so the model's total flux A θ_g² f0(a, i) varied with θ during a fit.
- The unit image's zero-spacing flux depends strongly on spin (d ln f0 / da = −8.0 at a = 0.94, i = 60°), so a fixed A told the fit the truth's spin through the overall amplitude.
- **Version 2** (`native/src/infer_capi.cpp`, `eval_flux`) holds the total flux at flux_jy for every θ: A(θ) = flux_jy / f0(θ), and each Jacobian column gains −V ∂ln f0/∂θ_k. The synthetic data at the truth are unchanged; only the fitted model changes.
- **Effect on the Fisher widths** (complex visibilities, 0.6 Jy, 1%): sd(a) 2.4–3.5× wider and sd(θ_g) 1.6–1.9× wider at θ_g = 1.8, 3.8 and 5.5; sd(i) and sd(PA) within 0.74–1.19×. Closure phases and log closure amplitudes are unchanged, as they must be: closures do not depend on the flux scale.
- **What it invalidates:** the patch SBC runs above (`sbc-laplace-patch-*.json`, API version 1) tested a self-consistent but wrong model. Data and fit shared the same A, so they passed, but the widths they calibrated were too narrow in spin and θ_g for the products that see the flux scale. All four products are being rerun with version 2 (`sbc-laplace-patch-v2-*.json`). The NUTS checks above were also run on version 1.

**Tests** (`inference/tests/test_simulate.py`, 4 tests, all pass; the whole fast suite, 41 tests, passes on version 2):

| Check | Result | Tolerance |
| --- | --- | --- |
| Simulator vs Problem at the truth: uv, V, σ, A | identical; ≤ 1e-14 relative | 1e-14 |
| Model total flux at 5 prior draws | 0.6 Jy, imaginary part 0 | 1e-12 |
| Simulator Jacobian (with A(θ)) vs central differences | 1.3e-10 … 4.2e-9 relative | 1e-6 |
| C API gradient off the truth vs central differences of its loss | within 1e-5 | 1e-5 |
| C API loss off the truth: version 2 / the flux-known model / A held fixed | 0.459337 / 0.459337 / 1.213785 | equal to the flux-known model to 1e-9 |

**Information curves** (`inference/raymarcher_infer/info.py`, `inference/scripts/information_curves.py`):
- The expected posterior sd is the Laplace sd at noiseless data: (Gauss–Newton Fisher + the prior's Hessian)⁻¹. At zero residual the Gauss–Newton Fisher is the exact Hessian. The version 2 SBC reruns test this width.
- EHT 2017 M87 coverage on 2017-04-11, thermal SNR cut 3, at a = 0.94, i = 60°, PA 0.4 rad, on the a = 0.94 patch.
- **Labelled idealisation:** the emission model is known exactly, the total flux is known, and there are no station gains for the visibility and amplitude products. These widths are lower bounds on what real data would give. The emission-model part is what the misspecification test measures.
- Output: `validation/results/information-curves-patch.json`, figure `docs/phase-4/information-curves-patch.png`. 1 s for all 272 points on one CPU thread.

`inference/tests/test_info.py` (6 tests, all pass):

| Check | Result | Tolerance |
| --- | --- | --- |
| Thermal only, no SNR cut: sd(0.6 Jy) / sd(1.2 Jy), four products | 2.000000000 for every parameter; correlations unchanged | 2 ± 1e-8; 1e-8 |
| 1% budget: sd gain from 10× the flux (complex visibilities) | 1.42–1.51 | between 1 and 3 (the budget caps the SNR at 100) |
| Prior only adds information | yes | — |

**Results** (sd at 0.6 Jy and a 1% budget unless stated; version 2):

| product | sd(a) | sd(i) | sd(θ_g) | sd(PA) |
| --- | --- | --- | --- | --- |
| complex visibilities | 7.04e-4 | 0.023° | 0.0052 µas/M | 0.015° |
| amplitudes | 1.23e-3 | 0.086° | 0.0066 µas/M | 0.100° |
| closure phases | 2.34e-3 | 0.320° | 0.0212 µas/M | 0.077° |
| log closure amplitudes | 2.61e-3 | 0.250° | 0.0153 µas/M | 0.171° |

- **The systematic budget, not the flux, limits the widths.**
  - With the 1% budget, the widths stop shrinking above about 1 Jy: from 0.05 to 5 Jy, sd(a) falls only 8.3× for complex visibilities, against 100× thermal only (where every width falls as 1/flux).
  - At 0.6 Jy, going from a 0.1% to a 10% budget widens sd(a) 14.2× for complex visibilities, 18.2× for amplitudes, 13.3× for closure phases and 9.3× for log closure amplitudes.
- **Closure-only data are 3.3–3.7× wider** than complex visibilities in spin (2.3–2.6e-3 against 7.0e-4) and 11–14× in inclination. At a 10% budget or below 0.1 Jy, closure-only widths exceed half the patch (hollow markers in the figure), so those points are only local statements.
- **Resolution** (θ_g from 1.6 to 5.8 µas/M at fixed total flux, equivalent to scaling the baselines): a larger ring narrows sd(a) 2.1× for complex visibilities, 2.6× for amplitudes, 7.3× for closure phases and 3.4× for log closure amplitudes. The bumps in the closure curves follow the ring's visibility nulls crossing the fixed baselines.
- **Still to do for the curves:** the inclination dependence and the spin dependence across 0.01–0.99 need the full table, and will be rerun on it.

## Step 9 progress (2026-11-27): a feasibility prototype, global vs local amortisation

**Simulator** (`inference/raymarcher_infer/simulate.py`): EHT 2017 M87 data on a fixed baseline set (those with thermal SNR ≥ 3 at the patch centre, 837 visibilities), reproducing `Problem`'s data model exactly (`tests/test_simulate.py`), with ∂x/∂θ for gradient-augmented training. 48 ms per simulation on one CPU thread. MODELLING CHOICE: the baseline set does not move with θ.

**Prototype** (`inference/scripts/npe_prototype.py`): neural posterior estimation with a conditional neural spline flow (zuko 1.6.0; 5 transforms, hidden 128 × 128) on an MLP embedding (1,674 → 512 → 256 → 64) of the visibilities in reference-σ units. Complex visibilities, 0.6 Jy, 1% budget, C API version 2. 50,000 simulations (6–7 min on 10 processes), Adam 1e-3, 60 epochs (5–6 min, torch CPU), best validation epoch kept. Tested on 200 held-out simulations: the flow's sd against the Fisher sd at the truth, and SBC ranks among 199 draws.

| mode | prior | prior width / Fisher sd (a, i, θ_g, PA) | flow sd / Fisher sd, median | 95% coverage (band 0.895–0.99) | SBC |
|---|---|---|---|---|---|
| global | the patch prior | 32, 328, 863, 23,684 | 4.6, 6.1, 4.6, 17.6 | 0.865, 0.930, 0.875, 0.980 | FAIL |
| local | uniform box ±8 Fisher sd around the patch centre | 16 each | 0.89, 0.97, 0.90, 0.92 | 0.905, 0.885, 0.930, 0.890 | FAIL |

`validation/results/npe-prototype-global.json`, `npe-prototype-local.json`.

- **Global amortisation does not work for data this precise.** The posterior is 32× to 24,000× narrower than even the patch prior. With 50,000 simulations the flow is 5–18× too wide and still miscalibrated (spin and θ_g coverage 0.865–0.875, rank p ≤ 0.001). Over the full table's prior the gap is 40× larger in spin.
- **Local amortisation gets the widths right** (0.89–0.97 of Fisher) but is slightly overconfident (95% coverage 0.885–0.93). Its training was unstable: the validation loss was best early (−3.88) and then rose to +24.4 while the training loss kept falling. So the kept checkpoint is under-trained, which is a fixable training problem, not a limit of the method.
- **Consequence for step 9 (a design decision, labelled):** amortised inference here means amortising within a truncated region around the data's posterior (truncated sequential NPE, Deistler et al. 2022), found by the MAP fit or a first coarse round. It cannot be one network over the whole prior. The SBC of a truncated posterior is valid inside the truncation region.
- **Next:** stabilise the training (lower learning rate, gradient clipping, early stopping), add the gradient-augmented loss of amendment 5 (the simulator's ∂x/∂θ gives the joint score), measure the simulation saving, then SBC on ≥ 10⁴ test sets plus TARP.

## Handoff (2026-11-30): state of every run, and what is left

Everything below stopped at 2026-11-27 17:06, when the user signed out and the PC slept (winlogon 7002 and 187, then Kernel-Power 42; an nvlddmkm 153 a few seconds before, as at every sign-out). Nothing is running. Caches live in `native/build/diag` (git-ignored), so each run resumes or restarts from there.

**Interrupted runs and how to resume them:**

| run | state at the stop | resume |
|---|---|---|
| Full emulator table | 333 of 920 nodes cached in `native/build/diag/nodes-table-125-25` | Start `native/build/diag/run-table-build.ps1` (PowerShell, hidden window); it copies `raymarcher.exe` to a private `raymarcher-table.exe` and resumes from the cache. About 587 × 160 s ≈ 26 h with the GPU otherwise idle. Output: `native/build/diag/emulator-table-125-25.bin`. Rename the old `table-build.log` and `table-build-attempt1.txt` first (earlier runs are kept as `-run2`, `-run3`). |
| Misspecification patch, model 1 | 10 of 16 nodes cached in `nodes-verify-125-25-em1` | `RM_EMISSION_MODEL=1 native/build/Release/raymarcher.exe --emulator-patch-model 1 --out native/build/diag`, then the same with 2 (model 2 not started). Each node about 160 s alone. |
| Patch SBC reruns on C API version 2 | visibility 170/200, amplitude 160/200, closure phases 140/200, log closure amplitudes 140/200; no JSON written (the script writes only at the end) | `inference/.venv/Scripts/python inference/scripts/sbc_laplace.py --emulator native/build/diag/emulator-verify-125-25.bin --product <p> --datasets 200 --out validation/results/sbc-laplace-patch-v2-<p.json>` for the four products (about 1.5–2 h each, all four in parallel). These replace the version 1 patch SBC results in "Step 8 progress (2026-11-24)", which tested the flux-scale bug's model. |
| Local NPE experiment | 110,000 simulations with scores cached in `native/build/diag/npe-local-sims.npz` (744 MB); 4 of 6 variants done (below, from the log only); no JSON | `inference/.venv/Scripts/python inference/scripts/npe_local.py --emulator native/build/diag/emulator-verify-125-25.bin --out validation/results/npe-local-patch.json` reads the cache and retrains all six variants. |
| NUTS edge check on version 2 | not started (the version 1 rerun was stopped when the DLL was rebuilt) | `inference/scripts/nuts_check.py` with `--warmup 1000 --target-accept 0.95 --max-tree-depth 10`, on datasets of the version 2 amplitude SBC run whose spin is within 4 sd of a patch edge. |

**Local NPE, the 4 variants that finished** (log `native/build/diag/npe-local-run.txt`; 10,000 held-out sets; not yet in a result file):

| training sims | score loss | epochs | held-out −log q | flow sd / Fisher sd | 95% coverage | TARP max error | SBC |
|---|---|---|---|---|---|---|---|
| 10,000 | no | 22 | −23.148 | 0.84–1.01 | 0.862–0.890 | 0.060 | FAIL |
| 10,000 | yes | 35 | −23.359 | 0.79–0.90 | 0.853–0.866 | 0.071 | FAIL |
| 30,000 | no | 18 | −24.180 | 0.90–0.97 | 0.923–0.929 | 0.024 | FAIL |
| 30,000 | yes | 40 | −24.451 | 0.80–0.84 | 0.887–0.900 | 0.045 | FAIL |

- **Every variant is overconfident**, and the n = 10,000 SBC bands detect even 0.92–0.93 at 95% (rank p < 0.001 throughout).
- **The score loss improves the held-out −log q** (by 0.21 at 10k and 0.27 at 30k) but narrows the flows by about 10% and worsens the coverage. Its weight (typical size matched to the likelihood loss) is probably too high. A smaller weight, or ensembles of flows, is the next thing to try.
- The 100k variants and a passing configuration are still open.

**What is left of Phase 4** (amendments 7–9: gate 2 on interferometric data, step 10 deferred):
1. **Finish the table** (above), then check it at random points against direct runs, including low spin, a > 0.98, inclinations near 10° and 60°, and edge cells.
2. **Gate 2:** SBC on the full table, four products, ≥ 200 prior draws each, C API version 2 (`sbc_laplace.py --emulator native/build/diag/emulator-table-125-25.bin`). On the full prior the Laplace approximation is tested much harder, and NUTS near prior edges is known to struggle (step 8, NUTS check).
3. **Information curves on the full table**: inclination and spin dependence (`information_curves.py` needs a scan over a and i added).
4. **Misspecification:** finish both patches, then `inference/scripts/misspecification.py --data-emulator native/build/diag/emulator-verify-125-25-em<n>.bin --fit-emulator <the model-0 patch, or better the full table>`. On the patch the biases can run into its edges, and the script flags fits on the range edge.
5. **Step 9:** a passing local NPE (see above), then local amortisation around fits on the full table, SBC on ≥ 10⁴ sets plus TARP, and the simulation saving of the score loss.
6. **Step 11 (publish):** verification-page sections, essay chapter 7 with an in-browser fit, README. Not started.
7. **Step 12 (benchmarks):** gradient cost against a plain render (symbolic vs dual, fp32 vs fp64), registers and occupancy, rays/s, NUTS samples/min. Not started; needs the GPU free.

**Things that cost time this phase:**
- **Signing out kills every run,** the restart launcher included. Check the System log for winlogon 7002 and 187 before suspecting a crash.
- **`raymarcher_infer.dll` is locked while any Python process has loaded it.** Stop the runs before rebuilding.
- **The table build runs a private copy of the executable,** so rebuilding the project does not disturb it. But the kernel sources (`native/kernels`, `native/src/rm/*.h`) are re-read whenever a new module compiles. Keep model 0 of `rm/emission.h` unchanged.
- **Bash heredocs with `\n` in C++ string literals get mangled.** Use the editor tools for text with backslashes.
- **The C API is at version 2** (`_lib.API_VERSION`). Results from before 2026-11-27 used version 1's fixed flux scale.

## Open questions

- ~~fp64 near the ring in the interactive path, or clipping enough for MAP?~~ Neither fp32 nor clipping is adequate near the ring (step 4 measurement); fp64 or a separate near-ring treatment there.
- ~~Symbolic JVP or duals for production CUDA?~~ Duals (step 3 measurement); symbolic stays as the check.
- Inclination prior: isotropic (uniform in cos i) by default, stated wherever posteriors are shown.
