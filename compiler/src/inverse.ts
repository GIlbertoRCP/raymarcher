// Differentiable inverse rendering for Kerr black holes (Phase 4 demo).
//
// Recovers Kerr spin `a` and observer inclination `i` (radians) from a
// beam-convolved target image using forward-mode automatic differentiation
// through curved-spacetime geodesics (ImageModel + observe) and a damped
// Gauss-Newton (Levenberg-Marquardt) solver.

import { catalog } from '../../metrics/index.ts';
import { compileToJs } from './backend-js.ts';
import { compileMetric } from './compile.ts';
import {
  ImageModel,
  observe,
  stratifiedSamples,
  thinDisk,
  type ObservedImageSpec,
  type Samples,
} from './image-model.ts';
import { compileJvpToJs } from './tangent.ts';

export interface InverseConfig {
  /** Camera distance in units of M. */
  camRadius: number;
  /** Model sky half-width in units of M. */
  skyHalfWidth: number;
  /** Grid resolution per side for stratified ray samples (count = sampleGrid^2). */
  sampleGrid: number;
  /** Angular gravitational radius theta_g in uas per M. */
  thetaG: number;
  /** Position angle in radians. */
  pa: number;
  /** Flux normalisation. */
  fluxScale: number;
  /** Observed image grid & Gaussian beam specification. */
  spec: ObservedImageSpec;
  /** RK4 step fraction for geodesic integration. */
  stepFraction: number;
}

export const DEFAULT_INVERSE_CONFIG: InverseConfig = {
  camRadius: 200,
  skyHalfWidth: 18,
  sampleGrid: 14,
  thetaG: 3.8,
  pa: 0,
  fluxScale: 1,
  spec: { n: 24, pixel: 5.5, beam: 16 },
  stepFraction: 0.03,
};

export interface InverseEval {
  a: number;
  inc: number; // radians
  image: Float64Array;
  /** Pixel-wise derivatives: dI_da[p], dI_di[p]. */
  dI_da: Float64Array;
  dI_di: Float64Array;
}

export interface InverseStepResult {
  iteration: number;
  a: number;
  inc: number; // radians
  loss: number;
  gradA: number;
  gradInc: number;
  damping: number;
  accepted: boolean;
  ms: number;
  image: Float64Array;
}

const A_MIN = 0.02;
const A_MAX = 0.96;
const INC_MIN = (15 * Math.PI) / 180;
const INC_MAX = (86 * Math.PI) / 180;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Stateful differentiable Kerr renderer + Levenberg-Marquardt fitter.
 * Evaluates exact image Jacobians dI/d(a, i) via forward-mode AD through
 * Hamilton's geodesic equations.
 */
export class KerrInverseProblem {
  readonly config: InverseConfig;
  readonly model: ImageModel;
  readonly samples: Samples;
  private readonly dirs: number[][];
  private readonly traceOpts: { stepFraction: number; minStep: number; maxSteps: number; escapeRadius: number; crossing: 'hermite' };

  constructor(config: Partial<InverseConfig> = {}) {
    this.config = { ...DEFAULT_INVERSE_CONFIG, ...config, spec: { ...DEFAULT_INVERSE_CONFIG.spec, ...config.spec } };
    const metric = compileMetric(catalog.kerr);
    this.model = new ImageModel(compileToJs(metric), compileJvpToJs(metric), thinDisk(0.75));
    this.samples = stratifiedSamples(this.config.skyHalfWidth, this.config.sampleGrid, 1, 3);
    // theta = [M, a, camRadius, inclination, yaw, u, v]; differentiate w.r.t. a (idx 1) and inclination (idx 3).
    this.dirs = [
      [0, 1, 0, 0, 0, 0, 0],
      [0, 0, 0, 1, 0, 0, 0],
    ];
    this.traceOpts = {
      stepFraction: this.config.stepFraction,
      minStep: 1e-4,
      maxSteps: 10000,
      escapeRadius: 1.01 * this.config.camRadius,
      crossing: 'hermite',
    };
  }

  /** Renders the beam-convolved image and its exact AD derivatives dI/da, dI/di. */
  evaluate(a: number, inc: number, withJacobian = true): InverseEval {
    const base = {
      params: [1, a],
      camRadius: this.config.camRadius,
      inclination: inc,
      yaw: 0,
      u: 0,
      v: 0,
    };
    const dirs = withJacobian ? this.dirs : [];
    const rendered = this.model.render(base, this.samples, dirs, this.traceOpts);
    const obs = observe(this.samples, rendered, this.config.thetaG, this.config.pa, this.config.fluxScale, this.config.spec);
    const npx = obs.image.length;
    const dI_da = new Float64Array(npx);
    const dI_di = new Float64Array(npx);
    if (withJacobian) {
      const K = obs.K;
      for (let p = 0; p < npx; p++) {
        dI_da[p] = obs.jac[K * p + 0];
        dI_di[p] = obs.jac[K * p + 1];
      }
    }
    return { a, inc, image: obs.image, dI_da, dI_di };
  }

  /** Half squared L2 loss normalised by the target image energy so loss is O(1). */
  lossOf(image: Float64Array, target: Float64Array, norm: number): number {
    let sum = 0;
    for (let p = 0; p < image.length; p++) {
      const d = image[p] - target[p];
      sum += d * d;
    }
    return (0.5 * sum) / norm;
  }

  /** Target image energy sum(target^2), with floor to avoid division by zero. */
  targetNorm(target: Float64Array): number {
    let s = 0;
    for (let p = 0; p < target.length; p++) s += target[p] * target[p];
    return Math.max(s, 1e-30);
  }

  /**
   * Performs one Levenberg-Marquardt iteration from `state` toward `target`.
   * Returns the updated state, exact gradient, and timing.
   */
  step(
    current: InverseEval,
    target: Float64Array,
    norm: number,
    damping: number,
    iteration: number,
  ): { next: InverseEval; result: InverseStepResult } {
    const t0 = performance.now();
    const npx = target.length;
    const curLoss = this.lossOf(current.image, target, norm);

    // Exact gradient g = J^T r / norm and Gauss-Newton Hessian H = J^T J / norm.
    let g0 = 0, g1 = 0, h00 = 0, h01 = 0, h11 = 0;
    for (let p = 0; p < npx; p++) {
      const r = current.image[p] - target[p];
      const ja = current.dI_da[p];
      const ji = current.dI_di[p];
      g0 += ja * r;
      g1 += ji * r;
      h00 += ja * ja;
      h01 += ja * ji;
      h11 += ji * ji;
    }
    g0 /= norm;
    g1 /= norm;
    h00 /= norm;
    h01 /= norm;
    h11 /= norm;

    let lam = damping;
    let accepted = false;
    let next = current;
    let nextLoss = curLoss;

    for (let attempt = 0; attempt < 6; attempt++) {
      const a00 = h00 + lam * (h00 + 1e-6);
      const a11 = h11 + lam * (h11 + 1e-6);
      const det = a00 * a11 - h01 * h01;
      if (!(det > 1e-30)) {
        lam *= 5;
        continue;
      }
      let da = -(a11 * g0 - h01 * g1) / det;
      let di = -(-h01 * g0 + a00 * g1) / det;
      // Trust-region cap per step so we don't leap across the entire Kerr domain in one jump.
      const maxDa = 0.25;
      const maxDi = (18 * Math.PI) / 180;
      const scale = Math.min(1, maxDa / Math.max(Math.abs(da), 1e-12), maxDi / Math.max(Math.abs(di), 1e-12));
      da *= scale;
      di *= scale;

      const candA = clamp(current.a + da, A_MIN, A_MAX);
      const candI = clamp(current.inc + di, INC_MIN, INC_MAX);
      const cand = this.evaluate(candA, candI, true);
      const candLoss = this.lossOf(cand.image, target, norm);

      if (candLoss < curLoss) {
        next = cand;
        nextLoss = candLoss;
        lam = Math.max(lam / 3, 1e-6);
        accepted = true;
        break;
      }
      lam = Math.min(lam * 5, 1e4);
    }

    const ms = performance.now() - t0;
    return {
      next,
      result: {
        iteration,
        a: next.a,
        inc: next.inc,
        loss: nextLoss,
        gradA: g0,
        gradInc: g1,
        damping: lam,
        accepted,
        ms,
        image: next.image,
      },
    };
  }
}
