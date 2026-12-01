// Web Worker for live differentiable inverse rendering of Kerr black holes.
// Runs forward-mode AD through curved-spacetime geodesics off the main thread
// so the interactive plots and canvases stay responsive.

import { KerrInverseProblem, type InverseEval, type InverseStepResult } from '../../compiler/src/inverse.ts';

export type InverseWorkerRequest =
  | { type: 'init'; id: number; trueA: number; trueInc: number; startA: number; startInc: number }
  | { type: 'step'; id: number }
  | { type: 'run'; id: number; maxIterations: number }
  | { type: 'stop'; id: number };

export type InverseWorkerMessage =
  | {
      type: 'initialized';
      id: number;
      n: number;
      target: Float64Array;
      initial: InverseStepResult;
    }
  | {
      type: 'step';
      id: number;
      result: InverseStepResult;
    }
  | {
      type: 'done';
      id: number;
      reason: 'converged' | 'max-iterations' | 'stopped';
    };

const problem = new KerrInverseProblem({ sampleGrid: 12 });
let activeId = 0;
let stopped = false;
let target: Float64Array | null = null;
let targetNorm = 1;
let current: InverseEval | null = null;
let damping = 0.05;
let iteration = 0;

function post(msg: InverseWorkerMessage) {
  self.postMessage(msg);
}

self.onmessage = async (e: MessageEvent<InverseWorkerRequest>) => {
  const req = e.data;
  if (req.type === 'stop') {
    stopped = true;
    return;
  }

  if (req.type === 'init') {
    activeId = req.id;
    stopped = false;
    iteration = 0;
    damping = 0.05;
    const t0 = performance.now();
    target = problem.evaluate(req.trueA, req.trueInc, false).image;
    targetNorm = problem.targetNorm(target);
    current = problem.evaluate(req.startA, req.startInc, true);
    const loss = problem.lossOf(current.image, target, targetNorm);
    // Compute initial gradient for readout.
    let g0 = 0, g1 = 0;
    for (let p = 0; p < target.length; p++) {
      const r = current.image[p] - target[p];
      g0 += current.dI_da[p] * r;
      g1 += current.dI_di[p] * r;
    }
    const ms = performance.now() - t0;
    post({
      type: 'initialized',
      id: req.id,
      n: problem.config.spec.n,
      target,
      initial: {
        iteration: 0,
        a: current.a,
        inc: current.inc,
        loss,
        gradA: g0 / targetNorm,
        gradInc: g1 / targetNorm,
        damping,
        accepted: true,
        ms,
        image: current.image,
      },
    });
    return;
  }

  if (!current || !target) return;

  if (req.type === 'step') {
    activeId = req.id;
    iteration++;
    const { next, result } = problem.step(current, target, targetNorm, damping, iteration);
    current = next;
    damping = result.damping;
    post({ type: 'step', id: req.id, result });
    return;
  }

  if (req.type === 'run') {
    activeId = req.id;
    stopped = false;
    for (let k = 0; k < req.maxIterations; k++) {
      if (stopped || activeId !== req.id) {
        post({ type: 'done', id: req.id, reason: 'stopped' });
        return;
      }
      iteration++;
      const { next, result } = problem.step(current, target, targetNorm, damping, iteration);
      current = next;
      damping = result.damping;
      post({ type: 'step', id: req.id, result });
      if (result.loss < 1e-10) {
        post({ type: 'done', id: req.id, reason: 'converged' });
        return;
      }
      // Yield briefly so stop messages can be processed between iterations.
      await new Promise(resolve => setTimeout(resolve, 0));
    }
    post({ type: 'done', id: req.id, reason: 'max-iterations' });
  }
};
