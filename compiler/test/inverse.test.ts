import { describe, expect, it } from 'vitest';
import { KerrInverseProblem } from '../src/inverse.ts';

const DEG = Math.PI / 180;

describe('KerrInverseProblem (differentiable inverse rendering)', () => {
  it('recovers Kerr spin a and observer inclination i from a target image via forward-mode AD', () => {
    const problem = new KerrInverseProblem({ sampleGrid: 12 });
    const trueA = 0.85;
    const trueInc = 65 * DEG;
    const target = problem.evaluate(trueA, trueInc, false).image;
    const norm = problem.targetNorm(target);

    let state = problem.evaluate(0.25, 42 * DEG, true);
    const initialLoss = problem.lossOf(state.image, target, norm);
    let damping = 0.05;
    let finalLoss = initialLoss;

    for (let iter = 1; iter <= 15; iter++) {
      const { next, result } = problem.step(state, target, norm, damping, iter);
      state = next;
      damping = result.damping;
      finalLoss = result.loss;
      if (finalLoss < 1e-10) break;
    }

    expect(finalLoss).toBeLessThan(initialLoss * 1e-6);
    expect(Math.abs(state.a - trueA)).toBeLessThan(1e-3);
    expect(Math.abs(state.inc - trueInc) / DEG).toBeLessThan(0.05);
  });
});
