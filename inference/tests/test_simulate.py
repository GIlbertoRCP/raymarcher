"""The step 9 simulator (raymarcher_infer.simulate) against Problem, and the total-flux-known model (C API version 2)."""

import numpy as np

import raymarcher_infer as ri
from raymarcher_infer.simulate import Simulator
from conftest import TRUTH


def test_simulator_reproduces_problem(emulator):
    sim = Simulator(emulator, TRUTH)
    p = ri.Problem(emulator, ri.Product.VISIBILITY, TRUTH)
    uv, sigma, D = p.arrays()
    assert np.array_equal(uv, sim.uv)
    V = sim.visibilities(TRUTH)[:, 0]
    assert np.max(np.abs(V - D)) <= 1e-14 * np.max(np.abs(D))
    assert np.max(np.abs(sim.sigma(V) - sigma) / sigma) <= 1e-14
    assert abs(sim.flux_scale(TRUTH) - p.A) <= 1e-14 * p.A


def test_total_flux_is_fixed_at_every_theta(emulator):
    sim = Simulator(emulator, TRUTH)
    rng = np.random.default_rng(1)
    prior = ri.Prior.for_problem(ri.Problem(emulator, ri.Product.VISIBILITY, TRUTH))
    for t in prior.sample(rng, 5):
        f0 = emulator.visibilities(t, sim.flux_scale(t), np.zeros((1, 2)))[0, 0]
        assert abs(f0.real - 0.6) <= 1e-12 and abs(f0.imag) <= 1e-12


def test_simulator_jacobian_matches_finite_differences(emulator):
    sim = Simulator(emulator, TRUTH)
    J = sim.visibilities(TRUTH)[:, 1:]
    h = np.array([1e-5, 1e-5, 1e-5, 1e-5])
    for k in range(4):
        e = np.zeros(4)
        e[k] = h[k]
        fd = (sim.visibilities(TRUTH + e)[:, 0] - sim.visibilities(TRUTH - e)[:, 0]) / (2 * h[k])
        rel = np.max(np.abs(fd - J[:, k])) / np.max(np.abs(J[:, k]))
        print(f"d V / d theta_{k}: relative error {rel:.1e}")
        assert rel < 1e-6


def test_problem_gradient_includes_the_flux_scale(emulator):
    # Off the truth the C API's loss must use A(theta): its gradient matches central differences of its own loss, and
    # a model with A held at the truth's value would not (the d ln f0 / da ~ -8 term).
    p = ri.Problem(emulator, ri.Product.VISIBILITY, TRUTH)
    t = TRUTH + np.array([3e-4, 2e-4, 3e-3, 1e-4])
    _, g, _ = p.loss(t)
    for k in range(4):
        e = np.zeros(4)
        e[k] = 1e-6
        fd = (p.loss(t + e, grad=False)[0] - p.loss(t - e, grad=False)[0]) / 2e-6
        assert abs(fd - g[k]) <= 1e-5 * max(1.0, abs(g[k])), (k, fd, g[k])
    sim = Simulator(emulator, TRUTH)
    V_flux = sim.visibilities(t)[:, 0]
    V_fixedA = emulator.visibilities(t, p.A, sim.uv)[:, 0]
    sigma = sim.sigma(sim.visibilities(TRUTH)[:, 0])
    _, _, D = p.arrays()
    L_flux = 0.5 * np.sum(np.abs(V_flux - D) ** 2 / sigma**2)
    L_fixedA = 0.5 * np.sum(np.abs(V_fixedA - D) ** 2 / sigma**2)
    L = p.loss(t, grad=False)[0]
    print(f"loss off the truth: C API {L:.6f}, flux-known model {L_flux:.6f}, A held fixed {L_fixedA:.6f}")
    assert abs(L - L_flux) <= 1e-9 * L and abs(L - L_fixedA) > 1e-3 * L


def test_score_matches_finite_differences_of_the_likelihood(emulator):
    # The joint score used for gradient-augmented training: d log p(D | theta) / d theta at fixed data, sigma moving with
    # theta through the 1% budget.
    sim = Simulator(emulator, TRUTH)
    t = TRUTH + np.array([2e-4, -1e-4, 2e-3, 5e-5])
    _, D, score = sim.simulate_with_score(t, np.random.default_rng(5))
    h = np.array([1e-6, 1e-6, 1e-5, 1e-6])
    for k in range(4):
        e = np.zeros(4)
        e[k] = h[k]
        fd = (sim.log_likelihood(t + e, D) - sim.log_likelihood(t - e, D)) / (2 * h[k])
        print(f"score_{k}: {score[k]:.6e}, central differences {fd:.6e}")
        assert abs(fd - score[k]) <= 1e-5 * max(1.0, abs(score[k]))
