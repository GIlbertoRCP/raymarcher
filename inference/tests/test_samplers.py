"""Phase 4 step 7: the samplers (NUTS, emcee) and their diagnostics.

Fast tests check the unconstrained transform, the potential's gradient and the R-hat / ESS estimators on draws with known
answers. Slow tests sample a noisy complex-visibility posterior on the a = 0.94 patch, where at this SNR the posterior
is close to Gaussian, and compare NUTS and emcee with the Laplace approximation and with each other.
"""

import numpy as np
import pytest

import raymarcher_infer as ri
from conftest import TRUTH


@pytest.fixture(scope="module")
def noisy(emulator):
    p = ri.Problem(emulator, ri.Product.VISIBILITY, TRUTH)
    p.add_noise(7)
    prior = ri.Prior.for_problem(p)
    r = ri.map_fit(p, prior, starts=TRUTH[None, :])
    return p, prior, ri.laplace(p, prior, r.theta)


def test_transform_round_trip_and_jacobian(problems):
    prior = ri.Prior.for_problem(problems[ri.Product.VISIBILITY])
    T = ri.Transform(prior)
    z = np.array([0.3, -1.1, 0.7, 2.5])
    assert np.allclose(T.to_z(T.to_theta(z)), z, rtol=0, atol=1e-12)
    d, logdet, dlog = T.jacobian(z)
    h = 1e-6
    for k in range(4):
        e = np.zeros(4)
        e[k] = h
        fd = (T.to_theta(z + e)[k] - T.to_theta(z - e)[k]) / (2 * h)
        assert abs(fd - d[k]) <= 1e-8 * abs(d[k])
        fdl = (T.jacobian(z + e)[1] - T.jacobian(z - e)[1]) / (2 * h)
        assert abs(fdl - dlog[k]) <= 1e-6


def test_potential_gradient_matches_finite_differences(noisy):
    p, prior, lap = noisy
    T = ri.Transform(prior)
    from raymarcher_infer.sample import potential

    z = T.to_z(lap.mean + 2 * lap.sd * np.array([1, -1, 0.5, 1]))
    _, g = potential(p, prior, T, z)
    sd_z = lap.sd / T.jacobian(z)[0]
    fd = np.zeros(4)
    for k in range(4):
        e = np.zeros(4)
        e[k] = 1e-3 * sd_z[k]
        fd[k] = (potential(p, prior, T, z + e)[0] - potential(p, prior, T, z - e)[0]) / (2 * e[k])
    rel = np.max(np.abs((g - fd) * sd_z))  # in units of the potential per posterior sd
    print(f"potential gradient vs central differences: {rel:.2e} per sd")
    assert rel < 1e-5


def test_rhat_and_ess_on_known_draws():
    rng = np.random.default_rng(0)
    # Geyer's initial positive sequence also sums the first few noise autocorrelations (about 1 / sqrt(c n) each), which
    # biases ESS low on iid draws; long chains keep that within the tolerance.
    iid = rng.standard_normal((4, 10000, 3))
    r = ri.split_rhat(iid)
    e = ri.ess(iid)
    print(f"iid: R-hat {np.round(r, 4)}, ESS / draws {np.round(e / 40000, 3)}")
    assert np.all(np.abs(r - 1) < 0.01), r
    assert np.all(np.abs(e / 40000 - 1) < 0.15), e
    # AR(1) with phi = 0.8: integrated autocorrelation time (1 + phi) / (1 - phi) = 9
    phi, n = 0.8, 20000
    x = np.zeros((4, n, 1))
    eps = rng.standard_normal((4, n))
    for t in range(1, n):
        x[:, t, 0] = phi * x[:, t - 1, 0] + eps[:, t]
    e = ri.ess(x)[0]
    print(f"AR(1) phi = 0.8: ESS {e:.0f}, expected {4 * n / 9:.0f}")
    assert abs(e / (4 * n / 9) - 1) < 0.15
    # chains stuck at different values: R-hat well above 1
    stuck = iid[:, :2000] + np.arange(4)[:, None, None]
    assert np.all(ri.split_rhat(stuck) > 1.5)


def compare(f, lap, name):
    dm = (f.mean(0) - lap.mean) / lap.sd
    ratio = f.std(0) / lap.sd
    print(f"{name}: (mean - MAP) / sd {np.round(dm, 3)}, sd / Laplace sd {np.round(ratio, 3)}")
    return dm, ratio


@pytest.mark.slow
def test_nuts_matches_laplace(noisy):
    # Tolerances: with ESS >= 300, Monte Carlo error is about 1 / sqrt(300) = 0.06 sd in the mean and 4% in the sd.
    # Mean within 0.25 sd of the MAP (also allows the posterior's small skew); sd within 15% of Laplace's.
    p, prior, lap = noisy
    s = ri.nuts(p, prior, lap, chains=2, warmup=200, draws=400, seed=11)
    rh, es = ri.split_rhat(s.theta), ri.ess(s.theta)
    print(f"NUTS: {s.seconds:.0f} s, {s.evaluations} potential evaluations, {s.divergences} divergences, R-hat {np.round(rh, 4)}, "
          f"ESS {np.round(es)}")
    dm, ratio = compare(s.flat(), lap, "NUTS")
    assert s.divergences == 0
    assert np.all(rh < 1.01) and np.all(es >= 300)
    assert np.all(np.abs(dm) < 0.25) and np.all(np.abs(ratio - 1) < 0.15)


@pytest.mark.slow
def test_emcee_matches_laplace(noisy):
    p, prior, lap = noisy
    s = ri.ensemble(p, prior, lap.mean, lap.cov, walkers=16, steps=700, burn=200, seed=12)
    rh, es = ri.split_rhat(s.theta), ri.ess(s.theta)
    print(f"emcee: {s.seconds:.0f} s, {s.evaluations} evaluations, R-hat {np.round(rh, 4)}, ESS {np.round(es)}")
    dm, ratio = compare(s.flat(), lap, "emcee")
    assert np.all(es >= 200)
    assert np.all(np.abs(dm) < 0.3) and np.all(np.abs(ratio - 1) < 0.2)
