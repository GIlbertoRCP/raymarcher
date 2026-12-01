"""Phase 4 step 7: the samplers (NUTS, emcee) and their diagnostics.

Fast tests check the unconstrained transform, the potential's gradient and the R-hat / ESS estimators on draws with known
answers. Slow tests sample a noisy complex-visibility posterior on the a = 0.94 patch, where at this SNR the posterior
is close to Gaussian, and compare NUTS and emcee with the Laplace approximation and with each other. A slow test samples
visibility amplitudes with the PA mode on the cut of the circle (PA identified mod pi), where the diagnostics need
Samples.centred.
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
    # far out in z the sigmoid rounds to 0 or 1; the log-Jacobian stays finite (about -|z| per coordinate)
    for big in (40.0, -40.0, 800.0):
        lj = T.jacobian(np.array([big, big, big, 0.0]))[1]
        assert np.isfinite(lj) and abs(lj - (np.sum(np.log(T.hi - T.lo)) - 3 * abs(big))) < 1e-9 * abs(big)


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


def test_centred_removes_the_cut():
    rng = np.random.default_rng(3)
    pa = ri.wrap_pa(np.pi / 2 + 0.01 * rng.standard_normal((2, 4000)), np.pi)  # a mode on the cut of the mod-pi circle
    th = np.zeros((2, 4000, 4))
    th[..., :3] = rng.standard_normal((2, 4000, 3))
    th[..., 3] = pa
    s = ri.Samples(th, "test", period=np.pi)
    assert np.std(th[..., 3]) > 1.0  # wrapped: split across +-pi/2
    c = s.centred(-np.pi / 2 + 0.003)  # any reference inside the mode, on either side of the cut
    assert abs(np.std(c[..., 3]) - 0.01) < 0.001
    assert abs(np.mean(c[..., 3]) - (-np.pi / 2)) < 0.001
    assert np.all(ri.split_rhat(c) < 1.01)
    assert np.array_equal(c[..., :3], th[..., :3])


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
    c = s.centred(lap.mean[3])
    rh, es = ri.split_rhat(c), ri.ess(c)
    print(f"NUTS: {s.seconds:.0f} s, {s.evaluations} potential evaluations, {s.divergences} divergences, R-hat {np.round(rh, 4)}, "
          f"ESS {np.round(es)}")
    dm, ratio = compare(c.reshape(-1, 4), lap, "NUTS")
    assert s.divergences == 0
    assert np.all(rh < 1.01) and np.all(es >= 300)
    assert np.all(np.abs(dm) < 0.25) and np.all(np.abs(ratio - 1) < 0.15)


@pytest.mark.slow
def test_emcee_matches_laplace(noisy):
    p, prior, lap = noisy
    s = ri.ensemble(p, prior, lap.mean, lap.cov, walkers=16, steps=700, burn=200, seed=12)
    c = s.centred(lap.mean[3])
    rh, es = ri.split_rhat(c), ri.ess(c)
    print(f"emcee: {s.seconds:.0f} s, {s.evaluations} evaluations, R-hat {np.round(rh, 4)}, ESS {np.round(es)}")
    dm, ratio = compare(c.reshape(-1, 4), lap, "emcee")
    assert np.all(es >= 200)
    assert np.all(np.abs(dm) < 0.3) and np.all(np.abs(ratio - 1) < 0.2)


@pytest.fixture(scope="module")
def amplitudes_on_the_cut(emulator):
    # Amplitudes identify PA mod pi; a truth at PA = pi/2 puts the posterior mode on the cut at +-pi/2.
    truth = TRUTH.copy()
    truth[3] = np.pi / 2
    p = ri.Problem(emulator, ri.Product.AMPLITUDE, truth)
    p.add_noise(7)
    prior = ri.Prior.for_problem(p)
    r = ri.map_fit(p, prior, starts=truth[None, :])
    return p, prior, ri.laplace(p, prior, r.theta)


@pytest.mark.slow
def test_nuts_amplitudes_with_the_mode_on_the_cut(amplitudes_on_the_cut):
    # Same tolerances as the complex-visibility test, on the draws centred at the MAP's PA.
    p, prior, lap = amplitudes_on_the_cut
    s = ri.nuts(p, prior, lap, chains=2, warmup=200, draws=400, seed=13)
    assert s.period == np.pi
    wrapped = s.theta[..., 3]
    split = min(np.mean(wrapped > 0), np.mean(wrapped < 0))
    c = s.centred(lap.mean[3])
    rh, es = ri.split_rhat(c), ri.ess(c)
    print(f"NUTS (amplitudes, PA mode on the cut): {s.seconds:.0f} s, {s.evaluations} potential evaluations, "
          f"{s.divergences} divergences; wrapped draws on the smaller side {split:.2f}; R-hat {np.round(rh, 4)}, "
          f"ESS {np.round(es)}")
    dm, ratio = compare(c.reshape(-1, 4), lap, "NUTS amplitudes")
    assert split > 0.05  # the test does exercise the cut
    assert s.divergences == 0
    assert np.all(rh < 1.01) and np.all(es >= 300)
    assert np.all(np.abs(dm) < 0.25) and np.all(np.abs(ratio - 1) < 0.15)
