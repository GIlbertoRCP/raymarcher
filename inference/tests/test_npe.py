"""Step 9 machinery: TARP on posteriors known exactly, and NPE on a toy linear-Gaussian problem with a known posterior."""

import numpy as np
import pytest

from raymarcher_infer.npe import NPE, tarp


def toy(n, rng, s=0.1):
    # theta uniform in [-1, 1]^4, x = (theta, theta^2 / 2) + noise with sd s: the posterior of each theta_k is close to
    # N(x_k, s^2) truncated to [-1, 1] (the x^2 features add little at s = 0.1).
    th = rng.uniform(-1, 1, (n, 4))
    x = np.concatenate([th, th**2 / 2], axis=1) + s * rng.standard_normal((n, 8))
    return th, x


def test_tarp_passes_exact_and_fails_overconfident():
    # Conjugate: theta ~ N(0, 1), x = theta + N(0, s^2), posterior N(x / (1 + s^2), s^2 / (1 + s^2)) exactly.
    rng = np.random.default_rng(0)
    n, L, s = 2000, 200, 0.3
    truths = rng.standard_normal((n, 4))
    obs = truths + s * rng.standard_normal((n, 4))
    m, sd = obs / (1 + s * s), s / np.sqrt(1 + s * s)
    exact = m[:, None, :] + sd * rng.standard_normal((n, L, 4))
    narrow = m[:, None, :] + 0.5 * sd * rng.standard_normal((n, L, 4))
    lo, hi = -3 * np.ones(4), 3 * np.ones(4)
    _, p_exact, d_exact = tarp(exact, truths, lo, hi, rng)
    _, p_narrow, d_narrow = tarp(narrow, truths, lo, hi, rng)
    print(f"TARP exact: KS p {p_exact:.3f}, max |ECP - alpha| {d_exact:.3f}; half-width: p {p_narrow:.1e}, {d_narrow:.3f}")
    assert p_exact > 1e-3 and d_exact < 0.05
    assert p_narrow < 1e-6 and d_narrow > 0.1


@pytest.mark.slow
def test_npe_learns_a_known_posterior():
    rng = np.random.default_rng(1)
    th, x = toy(20000, rng)
    m = NPE(8, centre=np.zeros(4), half_width=np.ones(4), x_mean=x.mean(0), x_sd=x.std(0), seed=0)
    r = m.fit(x, th, epochs=60, seed=0)
    th_t, x_t = toy(300, rng)
    sd = np.array([m.sample(xi, 400).std(0) for xi in x_t])
    inner = np.all(np.abs(th_t) < 0.6, axis=1)  # away from the box edges the posterior sd is 0.1
    ratio = np.median(sd[inner], axis=0) / 0.1
    print(f"toy NPE: {r.epochs} epochs (best {r.best_epoch}), {r.seconds:.0f} s; posterior sd / exact {np.round(ratio, 3)}")
    assert np.all(np.abs(ratio - 1) < 0.15)
