"""The SBC machinery on models whose posterior is known exactly: it must pass a calibrated posterior and fail a wrong one."""

import numpy as np

from raymarcher_infer.sbc import circular_offsets, rank_interval, ranks_of, summarise

NAMES = ["x0", "x1", "x2", "phi"]


def run(n, s, sd_scale=1.0, shift=0.0, seed=0, L=199):
    # theta_j ~ N(0, 1) for j < 3, y = theta + N(0, s^2): posterior N(y / (1 + s^2), s^2 / (1 + s^2)), exact.
    # phi uniform on the circle, y = phi + N(0, 0.1^2): posterior N(y, 0.1^2) wrapped (exact up to the wrapped tails).
    rng = np.random.default_rng(seed)
    ranks = []
    for _ in range(n):
        th = np.concatenate([rng.standard_normal(3), [rng.uniform(-np.pi, np.pi)]])
        y = th + np.concatenate([s * rng.standard_normal(3), [0.1 * rng.standard_normal()]])
        m = np.concatenate([y[:3] / (1 + s * s), [y[3]]]) + shift
        sd = np.concatenate([np.full(3, s / np.sqrt(1 + s * s)), [0.1]]) * sd_scale
        draws = m + sd * rng.standard_normal((L, 4))
        draws[:, 3] = np.pi - np.mod(np.pi - draws[:, 3], 2 * np.pi)
        ranks.append(ranks_of(draws, th, circular={3: 2 * np.pi}))
    return summarise(np.array(ranks), L, NAMES)


def test_calibrated_posterior_passes():
    rep = run(1000, 0.5)
    print("ranks p", rep.rank_p, "coverage", rep.coverage.ravel())
    assert rep.passed


def test_overconfident_posterior_fails():
    rep = run(1000, 0.5, sd_scale=0.7)
    assert not rep.passed
    assert np.all(rep.coverage[:, 0] < 0.6)  # 68% intervals cover about 0.52 at 0.7 x the sd


def test_biased_posterior_fails():
    rep = run(1000, 0.5, shift=0.3)
    assert not np.any(rep.rank_pass[:3])


def test_circular_offsets_handle_the_cut():
    d = np.array([np.pi - 0.01, -np.pi + 0.01, np.pi - 0.02])
    off, t = circular_offsets(d, -np.pi + 0.005, 2 * np.pi)
    assert np.all(np.abs(off) < 0.03) and abs(t) < 0.03


def test_bins_must_divide_ranks():
    import pytest

    with pytest.raises(ValueError):
        summarise(np.zeros((10, 1), dtype=int), 100, ["x"])
    with pytest.raises(ValueError):
        rank_interval(99, 0.95)
    assert rank_interval(199, 0.95) == (5, 194) and rank_interval(199, 0.68) == (32, 167)
