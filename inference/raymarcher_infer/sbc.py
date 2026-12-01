"""Simulation-based calibration (Talts et al. 2018) and interval coverage, with their pass/fail bands.

For each dataset: draw theta* from the prior, simulate data, draw L posterior samples, and record the rank of theta* among
them per parameter (0 .. L). With a calibrated posterior the ranks are uniform; the coverage of central credible intervals
equals their level. The bands are fixed before any run, with family-wise error rates split over the tests (Bonferroni), so a calibrated
posterior fails the whole report with probability at most p_min + alpha:
- ranks: chi-square test of B equal-width bins against uniform, pass if p >= p_min / k (k parameters);
- coverage of the central 68% and 95% intervals: pass if the observed count lies inside the two-sided binomial band
  with tail probability alpha / (2 k m) at each end (m levels).
Coverage is defined on the ranks (rank_interval), so it is exact under calibration for any L.
PA is circular: its rank is taken on the offset from the posterior's circular mean, wrapped to the period
the data identify, so the cut of the circle never falls inside the posterior.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import binom, chi2

from .fit import wrap_pa


def circular_offsets(draws: np.ndarray, truth: float, period: float):
    """(draws, truth) as offsets from the draws' circular mean, wrapped to (-period/2, period/2]."""
    ang = draws * (2 * np.pi / period)
    centre = np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))) * period / (2 * np.pi)
    return wrap_pa(draws - centre, period), float(wrap_pa(truth - centre, period))


def ranks_of(draws: np.ndarray, truth: np.ndarray, circular: dict[int, float] | None = None) -> np.ndarray:
    """
    draws: L x k posterior samples, truth: k. The rank of the truth per parameter: the number of draws below it (0 .. L;
    draws are continuous, so ties have probability zero). circular maps a parameter index to its period.
    """
    L, k = draws.shape
    ranks = np.zeros(k, dtype=int)
    for j in range(k):
        d, t = draws[:, j], float(truth[j])
        if circular and j in circular:
            d, t = circular_offsets(d, t, circular[j])
        ranks[j] = int(np.sum(d < t))
    return ranks


def rank_interval(L: int, level: float) -> tuple[int, int]:
    """
    The central level interval in rank: the truth is covered when r_lo <= rank <= r_hi, which happens with probability
    exactly level under calibration (ranks uniform on 0 .. L). Intervals read off L draws by quantile cover less than
    their level (about 93.5% for a nominal 95% at L = 99), so coverage is defined on ranks instead. Needs
    (1 - level)(L + 1) / 2 to be an integer (L = 199 for 68% and 95%).
    """
    cut = (1 - level) * (L + 1) / 2
    if abs(cut - round(cut)) > 1e-9:
        raise ValueError(f"(1 - {level}) (L + 1) / 2 must be an integer; L = {L}")
    c = int(round(cut))
    return c, L - c


@dataclass
class SbcReport:
    names: list[str]
    L: int
    n: int
    bins: int
    p_min: float
    alpha: float
    levels: tuple
    rank_hist: np.ndarray        # k x bins
    rank_p: np.ndarray           # k
    coverage: np.ndarray         # k x levels, fraction
    band: np.ndarray             # levels x 2, fraction bounds
    rank_pass: np.ndarray        # k
    coverage_pass: np.ndarray    # k x levels
    extra: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return bool(np.all(self.rank_pass) and np.all(self.coverage_pass))

    def to_dict(self) -> dict:
        out = {"datasets": self.n, "posterior_draws": self.L, "rank_bins": self.bins,
               "rank_p_min_family": self.p_min, "coverage_alpha_family": self.alpha, "pass": self.passed, "parameters": {}}
        for j, name in enumerate(self.names):
            out["parameters"][name] = {
                "rank_histogram": self.rank_hist[j].tolist(),
                "rank_chi2_p": float(self.rank_p[j]),
                "rank_pass": bool(self.rank_pass[j]),
                "coverage": {f"{int(round(100 * lev))}%": {"observed": float(self.coverage[j, l]),
                                                           "band": [float(self.band[l, 0]), float(self.band[l, 1])],
                                                           "pass": bool(self.coverage_pass[j, l])}
                             for l, lev in enumerate(self.levels)},
            }
        out.update(self.extra)
        return out


def summarise(ranks: np.ndarray, L: int, names, bins: int = 10, p_min: float = 0.01, alpha: float = 0.01,
              levels=(0.68, 0.95)) -> SbcReport:
    """ranks: n x k in 0..L. Applies the fixed bands described in the module docstring; coverage from rank_interval."""
    n, k = ranks.shape
    m = len(levels)
    p_test, a_test = p_min / k, alpha / (k * m)
    if (L + 1) % bins:
        raise ValueError("L + 1 must be a multiple of the number of bins, so every bin holds the same number of ranks")
    hist = np.stack([np.bincount(ranks[:, j] * bins // (L + 1), minlength=bins) for j in range(k)])
    expected = n / bins
    stat = ((hist - expected) ** 2 / expected).sum(1)
    p = chi2.sf(stat, bins - 1)
    cov = np.stack([np.mean((ranks >= lo) & (ranks <= hi), axis=0) for lo, hi in (rank_interval(L, lev) for lev in levels)],
                   axis=1)
    band = np.array([[binom.ppf(a_test / 2, n, lev) / n, binom.isf(a_test / 2, n, lev) / n] for lev in levels])
    cov_pass = (cov >= band[None, :, 0]) & (cov <= band[None, :, 1])
    return SbcReport(list(names), L, n, bins, p_min, alpha, tuple(levels), hist, p, cov, band, p >= p_test, cov_pass,
                     {"rank_p_per_test": p_test, "coverage_alpha_per_test": a_test})
