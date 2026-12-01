"""Priors, multi-start L-BFGS MAP fits and the Laplace approximation.

Prior (MODELLING CHOICES, stated wherever posteriors are shown):
- spin a uniform on [a_lo, a_hi] (by default the emulator's spin range);
- inclination isotropic, p(i) proportional to sin i, truncated to [i_lo, i_hi] (by default the emulator's range);
- theta_g uniform on [theta_lo, theta_hi] micro-arcseconds per M (default 1.5-6; the emulator's q grid covers <= 6);
- PA uniform on the circle (the likelihood is 2 pi periodic in PA).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from .core import Problem, Product


def wrap_pa(pa, period: float = 2 * np.pi):
    """PA into (-period / 2, period / 2]."""
    h = period / 2
    return h - np.mod(h - np.asarray(pa, dtype=np.float64), period)


def pa_period(product: Product) -> float:
    """
    The period in PA that the data can identify. Amplitudes and log closure amplitudes are unchanged by a 180 degree
    rotation of a real sky (|V(-u)| = |V(u)|), so for them PA and PA + pi fit equally well: the posterior has two exact
    modes, and PA is reported modulo pi. Complex visibilities and closure phases (which change sign) identify PA mod 2 pi.
    """
    return np.pi if Product(product) in (Product.AMPLITUDE, Product.LOG_CLOSURE_AMP) else 2 * np.pi


@dataclass(frozen=True)
class Prior:
    a: tuple[float, float]
    i: tuple[float, float]
    theta_g: tuple[float, float] = (1.5, 6.0)

    @classmethod
    def for_problem(cls, problem: Problem, theta_g=(1.5, 6.0)) -> "Prior":
        b = problem.emulator.bounds
        return cls(a=b.a, i=b.i, theta_g=theta_g)

    def lower(self) -> np.ndarray:
        return np.array([self.a[0], self.i[0], self.theta_g[0], -np.inf])

    def upper(self) -> np.ndarray:
        return np.array([self.a[1], self.i[1], self.theta_g[1], np.inf])

    def inside(self, theta) -> bool:
        t = np.asarray(theta)
        return bool(np.all(t[:3] >= self.lower()[:3]) and np.all(t[:3] <= self.upper()[:3]))

    def neg_log(self, theta):
        """(-log prior up to a constant, its gradient, its Hessian); +inf outside the support."""
        t = np.asarray(theta, dtype=np.float64)
        if not self.inside(t):
            return np.inf, np.full(4, np.nan), np.full((4, 4), np.nan)
        s, c = np.sin(t[1]), np.cos(t[1])
        g = np.array([0.0, -c / s, 0.0, 0.0])
        H = np.zeros((4, 4))
        H[1, 1] = 1.0 / (s * s)
        return -np.log(s), g, H

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """n draws from the prior."""
        a = rng.uniform(*self.a, n)
        ci = rng.uniform(np.cos(self.i[1]), np.cos(self.i[0]), n)
        th = rng.uniform(*self.theta_g, n)
        pa = rng.uniform(-np.pi, np.pi, n)
        return np.column_stack([a, np.arccos(ci), th, pa])


def neg_log_posterior(problem: Problem, prior: Prior, theta, fisher: bool = False):
    """(-log posterior up to a constant, gradient, Gauss-Newton precision or None)."""
    lp, gp, Hp = prior.neg_log(theta)
    if not np.isfinite(lp):
        return np.inf, np.full(4, np.nan), (np.full((4, 4), np.nan) if fisher else None)
    L, g, F = problem.loss(theta, grad=True, fisher=fisher)
    return L + lp, g + gp, ((F + Hp) if fisher else None)


@dataclass
class MapResult:
    theta: np.ndarray        # the best maximum, PA wrapped to the period the data identify (pa_period)
    value: float             # -log posterior there
    starts: np.ndarray       # starting points
    ends: np.ndarray         # each start's optimum
    values: np.ndarray       # each start's -log posterior
    converged: np.ndarray    # scipy's success flag per start
    evaluations: int = 0
    extra: dict = field(default_factory=dict)


def map_fit(problem: Problem, prior: Prior, n_starts: int = 16, seed: int = 0, starts: np.ndarray | None = None,
            gtol: float = 1e-8, maxiter: int = 500, screen_iter: int | None = 15, keep: int = 3) -> MapResult:
    """
    Multi-start L-BFGS-B on the -log posterior; starts drawn from the prior unless given.

    The posterior is multimodal in PA and theta_g (a wrong PA basin 70-160 deg away, often with too small a theta_g): with
    4 full starts, 14 of 200 SBC datasets had every start stuck (2026-11-24). So the starts are screened: each runs
    screen_iter L-BFGS iterations, and the keep best are run to convergence (screen_iter=None runs every start fully).
    """
    rng = np.random.default_rng(seed)
    S = prior.sample(rng, n_starts) if starts is None else np.atleast_2d(np.asarray(starts, dtype=np.float64))
    bounds = list(zip(prior.lower(), prior.upper()))
    bounds = [(lo if np.isfinite(lo) else None, hi if np.isfinite(hi) else None) for lo, hi in bounds]
    count = [0]
    period = pa_period(problem.product)

    def f(t):
        count[0] += 1
        v, g, _ = neg_log_posterior(problem, prior, t)
        if not np.isfinite(v):
            return 1e300, np.zeros(4)
        return v, g

    def run(s, iters):
        return minimize(f, s, jac=True, method="L-BFGS-B", bounds=bounds, options={"gtol": gtol, "ftol": 1e-15, "maxiter": iters})

    if screen_iter is not None and len(S) > keep:
        screened = [run(s, screen_iter) for s in S]
        order = np.argsort([r.fun for r in screened])[:keep]
        polish = [screened[k].x for k in order]
    else:
        polish = list(S)
    ends, values, ok = [], [], []
    for s in polish:
        r = run(s, maxiter)
        x = r.x.copy()
        x[3] = wrap_pa(x[3], period)
        ends.append(x)
        values.append(r.fun)
        ok.append(r.success)
    ends, values = np.array(ends), np.array(values)
    best = int(np.argmin(values))
    return MapResult(ends[best], float(values[best]), S, ends, values, np.array(ok), count[0])


@dataclass
class Laplace:
    mean: np.ndarray
    cov: np.ndarray

    @property
    def sd(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def corr(self) -> np.ndarray:
        s = self.sd
        return self.cov / np.outer(s, s)


def laplace(problem: Problem, prior: Prior, theta_map) -> Laplace:
    """
    Gaussian approximation at the MAP: precision = Gauss-Newton Fisher of the likelihood + the prior's Hessian. The
    Gauss-Newton Fisher drops the residual-curvature term, exact at zero residual (a labelled approximation). Prior
    truncation is ignored, so near a prior edge the Laplace sd is not the posterior's.
    """
    _, _, P = neg_log_posterior(problem, prior, theta_map, fisher=True)
    P = 0.5 * (P + P.T)
    cov = np.linalg.inv(P)
    return Laplace(np.asarray(theta_map, dtype=np.float64).copy(), 0.5 * (cov + cov.T))
