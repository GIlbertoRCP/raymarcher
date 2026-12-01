"""Posterior sampling: NUTS (Pyro, full mass matrix) and an emcee cross-check, with split R-hat and ESS.

NUTS runs on unconstrained coordinates z: the bounded a, i and theta_g through a scaled logistic map onto their prior
intervals (with its log-Jacobian), PA unchanged. The likelihood is periodic in PA and its prior is uniform on the circle,
so the density in z_PA is periodic; draws are wrapped to the period the data identify (fit.pa_period). For the
amplitude products the two exact PA modes are copies, so a chain in either one represents the posterior mod pi.
Chains run one after another in this process (the C library handles are not shared across processes).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .core import Problem
from .fit import Prior, neg_log_posterior, pa_period, wrap_pa


class Transform:
    """theta = (lo + (hi - lo) sigmoid(z_k) for a, i, theta_g; z_PA) and the log-Jacobian log |d theta / d z|."""

    def __init__(self, prior: Prior):
        self.lo = np.array([prior.a[0], prior.i[0], prior.theta_g[0]])
        self.hi = np.array([prior.a[1], prior.i[1], prior.theta_g[1]])

    def to_theta(self, z):
        z = np.asarray(z, dtype=np.float64)
        s = 1 / (1 + np.exp(-z[:3]))
        return np.concatenate([self.lo + (self.hi - self.lo) * s, z[3:4]])

    def to_z(self, theta):
        t = np.asarray(theta, dtype=np.float64)
        u = (t[:3] - self.lo) / (self.hi - self.lo)
        return np.concatenate([np.log(u) - np.log1p(-u), t[3:4]])

    def jacobian(self, z):
        """(d theta / d z (4, diagonal), log |det|, d log |det| / d z)."""
        z = np.asarray(z, dtype=np.float64)
        s = 1 / (1 + np.exp(-z[:3]))
        d = np.concatenate([(self.hi - self.lo) * s * (1 - s), [1.0]])
        # log s = -log(1 + e^-z), log(1 - s) = -log(1 + e^z): finite for any z (s rounds to 0 or 1 beyond |z| ~ 37)
        logdet = float(np.sum(np.log(self.hi - self.lo) - np.logaddexp(0, -z[:3]) - np.logaddexp(0, z[:3])))
        dlog = np.concatenate([1 - 2 * s, [0.0]])
        return d, logdet, dlog


def potential(problem: Problem, prior: Prior, T: Transform, z):
    """U(z) = -log posterior(theta(z)) - log |d theta / d z| and dU/dz; +inf outside the emulator."""
    theta = T.to_theta(z)
    v, g, _ = neg_log_posterior(problem, prior, theta)
    d, logdet, dlog = T.jacobian(z)
    if not np.isfinite(v):
        return np.inf, np.zeros(4)
    return v - logdet, g * d - dlog


class _Potential(torch.autograd.Function):
    """U in whitened coordinates w, z = z0 + L w (an affine map, so its constant log-Jacobian is dropped)."""

    @staticmethod
    def forward(ctx, w, problem, prior, T, z0, L):
        z = z0 + L @ w.detach().numpy()
        U, g = potential(problem, prior, T, z)
        ctx.save_for_backward(torch.as_tensor(L.T @ g, dtype=w.dtype))
        return w.new_tensor(U)

    @staticmethod
    def backward(ctx, grad_out):
        (g,) = ctx.saved_tensors
        return grad_out * g, None, None, None, None, None


@dataclass
class Samples:
    theta: np.ndarray       # chains x draws x 4, PA wrapped to (-period / 2, period / 2]
    method: str
    divergences: int = 0
    evaluations: int = 0
    seconds: float = 0.0
    period: float = 2 * np.pi   # the PA period the data identify (fit.pa_period)

    def flat(self) -> np.ndarray:
        return self.theta.reshape(-1, 4)

    def centred(self, pa_ref: float) -> np.ndarray:
        """
        theta with PA as pa_ref + its offset from pa_ref wrapped to the period: a copy with no cut inside the posterior
        (for a mode near +-period / 2 the wrapped draws split across the cut, which ruins means, sds, R-hat and ESS).
        Take pa_ref from the MAP. For the amplitude products this also folds the two exact modes, PA and PA + pi, into one.
        """
        out = self.theta.copy()
        out[..., 3] = pa_ref + wrap_pa(out[..., 3] - pa_ref, self.period)
        return out


def nuts(problem: Problem, prior: Prior, laplace_fit, chains: int = 2, warmup: int = 300, draws: int = 500, seed: int = 0,
         target_accept: float = 0.8, max_tree_depth: int = 8) -> Samples:
    """
    NUTS with a dense (full) mass matrix adapted in warm-up. The posterior widths differ by orders of magnitude between
    parameters, so NUTS runs in coordinates whitened by the Laplace approximation (laplace_fit, a fit.Laplace): z = z_MAP
    + L w with L L^T the Laplace covariance mapped to z. The posterior in w is then near N(0, I), and the adapted mass
    matrix corrects what is left. Each chain starts at the MAP (w = 0).
    """
    import time

    from pyro.infer.mcmc import MCMC, NUTS
    import pyro

    T = Transform(prior)
    zc = T.to_z(laplace_fit.mean)
    d = T.jacobian(zc)[0]
    cov_z = laplace_fit.cov / np.outer(d, d)
    L = np.linalg.cholesky(0.5 * (cov_z + cov_z.T))
    count = [0]

    def U(params):
        count[0] += 1
        return _Potential.apply(params["w"], problem, prior, T, zc, L)

    out, div = [], 0
    t0 = time.perf_counter()
    for c in range(chains):
        pyro.set_rng_seed(seed + c)
        kernel = NUTS(potential_fn=U, full_mass=True, target_accept_prob=target_accept, max_tree_depth=max_tree_depth)
        mcmc = MCMC(kernel, num_samples=draws, warmup_steps=warmup, initial_params={"w": torch.zeros(4, dtype=torch.float64)},
                    disable_progbar=True)
        mcmc.run()
        z = zc + mcmc.get_samples()["w"].numpy() @ L.T
        th = np.array([T.to_theta(zi) for zi in z])
        th[:, 3] = wrap_pa(th[:, 3], pa_period(problem.product))
        out.append(th)
        d = mcmc.diagnostics().get("divergences", {})
        div += sum(len(v) for v in d.values())
    return Samples(np.array(out), "NUTS", div, count[0], time.perf_counter() - t0, pa_period(problem.product))


def ensemble(problem: Problem, prior: Prior, init_mean, init_cov, walkers: int = 16, steps: int = 600, burn: int = 200,
             seed: int = 0) -> Samples:
    """
    emcee's affine-invariant ensemble (no gradients), walkers started from N(init_mean, init_cov) (e.g. the Laplace
    approximation). Returned as walkers x (steps - burn) x 4.
    """
    import time

    import emcee

    rng = np.random.default_rng(seed)
    count = [0]
    period = pa_period(problem.product)

    def log_prob(t):
        count[0] += 1
        v, _, _ = neg_log_posterior(problem, prior, t)
        return -v if np.isfinite(v) else -np.inf

    p0 = rng.multivariate_normal(init_mean, init_cov, size=walkers)
    t0 = time.perf_counter()
    s = emcee.EnsembleSampler(walkers, 4, log_prob)
    s.random_state = np.random.RandomState(int(rng.integers(2**31))).get_state()  # emcee 3.1 has no seed argument
    s.run_mcmc(p0, steps, progress=False)
    chain = s.get_chain()[burn:].transpose(1, 0, 2).copy()  # walkers x draws x 4
    chain[..., 3] = wrap_pa(chain[..., 3], period)
    return Samples(chain, "emcee", 0, count[0], time.perf_counter() - t0, period)


def _autocorr(x: np.ndarray) -> np.ndarray:
    n = x.size
    f = np.fft.rfft(x - x.mean(), 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    return ac / ac[0] if ac[0] > 0 else np.zeros(n)


def split_rhat(chains: np.ndarray) -> np.ndarray:
    """Split R-hat per parameter (Gelman et al., BDA3 eq. 11.4, on half chains), chains x draws x k."""
    c, n, k = chains.shape
    h = n // 2
    x = np.concatenate([chains[:, :h], chains[:, h:2 * h]], axis=0)
    mean = x.mean(1)
    W = x.var(1, ddof=1).mean(0)
    B = h * mean.var(0, ddof=1)
    var = (h - 1) / h * W + B / h
    return np.sqrt(var / W)


def ess(chains: np.ndarray) -> np.ndarray:
    """Effective sample size per parameter (Geyer's initial positive sequence on the chain-averaged autocorrelation)."""
    c, n, k = chains.shape
    out = np.zeros(k)
    for j in range(k):
        rho = np.mean([_autocorr(chains[i, :, j]) for i in range(c)], axis=0)
        # tau = -1 + 2 sum_m (rho_2m + rho_2m+1) over the initial run of positive pairs
        total, m = 0.0, 0
        while 2 * m + 1 < n:
            pair = rho[2 * m] + rho[2 * m + 1]
            if pair <= 0:
                break
            total += pair
            m += 1
        out[j] = c * n / max(-1 + 2 * total, 1e-12)
    return out
