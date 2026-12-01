"""Expected posterior widths (information curves) from the Gauss-Newton Fisher at noiseless data.

At noiseless data the residual is zero, so the Gauss-Newton Fisher is the exact Hessian of the -log likelihood there, and
(Fisher + prior Hessian)^-1 is the Laplace covariance an average dataset would give (Cramer-Rao plus the prior's
curvature). Its accuracy as a posterior width is what the SBC runs test (step 8): calibrated at 0.6 Jy and a 1% budget on
the a = 0.94 patch. These widths are local: where an sd approaches the emulator's range the posterior is truncated and
non-Gaussian, and the number only says the data do not constrain that parameter within the range.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import Emulator, Problem, Product
from .fit import Prior, neg_log_posterior


@dataclass
class Width:
    sd: np.ndarray          # a, i (rad), theta_g, PA (rad)
    corr: np.ndarray        # 4 x 4
    n_vis: int
    n_data: int


def expected_width(em: Emulator, product: Product, truth, flux_jy: float = 0.6, sys_frac: float = 0.01,
                   snr_cut: float = 3.0, prior: Prior | None = None, likelihood_only: bool = False) -> Width:
    """sd and correlation of the Laplace approximation at noiseless data (prior Hessian included unless likelihood_only)."""
    p = Problem(em, product, truth, flux_jy=flux_jy, sys_frac=sys_frac, snr_cut=snr_cut)
    if likelihood_only:
        _, _, P = p.loss(np.asarray(truth, dtype=np.float64), grad=False, fisher=True)
    else:
        prior = prior or Prior(a=em.bounds.a, i=em.bounds.i)
        _, _, P = neg_log_posterior(p, prior, truth, fisher=True)
    P = 0.5 * (P + P.T)
    cov = np.linalg.inv(P)
    sd = np.sqrt(np.diag(cov))
    return Width(sd, cov / np.outer(sd, sd), p.n_vis, p.n_data)
