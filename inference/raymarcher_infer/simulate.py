"""A fast simulator for amortised inference (step 9): synthetic EHT data on a FIXED baseline set, so every simulation has
the same data vector.

The baseline set is the one a Problem keeps at a reference theta (thermal SNR >= snr_cut there). For any theta the
simulator reproduces Problem's data model exactly (checked by tests/test_simulate.py): the flux scale A(theta) from the
total flux, V = the emulator's visibilities, sigma = hypot(thermal sigma, sys_frac |V|), and complex Gaussian noise of
sigma per component. MODELLING CHOICE: the baseline set does not move with theta (a real array's does not either;
Problem's per-truth SNR cut is a convenience of the likelihood tests).

Network input (features): the data divided by the reference total sigma, as (Re, Im) per baseline for complex visibilities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import Emulator, Problem, Product


@dataclass
class Simulation:
    theta: np.ndarray       # n x 4
    x: np.ndarray           # n x features
    dx: np.ndarray | None   # n x features x 4: d x / d theta of the noiseless part (gradient-augmented training)


class Simulator:
    def __init__(self, em: Emulator, reference_theta, flux_jy: float = 0.6, sys_frac: float = 0.01, snr_cut: float = 3.0):
        self.em, self.flux_jy, self.sys_frac = em, flux_jy, sys_frac
        ref = Problem(em, Product.VISIBILITY, reference_theta, flux_jy=flux_jy, sys_frac=0.0, snr_cut=snr_cut)
        self.uv, self.sigma_thermal, _ = ref.arrays()
        Vref = self.visibilities(reference_theta)[:, 0]
        self.sigma_ref = np.hypot(self.sigma_thermal, sys_frac * np.abs(Vref))
        self.n_vis = len(self.uv)
        self.features = 2 * self.n_vis

    def flux_scale(self, theta) -> float:
        v0 = self.em.visibilities(theta, 1.0, np.zeros((1, 2)))
        if v0 is None:
            raise ValueError("theta outside the emulator's range")
        return self.flux_jy / v0[0, 0].real

    def visibilities(self, theta) -> np.ndarray:
        """n_vis x 5 complex: V and its derivatives in (a, i, theta_g, PA), including A(theta)'s dependence."""
        theta = np.asarray(theta, dtype=np.float64)
        A = self.flux_scale(theta)
        VJ = self.em.visibilities(theta, A, self.uv)
        if VJ is None:
            raise ValueError("theta outside the emulator's range")
        # A(theta) = flux / f0(theta), so dV/dtheta also gets -V d log f0 / dtheta (zero-spacing flux held fixed)
        f0 = self.em.visibilities(theta, 1.0, np.zeros((1, 2)))[0]
        dlogf0 = (f0[1:] / f0[0]).real
        VJ[:, 1:] -= VJ[:, :1] * dlogf0[None, :]
        return VJ

    def sigma(self, V: np.ndarray) -> np.ndarray:
        return np.hypot(self.sigma_thermal, self.sys_frac * np.abs(V))

    def log_likelihood(self, theta, D: np.ndarray) -> float:
        """log p(D | theta) up to a constant, for complex data D (n_vis), sigma depending on theta through the budget."""
        V = self.visibilities(theta)[:, 0]
        s = self.sigma(V)
        return float(-np.sum(np.abs(D - V) ** 2 / (2 * s * s) + 2 * np.log(s)))

    def simulate_with_score(self, theta, rng: np.random.Generator):
        """(features, complex data, score) with score = d log p(D | theta) / d theta (4), exact for this Gaussian
        likelihood: sigma = hypot(thermal, f |V|) depends on theta, so d sigma / d theta = f^2 |V| d|V| / sigma."""
        VJ = self.visibilities(theta)
        V, J = VJ[:, 0], VJ[:, 1:]
        s = self.sigma(V)
        D = V + s * (rng.standard_normal(self.n_vis) + 1j * rng.standard_normal(self.n_vis))
        r = D - V
        absV = np.abs(V)
        dabs = (np.conj(V)[:, None] * J).real / absV[:, None]
        ds = (self.sys_frac**2 * absV / s)[:, None] * dabs
        score = ((np.conj(r)[:, None] * J).real / (s * s)[:, None]).sum(0) \
            + (((np.abs(r) ** 2 / s**3) - 2 / s)[:, None] * ds).sum(0)
        x = np.concatenate([D.real, D.imag]) / np.concatenate([self.sigma_ref, self.sigma_ref])
        return x, D, score

    def simulate(self, theta, rng: np.random.Generator, jacobian: bool = False):
        """(features, d features / d theta of the noiseless data or None) for one theta."""
        VJ = self.visibilities(theta)
        V = VJ[:, 0]
        s = self.sigma(V)
        D = V + s * (rng.standard_normal(self.n_vis) + 1j * rng.standard_normal(self.n_vis))
        x = np.concatenate([D.real, D.imag]) / np.concatenate([self.sigma_ref, self.sigma_ref])
        dx = None
        if jacobian:
            J = VJ[:, 1:]
            dx = np.concatenate([J.real, J.imag]) / np.concatenate([self.sigma_ref, self.sigma_ref])[:, None]
        return x, dx
