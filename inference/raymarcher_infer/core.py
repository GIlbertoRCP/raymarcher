"""Emulator and Problem: numpy views of the C API.

Parameters theta = (a, i, theta_g, PA): spin, inclination in rad, angular size in micro-arcseconds per M, position angle
in rad in the convention of native/src/obs.h (counter-clockwise from +east, NOT the astronomical east-of-north angle).
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np

from ._lib import check, lib

_D = ctypes.POINTER(ctypes.c_double)


def _ptr(x: np.ndarray):
    return x.ctypes.data_as(_D)


class Product(IntEnum):
    VISIBILITY = 0
    AMPLITUDE = 1
    CLOSURE_PHASE = 2
    LOG_CLOSURE_AMP = 3


@dataclass(frozen=True)
class Bounds:
    a: tuple[float, float]
    i: tuple[float, float]  # rad
    nodes: tuple[int, int]


class Emulator:
    """A saved (a, i) emulator table (raymarcher --emulator-build or --emulator-verify)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        h = lib.rm_emulator_load(str(self.path).encode())
        if not h:
            raise RuntimeError(lib.rm_last_error().decode(errors="replace"))
        self._h = ctypes.c_void_p(h)
        b = np.zeros(4)
        n = (ctypes.c_int * 2)()
        check(lib.rm_emulator_bounds(self._h, _ptr(b), n))
        self.bounds = Bounds((b[0], b[1]), (b[2], b[3]), (n[0], n[1]))

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            lib.rm_emulator_free(h)
            self._h = None

    def visibilities(self, theta, A: float, uv: np.ndarray) -> np.ndarray | None:
        """n x 5 complex (value, d/da, d/di, d/dtheta_g, d/dPA) at baselines uv (n x 2, wavelengths); None outside range."""
        th = np.ascontiguousarray(theta, dtype=np.float64)
        uv = np.ascontiguousarray(uv, dtype=np.float64).reshape(-1, 2)
        out = np.zeros((uv.shape[0], 5), dtype=np.complex128)
        st = check(lib.rm_emulator_eval(self._h, _ptr(th), A, _ptr(uv), uv.shape[0], out.ctypes.data_as(_D)))
        return None if st == 1 else out


class Problem:
    """
    A synthetic EHT 2017 M87 problem on an emulator: noiseless data from the emulator at truth, baselines with thermal
    SNR >= snr_cut, a fractional systematic budget sys_frac (a modelling choice), total flux flux_jy fixed (the flux
    scale A is not fitted). The loss is the negative log likelihood up to a constant.
    """

    def __init__(self, emulator: Emulator, product: Product, truth, flux_jy: float = 0.6, sys_frac: float = 0.01,
                 snr_cut: float = 3.0):
        self.emulator = emulator  # keeps the table alive
        self.product = Product(product)
        self.truth = np.array(truth, dtype=np.float64)
        h = lib.rm_problem_create(emulator._h, int(self.product), _ptr(self.truth), flux_jy, sys_frac, snr_cut)
        if not h:
            raise RuntimeError(lib.rm_last_error().decode(errors="replace"))
        self._h = ctypes.c_void_p(h)
        counts = (ctypes.c_int * 3)()
        A = ctypes.c_double()
        check(lib.rm_problem_info(self._h, counts, ctypes.byref(A)))
        self.n_vis, self.n_closure_phases, self.n_log_closure_amps = counts[0], counts[1], counts[2]
        self.A = A.value

    def __del__(self):
        h = getattr(self, "_h", None)
        if h:
            lib.rm_problem_free(h)
            self._h = None

    @property
    def n_data(self) -> int:
        """Real data values: 2 per visibility, 1 per amplitude, 1 per independent closure."""
        return {Product.VISIBILITY: 2 * self.n_vis, Product.AMPLITUDE: self.n_vis,
                Product.CLOSURE_PHASE: self.n_closure_phases,
                Product.LOG_CLOSURE_AMP: self.n_log_closure_amps}[self.product]

    def arrays(self):
        """(uv n x 2, sigma n, data n complex)."""
        uv = np.zeros((self.n_vis, 2))
        sigma = np.zeros(self.n_vis)
        data = np.zeros(self.n_vis, dtype=np.complex128)
        check(lib.rm_problem_arrays(self._h, _ptr(uv), _ptr(sigma), data.ctypes.data_as(_D)))
        return uv, sigma, data

    def set_data(self, data: np.ndarray) -> None:
        d = np.ascontiguousarray(data, dtype=np.complex128)
        if d.shape != (self.n_vis,):
            raise ValueError(f"data must have shape ({self.n_vis},)")
        check(lib.rm_problem_set_data(self._h, d.ctypes.data_as(_D)))

    def add_noise(self, seed: int) -> None:
        check(lib.rm_problem_add_noise(self._h, seed))

    def loss(self, theta, grad: bool = True, fisher: bool = False):
        """(loss, gradient (4) or None, Gauss-Newton Fisher (4 x 4) or None); loss = +inf outside the emulator."""
        th = np.ascontiguousarray(theta, dtype=np.float64)
        L = ctypes.c_double()
        g = np.zeros(4) if grad else None
        F = np.zeros((4, 4)) if fisher else None
        st = check(lib.rm_problem_loss(self._h, _ptr(th), ctypes.byref(L), _ptr(g) if grad else None,
                                       _ptr(F) if fisher else None))
        if st == 1:
            return np.inf, (np.full(4, np.nan) if grad else None), (np.full((4, 4), np.nan) if fisher else None)
        return L.value, g, F
