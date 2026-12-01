"""Information curves (raymarcher_infer.info): exact scaling laws the Fisher widths must obey."""

import numpy as np
import pytest

import raymarcher_infer as ri
from raymarcher_infer.info import expected_width
from conftest import TRUTH


@pytest.mark.parametrize("product", list(ri.Product))
def test_thermal_only_widths_scale_as_one_over_flux(emulator, product):
    # With no systematic budget and no SNR cut (the baseline set fixed), every data product's whitened residuals scale
    # with the flux: visibilities and amplitudes as V / sigma, closures through sigma / |V| in their covariance. So the
    # likelihood Fisher scales as flux^2 and each sd as 1 / flux, exactly.
    w1 = expected_width(emulator, product, TRUTH, flux_jy=0.6, sys_frac=0.0, snr_cut=0.0, likelihood_only=True)
    w2 = expected_width(emulator, product, TRUTH, flux_jy=1.2, sys_frac=0.0, snr_cut=0.0, likelihood_only=True)
    assert w1.n_vis == w2.n_vis
    ratio = w1.sd / w2.sd
    print(f"{product.name}: sd(0.6 Jy) / sd(1.2 Jy) = {np.round(ratio, 12)}")
    assert np.all(np.abs(ratio - 2) < 1e-8)
    assert np.allclose(w1.corr, w2.corr, atol=1e-8)


def test_systematic_budget_caps_the_information(emulator):
    # A fractional budget makes sigma >= f |V|, so the SNR of every baseline is at most 1 / f: beyond some flux the widths
    # stop shrinking. Visibilities at 1% budget: 10x the flux narrows the sd by far less than 10x.
    lo = expected_width(emulator, ri.Product.VISIBILITY, TRUTH, flux_jy=0.6, sys_frac=0.01)
    hi = expected_width(emulator, ri.Product.VISIBILITY, TRUTH, flux_jy=6.0, sys_frac=0.01)
    gain = lo.sd / hi.sd
    print(f"visibilities, 1% budget: sd gain from 10x flux {np.round(gain, 3)}")
    assert np.all(gain >= 1 - 1e-9) and np.all(gain < 3)


def test_prior_only_adds_information(emulator):
    w = expected_width(emulator, ri.Product.AMPLITUDE, TRUTH)
    wl = expected_width(emulator, ri.Product.AMPLITUDE, TRUTH, likelihood_only=True)
    assert np.all(w.sd <= wl.sd * (1 + 1e-12))
