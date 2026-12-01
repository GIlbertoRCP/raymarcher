import os
from pathlib import Path

import numpy as np
import pytest

import raymarcher_infer as ri

_REPO = Path(__file__).resolve().parents[2]
# The a = 0.94, i = 60 deg verification patch (raymarcher --emulator-verify --out native/build/diag): a build artifact,
# not committed. RAYMARCHER_TEST_EMULATOR overrides the path.
_DEFAULT = _REPO / "native" / "build" / "diag" / "emulator-verify-125-25.bin"

TRUTH = np.array([0.94, np.radians(60.0), 3.8, 0.4])


@pytest.fixture(scope="session")
def emulator():
    path = Path(os.environ.get("RAYMARCHER_TEST_EMULATOR", _DEFAULT))
    if not path.exists():
        pytest.skip(f"test emulator not found at {path} (build it with raymarcher --emulator-verify --out native/build/diag)")
    return ri.Emulator(path)


@pytest.fixture(scope="session")
def problems(emulator):
    return {p: ri.Problem(emulator, p, TRUTH) for p in ri.Product}
