"""ctypes binding of the raymarcher_infer C API (native/src/infer_capi.cpp).

The library is found through the RAYMARCHER_INFER_LIB environment variable, else at the CMake Release output
native/build/Release/raymarcher_infer.dll (or the platform's equivalent) relative to the repository root.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

API_VERSION = 2

_REPO = Path(__file__).resolve().parents[2]


def _default_path() -> Path:
    name = {"win32": "raymarcher_infer.dll", "darwin": "libraymarcher_infer.dylib"}.get(sys.platform, "libraymarcher_infer.so")
    for sub in ("build/Release", "build"):
        p = _REPO / "native" / sub / name
        if p.exists():
            return p
    return _REPO / "native" / "build" / "Release" / name


def _load() -> ctypes.CDLL:
    path = Path(os.environ.get("RAYMARCHER_INFER_LIB", _default_path()))
    if not path.exists():
        raise OSError(f"raymarcher_infer library not found at {path}; build it with "
                      "cmake --build native/build --config Release --target raymarcher_infer")
    lib = ctypes.CDLL(str(path))
    P, D, I = ctypes.c_void_p, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    sigs = {
        "rm_last_error": ([], ctypes.c_char_p),
        "rm_api_version": ([], ctypes.c_int),
        "rm_emulator_load": ([ctypes.c_char_p], P),
        "rm_emulator_free": ([P], None),
        "rm_emulator_bounds": ([P, D, I], ctypes.c_int),
        "rm_emulator_eval": ([P, D, ctypes.c_double, D, ctypes.c_int, D], ctypes.c_int),
        "rm_problem_create": ([P, ctypes.c_int, D, ctypes.c_double, ctypes.c_double, ctypes.c_double], P),
        "rm_problem_free": ([P], None),
        "rm_problem_info": ([P, I, D], ctypes.c_int),
        "rm_problem_arrays": ([P, D, D, D], ctypes.c_int),
        "rm_problem_set_data": ([P, D], ctypes.c_int),
        "rm_problem_add_noise": ([P, ctypes.c_ulonglong], ctypes.c_int),
        "rm_problem_loss": ([P, D, D, D, D], ctypes.c_int),
    }
    for name, (args, res) in sigs.items():
        f = getattr(lib, name)
        f.argtypes = args
        f.restype = res
    if lib.rm_api_version() != API_VERSION:
        raise OSError(f"{path} has API version {lib.rm_api_version()}, this package expects {API_VERSION}")
    return lib


lib = _load()


def check(status: int) -> int:
    """Raises on a negative status (an error); returns 0 or 1 (outside the emulator's range) unchanged."""
    if status < 0:
        raise RuntimeError(lib.rm_last_error().decode(errors="replace"))
    return status
