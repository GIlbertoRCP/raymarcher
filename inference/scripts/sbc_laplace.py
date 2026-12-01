"""Phase 4 step 8 dry run: simulation-based calibration of the Laplace approximation on an emulator.

    inference/.venv/Scripts/python inference/scripts/sbc_laplace.py --emulator native/build/diag/emulator-verify-125-25.bin
        --product visibility --datasets 200 --out validation/results/sbc-laplace-patch-visibility.json

Per dataset (seed = base seed + index): theta* from the prior (the emulator's range in a and i; see fit.Prior), synthetic
EHT 2017 M87 data from the emulator at theta* (0.6 Jy, thermal SNR >= 3, 1% systematic budget) plus Gaussian noise,
a multi-start L-BFGS MAP (starts from the prior, never from theta*), the Laplace approximation, L = 199 draws from it
truncated to the prior's support, and the rank of theta* among them. Bands: raymarcher_infer.sbc.

Labelled limitations:
- The data come from the emulator itself, so this calibrates the inference, not the forward model.
- The noise budget and the SNR cut are evaluated at the noiseless data at theta*, so sigma depends on theta* and the
  likelihood used in the fit omits that dependence (its effect is second order at a 1% budget).
- On a patch the prior is narrow; the full table's prior is the real test.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import raymarcher_infer as ri  # noqa: E402
from raymarcher_infer.sbc import ranks_of, summarise  # noqa: E402

PRODUCTS = {"visibility": ri.Product.VISIBILITY, "amplitude": ri.Product.AMPLITUDE,
            "closure-phase": ri.Product.CLOSURE_PHASE, "log-closure-amp": ri.Product.LOG_CLOSURE_AMP}
NAMES = ["spin", "inclination", "theta_g", "position angle"]


def fit_seed(seed: int) -> int:
    """The MAP starts' seed: a stream independent of the one that draws theta* (default_rng(seed)). Before 2026-11-25 the
    starts used default_rng(seed) too, so the first start had exactly the true spin (runs 1 and 2; see the plan doc)."""
    return int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])


def truncated_draws(rng, lap: ri.Laplace, prior: ri.Prior, L: int, period: float):
    out = np.zeros((0, 4))
    tries = 0
    while out.shape[0] < L:
        d = rng.multivariate_normal(lap.mean, lap.cov, size=2 * L)
        keep = np.all((d[:, :3] >= prior.lower()[:3]) & (d[:, :3] <= prior.upper()[:3]), axis=1)
        out = np.vstack([out, d[keep]])
        tries += 1
        if tries > 1000:
            raise RuntimeError("Laplace approximation lies almost entirely outside the prior")
    out = out[:L]
    out[:, 3] = ri.wrap_pa(out[:, 3], period)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emulator", required=True)
    ap.add_argument("--product", choices=PRODUCTS, default="visibility")
    ap.add_argument("--datasets", type=int, default=200)
    ap.add_argument("--draws", type=int, default=199)
    ap.add_argument("--starts", type=int, default=16)
    ap.add_argument("--screen-iter", type=int, default=15)
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    em = ri.Emulator(args.emulator)
    product = PRODUCTS[args.product]
    period = ri.pa_period(product)
    t0 = time.perf_counter()
    ranks, rows = [], []
    prior = None
    for n in range(args.datasets):
        seed = args.seed + n
        rng = np.random.default_rng(seed)
        if prior is None:
            prior = ri.Prior(a=em.bounds.a, i=em.bounds.i)
        truth = prior.sample(rng, 1)[0]
        truth[3] = ri.wrap_pa(truth[3], period)
        p = ri.Problem(em, product, truth)
        p.add_noise(seed)
        r = ri.map_fit(p, prior, n_starts=args.starts, seed=fit_seed(seed), screen_iter=args.screen_iter, keep=args.keep)
        lap = ri.laplace(p, prior, r.theta)
        draws = truncated_draws(rng, lap, prior, args.draws, period)
        rk = ranks_of(draws, truth, circular={3: period})
        ranks.append(rk)
        spread = float(np.max(r.values) - np.min(r.values))
        rows.append({"seed": seed, "truth": truth.tolist(), "map": r.theta.tolist(), "map_value": r.value,
                     "n_data": p.n_data, "laplace_sd": lap.sd.tolist(),
                     "ranks": rk.tolist(), "starts_converged": int(np.sum(r.converged)), "evaluations": r.evaluations,
                     "start_value_spread": spread, "n_vis": p.n_vis})
        if (n + 1) % 10 == 0:
            el = time.perf_counter() - t0
            print(f"{n + 1}/{args.datasets} datasets, {el:.0f} s, about {el / (n + 1) * (args.datasets - n - 1):.0f} s left", flush=True)
    rep = summarise(np.array(ranks), args.draws, NAMES)
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip())
    except OSError:
        git, dirty = "", False
    out = {
        "id": f"sbc-laplace-{args.product}",
        "description": "Phase 4 step 8 dry run: SBC of the Laplace approximation on an emulator patch. Data from the emulator "
                       "itself (calibrates the inference, not the forward model); EHT 2017 M87 coverage 2017-04-11, 0.6 Jy, "
                       "thermal SNR >= 3, 1% systematic budget; prior a, i uniform / isotropic over the emulator's range, "
                       "theta_g uniform 1.5-6 uas/M, PA uniform; multi-start L-BFGS MAP from prior draws (screened: each start runs a few iterations, the best few run to convergence); Laplace "
                       "(Gauss-Newton Fisher + prior Hessian) truncated to the prior; ranks among L draws. Bands fixed "
                       "before the run (raymarcher_infer.sbc, Bonferroni over parameters and levels).",
        "emulator": str(Path(args.emulator).name),
        "emulator_bounds": {"a": list(em.bounds.a), "i_deg": list(np.degrees(em.bounds.i))},
        "product": args.product,
        "pa_period": period,
        "seed_base": args.seed,
        "map_fit": {"starts": args.starts, "screen_iter": args.screen_iter, "keep": args.keep,
                    "start_seed": "SeedSequence([seed, 1]), independent of the truth's stream"},
        "git_commit": git,
        "git_dirty": dirty,
        "seconds": time.perf_counter() - t0,
        "hardware": "one CPU thread (C API), Windows 11",
        **rep.to_dict(),
        "datasets_detail": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("datasets_detail",)}, indent=1))


if __name__ == "__main__":
    main()
