"""Phase 4 step 8 misspecification test (amendment 1): simulate with one emission model, fit with another, report the bias.

    inference/.venv/Scripts/python inference/scripts/misspecification.py
        --data-emulator native/build/diag/emulator-verify-125-25-em1.bin --fit-emulator native/build/diag/emulator-verify-125-25.bin
        --out validation/results/misspecification-em1-patch.json

Data come from an emulator built with an alternative emission model of native/src/rm/emission.h (model 1: redshift
exponent 3; model 2: radial profile (r_in / r)^2), fitted with the model-0 emulator (bolometric thin disk, the model every
other step 8 result assumes). For each truth (a 3 x 3 grid inside the data emulator's (a, i) range, theta_g 2.5, 3.8 and
5.0, PA 0.4 rad) and each product:
- noiseless data -> MAP with the fit emulator (16 screened starts from the prior plus one at the truth) -> bias = (MAP -
  truth) / Laplace sd at the MAP: to first order the mean bias over noise realisations;
- the excess -log likelihood at that MAP, 2 L_min, which is the misfit's non-centrality: noisy data's chi^2 is shifted by
  it, so the misfit is detectable at 3 sigma when 2 L_min > 3 sqrt(2 n_data) (labelled rule of thumb);
- whether the MAP sits on an edge of the fit emulator's range (then the bias is censored: at least the distance to it).
The data model is that of Problem (total flux 0.6 Jy known, EHT 2017 M87 coverage 2017-04-11, thermal SNR cut 3 at the
fit model's data, 1% budget); sigma is computed from the fit model's visibilities at the truth (labelled: an observer
would use the data's own amplitudes; the difference is second order at a 1% budget).
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PRODUCTS = ["visibility", "amplitude", "closure-phase", "log-closure-amp"]
NAMES = ["spin", "inclination", "theta_g", "position angle"]
_W = {}


def _init(data_path, fit_path):
    import raymarcher_infer as ri

    _W["data"] = ri.Emulator(data_path)
    _W["fit"] = ri.Emulator(fit_path)


def _one(job):
    import raymarcher_infer as ri

    truth, product_name = np.array(job[0]), job[1]
    product = {"visibility": ri.Product.VISIBILITY, "amplitude": ri.Product.AMPLITUDE,
               "closure-phase": ri.Product.CLOSURE_PHASE, "log-closure-amp": ri.Product.LOG_CLOSURE_AMP}[product_name]
    em_d, em_f = _W["data"], _W["fit"]
    p = ri.Problem(em_f, product, truth)
    uv, _, _ = p.arrays()
    f0 = em_d.visibilities(truth, 1.0, np.zeros((1, 2)))[0, 0].real
    D = em_d.visibilities(truth, 0.6 / f0, uv)[:, 0]
    p.set_data(D)
    prior = ri.Prior(a=em_f.bounds.a, i=em_f.bounds.i)
    t0 = time.perf_counter()
    r = ri.map_fit(p, prior, n_starts=16, seed=int(1e6 * truth[0]) % 2**31)
    r_truth = ri.map_fit(p, prior, starts=truth[None, :])
    best = r if r.value <= r_truth.value else r_truth
    lap = ri.laplace(p, prior, best.theta)
    off = best.theta - truth
    off[3] = ri.wrap_pa(off[3], ri.pa_period(product))
    lo, hi = prior.lower()[:3], prior.upper()[:3]
    edge = bool(np.any(np.abs(best.theta[:3] - lo) < 1e-3 * (hi - lo)) or np.any(np.abs(hi - best.theta[:3]) < 1e-3 * (hi - lo)))
    L_lik, _, _ = p.loss(best.theta, grad=False)
    n = p.n_data
    return {"truth": truth.tolist(), "product": product_name, "map": best.theta.tolist(),
            "bias_sd": (off / lap.sd).tolist(), "laplace_sd": lap.sd.tolist(), "noncentrality": 2 * L_lik, "n_data": n,
            "detectable_3sigma": bool(2 * L_lik > 3 * np.sqrt(2 * n)), "on_edge": edge, "seconds": time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-emulator", required=True)
    ap.add_argument("--fit-emulator", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--centre-only", action="store_true", help="only the centre truth (a quick check)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import raymarcher_infer as ri

    em_d = ri.Emulator(args.data_emulator)
    ba, bi = em_d.bounds.a, em_d.bounds.i
    # a 3 x 3 grid at 1/4, 1/2, 3/4 of the data emulator's range (cell interiors of a 4 x 4 patch)
    a_s = [ba[0] + f * (ba[1] - ba[0]) for f in (0.25, 0.5, 0.75)]
    i_s = [bi[0] + f * (bi[1] - bi[0]) for f in (0.25, 0.5, 0.75)]
    truths = [[a, i, th, 0.4] for a, i, th in itertools.product(a_s, i_s, (2.5, 3.8, 5.0))]
    if args.centre_only:
        truths = [[a_s[1], i_s[1], 3.8, 0.4]]
    jobs = [(t, prod) for t in truths for prod in PRODUCTS]
    t0 = time.perf_counter()
    with Pool(args.workers, initializer=_init, initargs=(args.data_emulator, args.fit_emulator)) as pool:
        rows = pool.map(_one, jobs, chunksize=1)
    summary = {}
    for prod in PRODUCTS:
        R = [r for r in rows if r["product"] == prod]
        B = np.array([r["bias_sd"] for r in R])
        summary[prod] = {"max_abs_bias_sd": np.max(np.abs(B), axis=0).tolist(),
                         "median_abs_bias_sd": np.median(np.abs(B), axis=0).tolist(),
                         "fraction_detectable_3sigma": float(np.mean([r["detectable_3sigma"] for r in R])),
                         "fraction_on_edge": float(np.mean([r["on_edge"] for r in R])),
                         "noncentrality_median": float(np.median([r["noncentrality"] for r in R]))}
        print(f"{prod:16s} |bias| max {np.round(summary[prod]['max_abs_bias_sd'], 1)} sd, median "
              f"{np.round(summary[prod]['median_abs_bias_sd'], 1)} sd; detectable {summary[prod]['fraction_detectable_3sigma']:.2f}; "
              f"on the range edge {summary[prod]['fraction_on_edge']:.2f}; 2 L_min median {summary[prod]['noncentrality_median']:.1f}",
              flush=True)
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    except OSError:
        git = ""
    out = {"id": f"misspecification-{Path(args.data_emulator).stem}", "data_emulator": Path(args.data_emulator).name,
           "fit_emulator": Path(args.fit_emulator).name, "git_commit": git, "seconds": time.perf_counter() - t0,
           "hardware": f"CPU, {args.workers} processes, Windows 11", "summary": summary, "fits": rows}
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
