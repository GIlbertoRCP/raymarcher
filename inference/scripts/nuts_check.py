"""Rerun chosen datasets of an SBC run with NUTS, to tell a Laplace-approximation failure from a fitting failure.

    inference/.venv/Scripts/python inference/scripts/nuts_check.py validation/results/sbc-laplace-patch-amplitude.json
        --emulator native/build/diag/emulator-verify-125-25.bin --index 149 2 61 --out validation/results/x.json

Per dataset: the data are rebuilt from the run's seed, the MAP and the Laplace approximation are recomputed at the run's MAP,
NUTS (2 chains x (warm-up + draws), whitened by the Laplace covariance) samples the posterior, and the truth's quantile
is reported for each parameter under NUTS and under Laplace. Also reported: NUTS's mean minus the MAP and its sd ratio
to Laplace (both in Laplace sd), and the skewness of the NUTS draws along the posterior's leading principal direction.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm, skew

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import raymarcher_infer as ri  # noqa: E402

PRODUCTS = {"visibility": ri.Product.VISIBILITY, "amplitude": ri.Product.AMPLITUDE,
            "closure-phase": ri.Product.CLOSURE_PHASE, "log-closure-amp": ri.Product.LOG_CLOSURE_AMP}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--emulator", required=True)
    ap.add_argument("--index", type=int, nargs="+", required=True)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--draws", type=int, default=400)
    ap.add_argument("--target-accept", type=float, default=0.8)
    ap.add_argument("--max-tree-depth", type=int, default=8)
    ap.add_argument("--out")
    args = ap.parse_args()
    d = json.loads(Path(args.run).read_text())
    em = ri.Emulator(args.emulator)
    product = PRODUCTS[d["product"]]
    prior = ri.Prior(a=em.bounds.a, i=em.bounds.i)
    period = ri.pa_period(product)
    out = []
    for k in args.index:
        r = d["datasets_detail"][k]
        truth = np.array(r["truth"])
        p = ri.Problem(em, product, truth)
        p.add_noise(r["seed"])
        fit = ri.map_fit(p, prior, starts=np.array(r["map"])[None, :])
        lap = ri.laplace(p, prior, fit.theta)
        t0 = time.perf_counter()
        s = ri.nuts(p, prior, lap, chains=2, warmup=args.warmup, draws=args.draws, seed=1000 + k,
                    target_accept=args.target_accept, max_tree_depth=args.max_tree_depth)
        c = s.centred(lap.mean[3]).reshape(-1, 4)
        t = truth.copy()
        t[3] = lap.mean[3] + ri.wrap_pa(t[3] - lap.mean[3], period)
        q_nuts = np.mean(c < t, axis=0)
        q_lap = norm.cdf((t - lap.mean) / lap.sd)
        # skewness along the leading principal direction of the NUTS draws, in Laplace-whitened coordinates
        w = (c - lap.mean) / lap.sd
        evals, evecs = np.linalg.eigh(np.cov(w.T))
        lead = evecs[:, -1] * np.sign(evecs[0, -1])  # oriented so spin increases along it
        row = {"index": k, "seed": r["seed"], "truth": truth.tolist(), "theta_g": float(truth[2]),
               "map_value_rerun": fit.value, "sbc_ranks": r["ranks"],
               "truth_quantile_nuts": q_nuts.tolist(), "truth_quantile_laplace": q_lap.tolist(),
               "nuts_mean_minus_map_sd": ((c.mean(0) - lap.mean) / lap.sd).tolist(),
               "nuts_sd_over_laplace": (c.std(0) / lap.sd).tolist(),
               "skew_leading_direction": float(skew(w @ lead)), "leading_variance": float(evals[-1]),
               "rhat": ri.split_rhat(s.centred(lap.mean[3])).tolist(), "ess": ri.ess(s.centred(lap.mean[3])).tolist(),
               "divergences": s.divergences, "seconds": time.perf_counter() - t0}
        out.append(row)
        print(f"#{k} theta_g {truth[2]:.2f}: truth quantile NUTS {np.round(q_nuts, 3)}, Laplace {np.round(q_lap, 3)}; "
              f"NUTS mean - MAP {np.round(row['nuts_mean_minus_map_sd'], 2)} sd, sd ratio {np.round(row['nuts_sd_over_laplace'], 2)}; "
              f"skew {row['skew_leading_direction']:.2f}; R-hat max {max(row['rhat']):.3f}, ESS min {min(row['ess']):.0f}, "
              f"{s.divergences} divergences, {row['seconds']:.0f} s", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"run": Path(args.run).name, "emulator": Path(args.emulator).name,
                                              "warmup": args.warmup, "draws": args.draws, "chains": 2,
                                              "target_accept": args.target_accept, "max_tree_depth": args.max_tree_depth,
                                              "hardware": "one CPU thread (C API), Windows 11", "datasets": out}, indent=1))


if __name__ == "__main__":
    main()
