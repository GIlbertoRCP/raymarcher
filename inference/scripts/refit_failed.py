"""Refit the datasets of an SBC run whose MAP was stuck (fit quality z > 5), with the current map_fit, to check a fix.

    inference/.venv/Scripts/python inference/scripts/refit_failed.py validation/results/sbc-laplace-patch-visibility.json
        --emulator native/build/diag/emulator-verify-125-25.bin [--all]

z = (MAP value - (n_data - 4) / 2) / sqrt((n_data - 4) / 2): the -log posterior at the MAP against half a chi-square.
With --all, every dataset is refitted and the run's failure count is compared.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import raymarcher_infer as ri  # noqa: E402
from sbc_laplace import fit_seed  # noqa: E402

PRODUCTS = {"visibility": ri.Product.VISIBILITY, "amplitude": ri.Product.AMPLITUDE,
            "closure-phase": ri.Product.CLOSURE_PHASE, "log-closure-amp": ri.Product.LOG_CLOSURE_AMP}


def fit_z(value, n_data):
    dof = (n_data - 4) / 2
    return (value - dof) / np.sqrt(dof)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--emulator", required=True)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    d = json.loads(Path(args.run).read_text())
    em = ri.Emulator(args.emulator)
    product = PRODUCTS[d["product"]]
    prior = ri.Prior(a=em.bounds.a, i=em.bounds.i)
    rows = d["datasets_detail"]
    pick = [r for r in rows if args.all or fit_z(r["map_value"], r["n_data"]) > 5]
    t0, still, evals = time.perf_counter(), 0, []
    for r in pick:
        p = ri.Problem(em, product, np.array(r["truth"]))
        p.add_noise(r["seed"])
        fit = ri.map_fit(p, prior, seed=fit_seed(r["seed"]))
        z_old, z_new = fit_z(r["map_value"], r["n_data"]), fit_z(fit.value, p.n_data)
        evals.append(fit.evaluations)
        still += z_new > 5
        if z_old > 5 or z_new > 5:
            print(f"seed {r['seed']}: z {z_old:.0f} -> {z_new:.1f}, {fit.evaluations} evaluations", flush=True)
    print(f"{len(pick)} refitted, {still} still stuck (z > 5); evaluations per fit median {int(np.median(evals))}, "
          f"max {max(evals)}; {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
